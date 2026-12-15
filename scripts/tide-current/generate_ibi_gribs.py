#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
GRIB2 generator for Copernicus Marine (CMEMS) IBI surface currents.

Fetches surface u/v (and the sea surface height `zos`) from the Copernicus Marine `anfc` (analysis+forecast)
dataset via server-side subsetting (copernicusmarine.subset — bounding box +
time range + variables only, not whole-domain files) and encodes as a
multi-message GRIB2 file per region using the shared grib2_writer tail (same
wire format as generate_ofs_gribs.py: grid_simple packing, discipline 10 /
category 1, params 2=u/3=v — zero plugin changes).

Much simpler than the NOS OFS pipeline: the IBI dataset is already a plain
regular lat/lon grid (1-D latitude/longitude coordinates, confirmed live
2026-07-23 to ~1e-15 deg uniform spacing), already true east/north
(`eastward_/northward_sea_water_velocity`), has no depth dimension to
select (genuine 2D surface product), and is one continuous time series
with no nowcast/forecast file split — so no pooling, no curvilinear
regridding, no sigma-level handling, no nowcast+forecast concatenation.
See sources/cmems_ibi.py's module docstring for the live-verification
details and the cross-validation against an independent regional model.

Water level: `zos` (sea_surface_height_above_geoid, m) comes in the same
request on the same grid and hours, and is written as a second file per
region, `<rid>_wl_native.grb2` (see waterlevel.py for the datum tag; zos is
above the geoid, not a model mean). It must pass check_waterlevel first;
otherwise only that file is dropped and the run exits 2 after the currents
are written. --no-waterlevel skips it.

GRIB2 files go to --output-dir. This script only writes files — it does
NOT upload them or touch the catalog. Uploading to the rolling GitHub
Release and updating tide-current-index.json are handled elsewhere (see
.github/workflows/generate-ibi-gribs.yml and sources/cmems_ibi.py, which
owns the static catalog entry and is run weekly by generate_index.py).

Usage:
    python generate_ibi_gribs.py [--output-dir DIR] [--regions r1,r2] [--forecast-hours N]
        [--no-waterlevel]

Requires: copernicusmarine, numpy, xarray, netCDF4, eccodes
(not installed by the weekly index generator — this script runs in a
dedicated daily workflow that supplies these deps.)

Auth: copernicusmarine reads COPERNICUSMARINE_SERVICE_USERNAME/_PASSWORD
env vars automatically, or falls back to a locally saved `copernicusmarine
login` session — no explicit login call needed here either way.
"""

import argparse
import os
import sys
import traceback
from datetime import datetime, timedelta, timezone

import numpy as np
import xarray as xr

from grib2_writer import (
    CATEGORY_SURFACE_PROPERTIES, PARAM_SEA_LEVEL_DEVIATION,
    check_uniform, encode_grib2, encode_scalar_grib2, retry,
)
from waterlevel import WL_BITS_PER_VALUE, check_waterlevel, wl_filename

# sources/cmems_ibi.py is the single source of truth for the CMEMS IBI
# region metadata (REGIONS) and dataset id — it is stdlib-only and lives in
# the sibling sources/ directory alongside the other weekly collectors, so
# it is reached via sys.path rather than a package import (same convention
# as generate_ofs_gribs.py / sources/nos_ofs.py).
_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import cmems_ibi  # noqa: E402

REGIONS = cmems_ibi.REGIONS
DATASET_ID = cmems_ibi.DATASET_ID


def download(rid, r, out_dir, forecast_hours, waterlevel=True):
    """Fetch uo/vo (and zos for water level) for one region into a temporary
    NetCDF in out_dir and return its path."""
    # Imported here, not at module level, so the offline tests can import
    # this module without the copernicusmarine package.
    import copernicusmarine

    b = r["bounds"]
    # Reference time = now, floored to the hour. The anfc dataset is one
    # continuous time series (analysis + forecast merged, confirmed live —
    # no nowcast/forecast file split to concatenate), so every requested
    # hour is a forward step from this reference; out-of-range requests
    # clip gracefully with a warning rather than erroring.
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = now + timedelta(hours=forecast_hours)

    nc_path = os.path.join(out_dir, f"_{rid}_raw.nc")
    request = dict(
        dataset_id=DATASET_ID,
        minimum_longitude=b["min_lon"],
        maximum_longitude=b["max_lon"],
        minimum_latitude=b["min_lat"],
        maximum_latitude=b["max_lat"],
        start_datetime=now.strftime("%Y-%m-%dT%H:%M:%S"),
        end_datetime=end.strftime("%Y-%m-%dT%H:%M:%S"),
        output_filename=os.path.basename(nc_path),
        output_directory=out_dir,
        overwrite=True,
        disable_progress_bar=True,
    )
    if waterlevel:
        try:
            retry(copernicusmarine.subset, label=rid, variables=["uo", "vo", "zos"], **request)
            return nc_path
        except Exception as e:
            # zos is optional: the currents must not depend on it. The file
            # then has no zos, so water level fails for the region (exit 2).
            print(f"  {rid}: uo,vo,zos request failed ({type(e).__name__}: {e}); "
                  f"retrying with uo,vo only, no water level for this region", file=sys.stderr)
    retry(copernicusmarine.subset, label=rid, variables=["uo", "vo"], **request)
    return nc_path


def arrays_from_dataset(ds, rid):
    """Turn the downloaded dataset into ascending-order arrays ready for the
    GRIB2 writer: grid (lat0/lon0/increments/ni/nj), hours, base date/time
    and per-hour u, v, valid. `wl`/`wl_valid` are the zos fields and their
    masks, or None when the dataset has no zos. Returns None for an empty
    time axis."""
    lat = ds["latitude"].values.astype(np.float64)
    lon = ds["longitude"].values.astype(np.float64)
    times = ds["time"].values
    if len(times) == 0:
        return None

    # Defensive ascending-order check, matching process_model's
    # convention in generate_ofs_gribs.py — confirmed ascending in
    # practice, but don't assume it forever.
    flip_lat = lat.shape[0] > 1 and lat[-1] < lat[0]
    if flip_lat:
        lat = lat[::-1]
    flip_lon = lon.shape[0] > 1 and lon[-1] < lon[0]
    if flip_lon:
        lon = lon[::-1]

    ni, nj = len(lon), len(lat)
    inc_lat = (lat[-1] - lat[0]) / (nj - 1) if nj > 1 else 0.0
    inc_lon = (lon[-1] - lon[0]) / (ni - 1) if ni > 1 else 0.0
    check_uniform(lat, inc_lat, "latitude", rid)
    check_uniform(lon, inc_lon, "longitude", rid)

    ref_time = times[0]
    bd = int(np.datetime_as_string(ref_time, unit="D").replace("-", ""))
    bt = int(np.datetime_as_string(ref_time, unit="h")[-2:]) * 100

    def field(name, i):
        a = ds[name].isel(time=i).values.astype(np.float64)
        if flip_lat:
            a = a[::-1, :]
        if flip_lon:
            a = a[:, ::-1]
        return a

    has_wl = "zos" in ds
    out = {"lat0": float(lat[0]), "lon0": float(lon[0]), "inc_lat": inc_lat, "inc_lon": inc_lon,
           "ni": ni, "nj": nj, "bd": bd, "bt": bt,
           "u": [], "v": [], "valid": [], "hours": [],
           "wl": [] if has_wl else None, "wl_valid": [] if has_wl else None}
    for i in range(len(times)):
        u = field("uo", i)
        v = field("vo", i)
        # Land is already NaN via the source's own CF _FillValue —
        # confirmed live, no separate mask variable to fetch.
        out["u"].append(u)
        out["v"].append(v)
        out["valid"].append(np.isfinite(u) & np.isfinite(v))
        out["hours"].append(round((times[i] - ref_time) / np.timedelta64(1, "h")))
        if has_wl:
            # zos is optional: an unreadable zos only drops water level, never
            # the currents (process_region writes those first).
            try:
                z = field("zos", i)
            except Exception as e:
                print(f"  {rid}: zos unreadable at step {i} ({type(e).__name__}: {e}); "
                      f"no water level for this region", file=sys.stderr)
                has_wl = False
                out["wl"] = out["wl_valid"] = None
                continue
            out["wl"].append(z)
            out["wl_valid"].append(np.isfinite(z))
    return out


def write_waterlevel(rid, r, arr, out_dir):
    """Check the zos fields and write `<rid>_wl_<datum>.grb2` if they pass.
    Returns the path, or None (nothing written) when the check fails or the
    dataset has no zos."""
    if arr["wl"] is None:
        print(f"  {rid}: water level skipped: no zos variable in the dataset", file=sys.stderr)
        return None
    problems = check_waterlevel(arr["wl"], arr["wl_valid"], arr["hours"],
                                currents_valid=arr["valid"], currents_hours=arr["hours"],
                                cfg=r)
    if problems:
        print(f"  {rid}: water level failed checks, not written:", file=sys.stderr)
        for p in problems:
            print(f"    - {p}", file=sys.stderr)
        return None
    wl_path = os.path.join(out_dir, wl_filename(rid, r["vertical_datum"]))
    encode_scalar_grib2(
        arr["lat0"], arr["lon0"], arr["inc_lat"], arr["inc_lon"], arr["ni"], arr["nj"],
        arr["wl"], arr["wl_valid"], arr["hours"], arr["bd"], arr["bt"], wl_path,
        category=CATEGORY_SURFACE_PROPERTIES, parameter=PARAM_SEA_LEVEL_DEVIATION,
        bits_per_value=WL_BITS_PER_VALUE,
    )
    return wl_path


def process_region(rid, r, out_dir, forecast_hours_override=None, waterlevel=True):
    """Returns (currents path or None, water-level ok). Water level is
    reported ok when it was not requested; a failure there never costs the
    currents file."""
    out = os.path.join(out_dir, f"{rid}_currents.grb2")
    forecast_hours = forecast_hours_override if forecast_hours_override is not None else r["forecast_hours"]

    nc_path = download(rid, r, out_dir, forecast_hours, waterlevel)
    ds = xr.open_dataset(nc_path)
    try:
        arr = arrays_from_dataset(ds, rid)
    finally:
        ds.close()
        os.remove(nc_path)

    if arr is None:
        return None, True
    # Currents first, exactly as before (default 24-bit packing).
    encode_grib2(
        arr["lat0"], arr["lon0"], arr["inc_lat"], arr["inc_lon"], arr["ni"], arr["nj"],
        arr["u"], arr["v"], arr["valid"], arr["valid"], arr["hours"], arr["bd"], arr["bt"], out,
    )
    if not waterlevel:
        return out, True
    try:
        wl_ok = write_waterlevel(rid, r, arr, out_dir) is not None
    except Exception as e:
        print(f"  {rid}: water level ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
        traceback.print_exc()
        wl_ok = False
    return out, wl_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/ibi_gribs")
    parser.add_argument(
        "--regions", default=None,
        help="Comma-separated region ids to process (default: all regions)",
    )
    parser.add_argument(
        "--forecast-hours", type=int, default=None,
        help="Override the forecast horizon per region (testing only)",
    )
    parser.add_argument(
        "--no-waterlevel", action="store_true",
        help="Skip the water-level (zos) file and do not request zos",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    selected = args.regions.split(",") if args.regions else list(REGIONS.keys())

    generated = 0
    failed = []
    wl_failed = []
    for rid in selected:
        r = REGIONS.get(rid)
        if r is None:
            print(f"Unknown region id: {rid}", file=sys.stderr)
            continue

        print(f"\n=== {rid} ({r['name']}) ===", file=sys.stderr)
        try:
            path, wl_ok = process_region(rid, r, args.output_dir, args.forecast_hours,
                                         waterlevel=not args.no_waterlevel)
        except Exception as e:
            print(f"  {rid}: ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
            traceback.print_exc()
            path, wl_ok = None, True

        if not path or not os.path.exists(path):
            print(f"  {rid}: Failed to generate GRIB2", file=sys.stderr)
            failed.append(rid)
            continue

        sz = os.path.getsize(path)
        print(f"  {os.path.basename(path)}: {sz} bytes", file=sys.stderr)
        generated += 1
        if not wl_ok:
            wl_failed.append(rid)

    # Every configured region is expected to produce a file each run, so a
    # failed region means its release asset is going stale. Exit 2 for that
    # — the workflow still uploads the regions that succeeded, then fails
    # the job. Exit 1 means nothing at all was produced (auth failure, API
    # outage, schema change).
    if generated == 0:
        print("\nNo GRIB2 files generated for any region — failing.", file=sys.stderr)
        sys.exit(1)
    if failed:
        print(f"\n{len(failed)} region(s) failed to generate: "
              f"{', '.join(failed)} — failing.", file=sys.stderr)
        sys.exit(2)
    # A region whose currents failed skips water level, so this only lists
    # regions whose currents were written; same exit code, the workflow
    # still uploads every written file.
    if wl_failed:
        print(f"\nWater level failed for {len(wl_failed)} region(s): "
              f"{', '.join(wl_failed)} — failing.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
