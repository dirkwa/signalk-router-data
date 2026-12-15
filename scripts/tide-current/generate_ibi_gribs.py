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

import xarray as xr

import cmems_common
from cmems_common import write_waterlevel
from grib2_writer import encode_grib2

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
    # Reference time = now, floored to the hour. The anfc dataset is one
    # continuous time series (analysis + forecast merged, confirmed live —
    # no nowcast/forecast file split to concatenate), so every requested
    # hour is a forward step from this reference; out-of-range requests
    # clip gracefully with a warning rather than erroring.
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = now + timedelta(hours=forecast_hours)

    nc_path = os.path.join(out_dir, f"_{rid}_raw.nc")
    request = dict(dataset_id=DATASET_ID, bounds=r["bounds"], start=now, end=end, nc_path=nc_path)
    if waterlevel:
        try:
            cmems_common.subset(rid, variables=["uo", "vo", "zos"], **request)
            return nc_path
        except Exception as e:
            # zos is optional: the currents must not depend on it. The file
            # then has no zos, so water level fails for the region (exit 2).
            print(f"  {rid}: uo,vo,zos request failed ({type(e).__name__}: {e}); "
                  f"retrying with uo,vo only, no water level for this region", file=sys.stderr)
    cmems_common.subset(rid, variables=["uo", "vo"], **request)
    return nc_path


def arrays_from_dataset(ds, rid):
    """cmems_common.arrays_from_dataset with IBI's `zos` as the water level
    (in the same request, on the same grid and hours)."""
    return cmems_common.arrays_from_dataset(ds, rid, wl_var="zos")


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

    cmems_common.run_regions(REGIONS, process_region, args)


if __name__ == "__main__":
    main()
