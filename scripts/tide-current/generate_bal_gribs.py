#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
GRIB2 generator for Copernicus Marine (CMEMS) Baltic Sea surface currents.

Fetches surface u/v from the Copernicus Marine `anfc` (analysis+forecast)
dataset via server-side subsetting (copernicusmarine.subset — bounding box +
time range + variables only, not whole-domain files) and encodes as a
multi-message GRIB2 file per region using the shared grib2_writer tail —
identical wire format and identical pipeline shape to
generate_ibi_gribs.py/generate_nws_gribs.py. See sources/cmems_bal.py's
module docstring for why: the BAL `cmems_mod_bal_phy_anfc_PT1H-i` dataset
is, like IBI/NWS/MED, a plain regular lat/lon grid with 1-D lat/lon
coordinates — so no pooling, no curvilinear regridding needed. The one
difference is that it is 3-D: only the shallowest level (0.50 m) is
requested and the depth axis is dropped.

GRIB2 files go to --output-dir. This script only writes files — it does
NOT upload them or touch the catalog. Uploading to the rolling GitHub
Release and updating tide-current-index.json are handled elsewhere (see
.github/workflows/generate-bal-gribs.yml and sources/cmems_bal.py, which
owns the static catalog entry and is run weekly by generate_index.py).

Usage:
    python generate_bal_gribs.py [--output-dir DIR] [--regions r1,r2] [--forecast-hours N]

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
import copernicusmarine

from grib2_writer import (
    check_uniform, encode_grib2, fetch_mdt, open_optional, retry, subset_currents, water_level_at, water_level_source,
)

# sources/cmems_bal.py is the single source of truth for the CMEMS BAL
# region metadata (REGIONS) and dataset id — it is stdlib-only and lives in
# the sibling sources/ directory alongside the other weekly collectors, so
# it is reached via sys.path rather than a package import (same convention
# as generate_ibi_gribs.py / sources/cmems_ibi.py).
_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import cmems_bal  # noqa: E402

REGIONS = cmems_bal.REGIONS
DATASET_ID = cmems_bal.DATASET_ID
# Sea surface height for the water level messages (the plugin's S-104
# output): a variable of the currents dataset itself (SSH_DATASET_ID None)
# or of a sibling dataset on the same grid and times.
SSH_DATASET_ID = None
SSH_VARIABLE = "sla"
# sla is already a height above the model's mean sea level.
MDT_DATASET_ID = None


def process_region(rid, r, out_dir, forecast_hours_override=None):
    out = os.path.join(out_dir, f"{rid}_currents.grb2")
    b = r["bounds"]
    forecast_hours = forecast_hours_override if forecast_hours_override is not None else r["forecast_hours"]

    # Reference time = now, floored to the hour. The anfc dataset is one
    # continuous time series (analysis + forecast merged, same as IBI/NWS),
    # so every requested hour is a forward step from this reference;
    # out-of-range requests clip gracefully with a warning rather than
    # erroring.
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = now + timedelta(hours=forecast_hours)

    nc_path = os.path.join(out_dir, f"_{rid}_raw.nc")
    subset_currents(
        copernicusmarine.subset,
        label=rid,
        dataset_id=DATASET_ID,
        variables=["uo", "vo"],
        optional=[SSH_VARIABLE] if SSH_DATASET_ID is None else [],
        minimum_longitude=b["min_lon"],
        maximum_longitude=b["max_lon"],
        minimum_latitude=b["min_lat"],
        maximum_latitude=b["max_lat"],
        minimum_depth=0.0,
        maximum_depth=cmems_bal.SURFACE_MAX_DEPTH_M,
        start_datetime=now.strftime("%Y-%m-%dT%H:%M:%S"),
        end_datetime=end.strftime("%Y-%m-%dT%H:%M:%S"),
        output_filename=os.path.basename(nc_path),
        output_directory=out_dir,
        overwrite=True,
        disable_progress_bar=True,
    )

    ssh_path = None
    if SSH_DATASET_ID is not None:
        ssh_path = os.path.join(out_dir, f"_{rid}_ssh.nc")
        try:
            retry(
                copernicusmarine.subset,
                label=f"{rid} ssh",
                dataset_id=SSH_DATASET_ID,
                variables=[SSH_VARIABLE],
                minimum_longitude=b["min_lon"],
                maximum_longitude=b["max_lon"],
                minimum_latitude=b["min_lat"],
                maximum_latitude=b["max_lat"],
                start_datetime=now.strftime("%Y-%m-%dT%H:%M:%S"),
                end_datetime=end.strftime("%Y-%m-%dT%H:%M:%S"),
                output_filename=os.path.basename(ssh_path),
                output_directory=out_dir,
                overwrite=True,
                disable_progress_bar=True,
            )
        except Exception as e:
            # The water level is an extra: the currents still go out without it.
            print(f"  {rid}: no water level ({type(e).__name__}: {e})", file=sys.stderr)
            ssh_path = None

    mdt_path = None
    if MDT_DATASET_ID is not None:
        mdt_path = os.path.join(out_dir, f"_{rid}_mdt.nc")
        if not fetch_mdt(
            copernicusmarine.subset,
            label=rid,
            dataset_id=MDT_DATASET_ID,
            path=mdt_path,
            minimum_longitude=b["min_lon"],
            maximum_longitude=b["max_lon"],
            minimum_latitude=b["min_lat"],
            maximum_latitude=b["max_lat"],
        ):
            mdt_path = None

    au, av, avu, avv, ah, al, avl = [], [], [], [], [], [], []
    ds = ssh_ds = mdt_ds = None
    try:
        ds = xr.open_dataset(nc_path)
        ssh_ds = open_optional(xr.open_dataset, ssh_path, rid, "sea surface height") if ssh_path else ds
        mdt_ds = open_optional(xr.open_dataset, mdt_path, rid, "mean dynamic topography") if mdt_path else None
        if "depth" in ds.dims:
            if ds.sizes["depth"] != 1:
                raise ValueError(f"{rid}: expected 1 surface level, got {ds.sizes['depth']}")
            ds = ds.isel(depth=0)
        lat = ds["latitude"].values.astype(np.float64)
        lon = ds["longitude"].values.astype(np.float64)
        times = ds["time"].values
        if len(times) == 0:
            return None

        # Defensive ascending-order check, matching generate_ibi_gribs.py's
        # convention — confirmed ascending in practice, but don't assume it
        # forever.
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
        ssh = water_level_source(ssh_ds, ds, SSH_VARIABLE, rid, mdt_ds, needs_mdt=MDT_DATASET_ID is not None)

        ref_time = times[0]
        bd = int(np.datetime_as_string(ref_time, unit="D").replace("-", ""))
        bt = int(np.datetime_as_string(ref_time, unit="h")[-2:]) * 100

        for i in range(len(times)):
            u = ds["uo"].isel(time=i).values.astype(np.float64)
            v = ds["vo"].isel(time=i).values.astype(np.float64)
            if flip_lat:
                u = u[::-1, :]
                v = v[::-1, :]
            if flip_lon:
                u = u[:, ::-1]
                v = v[:, ::-1]
            # Land is already NaN via the source's own CF _FillValue —
            # confirmed live, no separate mask variable to fetch.
            valid = np.isfinite(u) & np.isfinite(v)
            step = round((times[i] - ref_time) / np.timedelta64(1, "h"))

            level = water_level_at(ssh, times[i], flip_lat, flip_lon)

            au.append(u)
            av.append(v)
            avu.append(valid)
            avv.append(valid)
            ah.append(step)
            al.append(level)
            avl.append(None if level is None else np.isfinite(level))
    finally:
        if ds is not None:
            ds.close()
        os.remove(nc_path)
        if ssh_path:
            if ssh_ds is not None:
                ssh_ds.close()
            os.remove(ssh_path)
        if mdt_path:
            if mdt_ds is not None:
                mdt_ds.close()
            os.remove(mdt_path)

    if not au:
        return None
    encode_grib2(
        float(lat[0]), float(lon[0]), inc_lat, inc_lon, ni, nj,
        au, av, avu, avv, ah, bd, bt, out,
        all_level=al, all_valid_level=avl,
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/bal_gribs")
    parser.add_argument(
        "--regions", default=None,
        help="Comma-separated region ids to process (default: all regions)",
    )
    parser.add_argument(
        "--forecast-hours", type=int, default=None,
        help="Override the forecast horizon per region (testing only)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    selected = args.regions.split(",") if args.regions else list(REGIONS.keys())

    generated = 0
    failed = []
    for rid in selected:
        r = REGIONS.get(rid)
        if r is None:
            print(f"Unknown region id: {rid}", file=sys.stderr)
            failed.append(rid)
            continue

        print(f"\n=== {rid} ({r['name']}) ===", file=sys.stderr)
        try:
            path = process_region(rid, r, args.output_dir, args.forecast_hours)
        except Exception as e:
            print(f"  {rid}: ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
            traceback.print_exc()
            path = None

        if not path or not os.path.exists(path):
            print(f"  {rid}: Failed to generate GRIB2", file=sys.stderr)
            failed.append(rid)
            continue

        sz = os.path.getsize(path)
        print(f"  {os.path.basename(path)}: {sz} bytes", file=sys.stderr)
        generated += 1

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


if __name__ == "__main__":
    main()
