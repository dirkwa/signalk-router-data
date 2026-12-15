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

Water level: `sla` (sea_surface_height_above_sea_level, m) is in the same
dataset but has no depth axis, so it is requested on its own, without depth
bounds, after the currents and written as a second file per region,
`<rid>_wl_native.grb2` (what `sla` is referenced to is not documented, hence
the native tag; see waterlevel.py and cmems_common.attach_waterlevel). It
must pass check_waterlevel first; otherwise only that file is dropped and
the run exits 2 after the currents are written. --no-waterlevel skips it.

GRIB2 files go to --output-dir. This script only writes files — it does
NOT upload them or touch the catalog. Uploading to the rolling GitHub
Release and updating tide-current-index.json are handled elsewhere (see
.github/workflows/generate-bal-gribs.yml and sources/cmems_bal.py, which
owns the static catalog entry and is run weekly by generate_index.py).

Usage:
    python generate_bal_gribs.py [--output-dir DIR] [--regions r1,r2] [--forecast-hours N]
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
from datetime import datetime, timedelta, timezone

import xarray as xr

import cmems_common
from grib2_writer import encode_grib2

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
WL_VARIABLE = cmems_bal.WL_VARIABLE


def _surface_level(ds, rid):
    """Drop a size-1 depth axis; anything else is not the single surface level
    that was asked for."""
    if "depth" in ds.dims:
        if ds.sizes["depth"] != 1:
            raise ValueError(f"{rid}: expected 1 surface level, got {ds.sizes['depth']}")
        ds = ds.isel(depth=0)
    return ds


def process_region(rid, r, out_dir, forecast_hours_override=None, waterlevel=True):
    """Returns (currents path or None, water-level ok). Water level is
    reported ok when it was not requested; a failure there never costs the
    currents file."""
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
    cmems_common.subset(rid, dataset_id=DATASET_ID, variables=["uo", "vo"], bounds=b,
                        start=now, end=end, nc_path=nc_path,
                        minimum_depth=0.0, maximum_depth=cmems_bal.SURFACE_MAX_DEPTH_M)
    ds = xr.open_dataset(nc_path)
    try:
        arr = cmems_common.arrays_from_dataset(_surface_level(ds, rid), rid)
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
    # `sla` has no depth axis, so it is its own request on the same dataset,
    # without the depth bounds (the API may not accept it together with the
    # depth-bounded uo/vo). A failed request or check drops only that file.
    wl_ok = cmems_common.waterlevel_from_request(
        rid, r, arr, out_dir, WL_VARIABLE,
        dict(dataset_id=DATASET_ID, variables=[WL_VARIABLE], bounds=b, start=now, end=end),
        prepare=lambda wl_ds: _surface_level(wl_ds, rid))
    return out, wl_ok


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
    parser.add_argument(
        "--no-waterlevel", action="store_true",
        help="Skip the water-level (sla) file and do not request sla",
    )
    args = parser.parse_args()

    # Unlike the other CMEMS generators, an unknown --regions id fails the run.
    cmems_common.run_regions(REGIONS, process_region, args, unknown_is_failure=True)


if __name__ == "__main__":
    main()
