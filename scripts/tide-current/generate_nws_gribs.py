#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
GRIB2 generator for Copernicus Marine (CMEMS) NWS surface currents.

Fetches surface u/v from the Copernicus Marine `anfc` (analysis+forecast)
dataset via server-side subsetting (copernicusmarine.subset — bounding box +
time range + variables only, not whole-domain files) and encodes as a
multi-message GRIB2 file per region using the shared grib2_writer tail —
identical wire format and identical pipeline shape to generate_ibi_gribs.py.
See sources/cmems_nws.py's module docstring for why: the NWS
`cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT1H-i` dataset is, like IBI, a plain
regular lat/lon grid with 1-D lat/lon coordinates and no depth dimension —
so no pooling, no curvilinear regridding needed, just non-square
lat/lon increments (NWS is at higher latitude than IBI, so a degree of
longitude is physically shorter there).

Water level: `zos` (sea_surface_height_above_geoid, m) is a separate dataset
(`cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT1H-i`) on the same grid and hourly
step, requested on its own after the currents and written as a second file
per region, `<rid>_wl_native.grb2` (see
waterlevel.py for the datum tag and cmems_common.attach_waterlevel for how
the steps are matched). It must pass check_waterlevel first; otherwise only
that file is dropped and the run exits 2 after the currents are written.
--no-waterlevel skips it.

GRIB2 files go to --output-dir. This script only writes files — it does
NOT upload them or touch the catalog. Uploading to the rolling GitHub
Release and updating tide-current-index.json are handled elsewhere (see
.github/workflows/generate-nws-gribs.yml and sources/cmems_nws.py, which
owns the static catalog entry and is run weekly by generate_index.py).

Usage:
    python generate_nws_gribs.py [--output-dir DIR] [--regions r1,r2] [--forecast-hours N]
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

# sources/cmems_nws.py is the single source of truth for the CMEMS NWS
# region metadata (REGIONS) and dataset id — it is stdlib-only and lives in
# the sibling sources/ directory alongside the other weekly collectors, so
# it is reached via sys.path rather than a package import (same convention
# as generate_ibi_gribs.py / sources/cmems_ibi.py).
_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import cmems_nws  # noqa: E402

REGIONS = cmems_nws.REGIONS
DATASET_ID = cmems_nws.DATASET_ID
WL_DATASET_ID = cmems_nws.WL_DATASET_ID
WL_VARIABLE = cmems_nws.WL_VARIABLE


def process_region(rid, r, out_dir, forecast_hours_override=None, waterlevel=True):
    """Returns (currents path or None, water-level ok). Water level is
    reported ok when it was not requested; a failure there never costs the
    currents file."""
    out = os.path.join(out_dir, f"{rid}_currents.grb2")
    b = r["bounds"]
    forecast_hours = forecast_hours_override if forecast_hours_override is not None else r["forecast_hours"]

    # Reference time = now, floored to the hour. The anfc dataset is one
    # continuous time series (analysis + forecast merged, same as IBI), so
    # every requested hour is a forward step from this reference;
    # out-of-range requests clip gracefully with a warning rather than
    # erroring.
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = now + timedelta(hours=forecast_hours)

    nc_path = os.path.join(out_dir, f"_{rid}_raw.nc")
    cmems_common.subset(rid, dataset_id=DATASET_ID, variables=["uo", "vo"], bounds=b,
                        start=now, end=end, nc_path=nc_path)
    ds = xr.open_dataset(nc_path)
    try:
        arr = cmems_common.arrays_from_dataset(ds, rid)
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
    # Water level is its own dataset: a failed request, grid mismatch or
    # failed check drops only that file.
    wl_ok = cmems_common.waterlevel_from_request(
        rid, r, arr, out_dir, WL_VARIABLE,
        dict(dataset_id=WL_DATASET_ID, variables=[WL_VARIABLE], bounds=b, start=now, end=end))
    return out, wl_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/nws_gribs")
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
        help="Skip the water-level file and do not request the ssh dataset",
    )
    args = parser.parse_args()

    cmems_common.run_regions(REGIONS, process_region, args)


if __name__ == "__main__":
    main()
