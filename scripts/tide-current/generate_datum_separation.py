#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Datum separation grids (`grib2-datum-separation`, catalog section 10): for each
water-level region listed in SOURCES, one static GRIB2 message on the grid of
the region's water-level file that turns its level into a level above LAT:

    level_lat = level_from + separation

  - from `msl` (STOFS): separation = how far LAT lies below MSL, from the
    MSL-LAT surface (datums/msl-lat.gz, scripts/EOT20).
  - from `model_native` (CMEMS `zos`, above the model geoid): the level about
    mean sea level is zos minus the model's mean dynamic topography (MDT, in
    the product's static files), so separation = MSL-LAT - MDT.

The grid is read from the region's published water-level file, so the two
agree node for node. A grid is written only where both parts have a value at
nearly every wet node of that file (MIN_COVERAGE). Each run writes
`<rid>_sep_<from tag>_lat_<hash>.grb2` and `datum_separation.json`, the list of
grids with their hashes. A copy of that list is committed beside this script:
datum_separation.py builds the catalog source and the water-level files'
`datum_conversions` from it. The same inputs give the same bytes, so a
rebuild with --check tells whether the committed list still holds.

Usage:
    python generate_datum_separation.py [--output-dir DIR] [--regions r1,r2]
        [--surface datums/msl-lat.gz] [--check datum_separation.json]

Requires: numpy, xarray, netCDF4, eccodes.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import traceback
import urllib.request

import eccodes
import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "sources"))

import cmems_ibi  # noqa: E402
import cmems_med  # noqa: E402
import cmems_nws  # noqa: E402
import msl_lat_surface  # noqa: E402
import noaa_stofs  # noqa: E402
from datum_vocab import DATUM_TAGS, wl_filename  # noqa: E402
from grib2_writer import (  # noqa: E402
    CATEGORY_SURFACE_PROPERTIES,
    PARAM_SEA_LEVEL_DEVIATION,
    encode_scalar_grib2,
)

MANIFEST_NAME = "datum_separation.json"
HASH_CHARS = 12
DEFAULT_SURFACE = os.path.join(HERE, "..", "..", "datums", "msl-lat.gz")
TO_DATUM = "lat"
DATUM_METHOD = "tide_model_grid"
# Share of a water-level file's wet cells that must get a separation.
MIN_COVERAGE = 0.98
# 1 cm steps over the +-20 m a separation can span.
SEP_BITS_PER_VALUE = 12
# A separation has no time. A fixed reference date makes a rebuild from the
# same inputs byte for byte the same, so the hashes in datum_separation.json
# stay valid until an input changes.
REFERENCE_DATE = 20260101
USER_AGENT = "signalk-router-data (https://github.com/marcelrv/signalk-router-data)"

_CMEMS_BUCKETS = "https://s3.waw3-1.cloudferro.com"
# The mean dynamic topography in each CMEMS model's static files, pinned to a
# dataset version (`<dataset>_<version>/` in the public native bucket). The
# water level's own dataset must be on that same version: check_versions()
# fails a run once CMEMS publishes a newer one of either.
CMEMS_MDT = {
    "cmems_ibi": {"bucket": "mdl-native-10", "product": "IBI_ANALYSISFORECAST_PHY_005_001",
                  "static": "cmems_mod_ibi_phy_anfc_0.027deg-3D_static", "version": "202411",
                  "file": "IBI-MFC_005_001_mdt.nc", "water_level": cmems_ibi.DATASET_ID},
    "cmems_nws": {"bucket": "mdl-native-13", "product": "NWSHELF_ANALYSISFORECAST_PHY_004_013",
                  "static": "cmems_mod_nws_phy_anfc_1.5km_static", "version": "202511",
                  "file": "NWS-MFC_004_013_mdt.nc", "water_level": cmems_nws.WL_DATASET_ID},
    "cmems_med": {"bucket": "mdl-native-12", "product": "MEDSEA_ANALYSISFORECAST_PHY_006_013",
                  "static": "cmems_mod_med_phy_anfc_4.2km_static", "version": "202611",
                  "file": "MED-MFC_006_013_mdt.nc", "water_level": cmems_med.WL_DATASET_ID},
}


def mdt_url(m):
    return (f"{_CMEMS_BUCKETS}/{m['bucket']}/native/{m['product']}/"
            f"{m['static']}_{m['version']}/{m['file']}")


# (Collector module, its currents source id, URL of the mean dynamic topography
# in its model's static files; None: its water level is already about mean
# sea level).
SOURCES = [
    (cmems_ibi, "cmems_ibi", mdt_url(CMEMS_MDT["cmems_ibi"])),
    (cmems_nws, "cmems_nws", mdt_url(CMEMS_MDT["cmems_nws"])),
    (cmems_med, "cmems_med", mdt_url(CMEMS_MDT["cmems_med"])),
    (noaa_stofs, "noaa_stofs", None),
]


def version_problems(m, prefixes):
    """Why the pinned MDT may not match the water level, from the bucket's
    `native/<product>/<dataset>_<version>/` prefixes; empty when it does."""
    versions = {}
    for p in prefixes:
        name = p.rstrip("/").rsplit("/", 1)[-1]
        dataset, _, version = name.rpartition("_")
        if version.isdigit():
            versions.setdefault(dataset, []).append(version)
    problems = []
    newest_static = max(versions.get(m["static"], []), default=None)
    if newest_static != m["version"]:
        problems.append(f"{m['static']}: pinned {m['version']}, newest {newest_static}")
    newest_wl = max(versions.get(m["water_level"], []), default=None)
    if newest_wl != m["version"]:
        problems.append(f"{m['water_level']}: newest {newest_wl}, MDT pinned to {m['version']}")
    return problems


def check_versions(source_ids=None):
    """Problems of the CMEMS MDT pins of `source_ids` (default: all) against the
    datasets CMEMS lists now."""
    problems = []
    for source_id, m in CMEMS_MDT.items():
        if source_ids is not None and source_id not in source_ids:
            continue
        url = f"{_CMEMS_BUCKETS}/{m['bucket']}/?prefix=native/{m['product']}/&delimiter=/"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            listing = resp.read().decode()
        prefixes = re.findall(r"<Prefix>([^<]*)</Prefix>", listing)
        problems += [f"{source_id}: {p}" for p in version_problems(m, prefixes)]
    return problems


def sep_filename(rid, from_datum, sha256):
    """The grid's file name carries its hash, so a rebuilt grid is a new file and
    an index that lists the old one can still download what it lists."""
    return f"{rid}_sep_{DATUM_TAGS[from_datum]}_{DATUM_TAGS[TO_DATUM]}_{sha256[:HASH_CHARS]}.grb2"


def download(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp, open(path, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)


def read_grid(path):
    """Grid of the first message of a GRIB2 file, its node positions and wet cells."""
    with open(path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            raise ValueError(f"{path}: no GRIB message")
        try:
            def get(key):
                return eccodes.codes_get(gid, key)
            if get("jScansPositively") != 1 or get("iScansNegatively") != 0:
                raise ValueError(f"{path}: expected rows south to north, west to east")
            ni, nj = get("Ni"), get("Nj")
            grid = {
                "lat0": get("latitudeOfFirstGridPointInDegrees"),
                "lon0": get("longitudeOfFirstGridPointInDegrees"),
                "inc_lat": get("jDirectionIncrementInDegrees"),
                "inc_lon": get("iDirectionIncrementInDegrees"),
                "ni": ni,
                "nj": nj,
            }
            lats = eccodes.codes_get_array(gid, "latitudes").reshape(nj, ni)
            lons = eccodes.codes_get_array(gid, "longitudes").reshape(nj, ni)
            values = eccodes.codes_get_values(gid).reshape(nj, ni)
            missing = get("missingValue")
            wet = values != missing if get("bitmapPresent") else np.ones((nj, ni), bool)
        finally:
            eccodes.codes_release(gid)
    lons = np.where(lons > 180, lons - 360, lons)
    return grid, lats, lons, wet


def mdt_at(mdt_path, lats, lons):
    """The model's mean dynamic topography at each node: the value of the MDT
    cell the node falls in (the water-level grids are the model's own grid, or
    a regular subset of it), NaN on the model's land."""
    with xr.open_dataset(mdt_path) as ds:
        mdt = ds["mdt"].squeeze()
        la = mdt["latitude"].values
        lo = mdt["longitude"].values
        values = mdt.values.astype(np.float64)
    if la[0] > la[-1]:
        la, values = la[::-1], values[::-1]
    if lo[0] > lo[-1]:
        lo, values = lo[::-1], values[:, ::-1]

    def nearest(axis, q):
        i = np.clip(np.searchsorted(axis, q), 1, len(axis) - 1)
        return np.where(np.abs(q - axis[i - 1]) <= np.abs(axis[i] - q), i - 1, i)

    j = nearest(la, lats)
    i = nearest(lo, lons)
    half_lat = abs(la[1] - la[0])
    half_lon = abs(lo[1] - lo[0])
    inside = (np.abs(la[j] - lats) <= half_lat) & (np.abs(lo[i] - lons) <= half_lon)
    return np.where(inside, values[j, i], np.nan)


def separation_grid(lats, lons, surface, mdt=None):
    """level_lat = level_from + separation, NaN where it is not known."""
    sep = msl_lat_surface.separation(surface, lats, lons)
    if mdt is not None:
        sep = sep - mdt
    return sep


def write_grid(path, grid, sep):
    # Every node with a value, not only those wet in the water-level file
    # read: a node that dries now and then (STOFS wets and dries its mesh)
    # keeps its separation, and the grid does not change from run to run.
    valid = np.isfinite(sep)
    encode_scalar_grib2(
        grid["lat0"], grid["lon0"], grid["inc_lat"], grid["inc_lon"], grid["ni"], grid["nj"],
        [np.where(valid, sep, 0.0)], [valid], [0], REFERENCE_DATE, 0, path,
        category=CATEGORY_SURFACE_PROPERTIES, parameter=PARAM_SEA_LEVEL_DEVIATION,
        bits_per_value=SEP_BITS_PER_VALUE)
    return valid


def regions_to_do(only=None):
    """(module, source id, mdt_url, region_id, region config) per region with a water level."""
    for module, source_id, mdt_url in SOURCES:
        for rid, r in module.REGIONS.items():
            if only and rid not in only:
                continue
            if r.get("waterlevel", True) is False:
                continue
            datum = r.get("vertical_datum")
            known = datum == "msl" or (datum == "model_native" and mdt_url is not None)
            if not known:
                print(f"  {rid}: no separation from {datum!r}, skipped", file=sys.stderr)
                continue
            yield module, source_id, mdt_url, rid, r


def build_region(module, source_id, mdt_url, rid, r, surface, out_dir, work_dir, mdt_cache):
    datum = r["vertical_datum"]
    wl_name = wl_filename(rid, datum)
    wl_path = os.path.join(work_dir, wl_name)
    download(f"{module.GITHUB_RELEASE_BASE}/{wl_name}", wl_path)
    grid, lats, lons, wet = read_grid(wl_path)

    mdt = None
    if datum == "model_native":
        if mdt_url not in mdt_cache:
            path = os.path.join(work_dir, f"mdt_{len(mdt_cache)}.nc")
            download(mdt_url, path)
            mdt_cache[mdt_url] = path
        mdt = mdt_at(mdt_cache[mdt_url], lats, lons)

    sep = separation_grid(lats, lons, surface, mdt)
    covered = int((np.isfinite(sep) & wet).sum())
    n_wet = int(wet.sum())
    if n_wet == 0 or covered / n_wet < MIN_COVERAGE:
        raise ValueError(f"separation known at {covered} of {n_wet} wet cells "
                         f"(needs {100 * MIN_COVERAGE:.0f}%)")

    tmp = os.path.join(work_dir, f"{rid}.grb2")
    valid = write_grid(tmp, grid, sep)
    with open(tmp, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    name = sep_filename(rid, datum, sha)
    path = os.path.join(out_dir, name)
    shutil.move(tmp, path)
    print(f"  {rid}: {name}, {covered}/{n_wet} wet cells, separation "
          f"{np.nanmin(sep[valid & wet]):.2f}..{np.nanmax(sep[valid & wet]):.2f} m", file=sys.stderr)
    return {
        "region_id": rid,
        "currents_source_id": source_id,
        "bounds": {"min_lat": round(float(lats.min()), 6), "max_lat": round(float(lats.max()), 6),
                   "min_lon": round(float(lons.min()), 6), "max_lon": round(float(lons.max()), 6)},
        "filename": name,
        "sha256": sha,
        "size_bytes": os.path.getsize(path),
        "from_datum": datum,
        "to_datum": TO_DATUM,
        "datum_method": DATUM_METHOD,
        "mdt": mdt_url,
    }


def compare(manifest, committed_path, only=None):
    """Differences between a rebuilt manifest and the committed one, for the
    regions in `only` (default: all)."""
    with open(committed_path) as f:
        committed = json.load(f)
    if only:
        committed["grids"] = [g for g in committed.get("grids", []) if g["region_id"] in only]

    def by_grid(grids):
        return {f"{g['region_id']} from {g['from_datum']}": g for g in grids}

    old, new = by_grid(committed.get("grids", [])), by_grid(manifest["grids"])
    diffs = [f"{key}: not in {committed_path}" for key in sorted(new.keys() - old.keys())]
    diffs += [f"{key}: listed in {committed_path} but not rebuilt"
              for key in sorted(old.keys() - new.keys())]
    diffs += [f"{key}: rebuilt as {new[key]['filename']}, listed as {old[key]['filename']}"
              for key in sorted(new.keys() & old.keys()) if new[key] != old[key]]
    if committed.get("surface_attribution") != manifest["surface_attribution"]:
        diffs.append("surface_attribution differs")
    return diffs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/datum_separation")
    parser.add_argument("--regions", default=None, help="Comma-separated region ids (default: all); the list "
                             "written and --check then cover only these")
    parser.add_argument("--surface", default=DEFAULT_SURFACE, help="MSL-LAT surface (MSLLAT2)")
    parser.add_argument("--check", metavar="MANIFEST", default=None,
                        help="Exit 3 unless the rebuilt grids are those MANIFEST lists "
                             "(datum_separation.json)")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    only = set(args.regions.split(",")) if args.regions else None

    todo = list(regions_to_do(only))
    problems = check_versions({source_id for _, source_id, mdt_url, _, _ in todo if mdt_url})
    for p in problems:
        print(f"  {p}", file=sys.stderr)
    if problems:
        print("A CMEMS dataset has a newer version than its pinned MDT: check the MDT and "
              "update CMEMS_MDT.", file=sys.stderr)
        sys.exit(4)

    header, surface = msl_lat_surface.read(args.surface)
    entries, failed = [], []
    with tempfile.TemporaryDirectory() as work_dir:
        mdt_cache = {}
        for module, source_id, mdt_url, rid, r in todo:
            try:
                entries.append(build_region(module, source_id, mdt_url, rid, r, surface,
                                            args.output_dir, work_dir, mdt_cache))
            except Exception as e:  # noqa: BLE001
                print(f"  {rid}: no separation grid: {type(e).__name__}: {e}", file=sys.stderr)
                traceback.print_exc()
                failed.append(rid)

    manifest = {
        "to_datum": TO_DATUM,
        "surface_attribution": header["attribution"],
        "grids": sorted(entries, key=lambda g: g["region_id"]),
    }
    with open(os.path.join(args.output_dir, MANIFEST_NAME), "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    print(f"{len(entries)} separation grids, {len(failed)} failed"
          + (f": {', '.join(failed)}" if failed else ""), file=sys.stderr)
    if not entries:
        sys.exit(1)
    if failed:
        sys.exit(2)
    if args.check:
        diffs = compare(manifest, args.check, only)
        for d in diffs:
            print(f"  {d}", file=sys.stderr)
        if diffs:
            built = os.path.join(args.output_dir, MANIFEST_NAME)
            if only:
                print(f"The rebuilt grids differ from {args.check}: merge the entries of the "
                      f"selected regions from {built} into it, or run a full rebuild and "
                      f"replace it.", file=sys.stderr)
            else:
                print(f"The rebuilt grids differ from {args.check}: replace it with "
                      f"{built} in a commit.", file=sys.stderr)
            sys.exit(3)


if __name__ == "__main__":
    main()
