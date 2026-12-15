#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
GRIB2 generator for ECCC CIOPS surface currents (Canada).

Downloads the 0.5 m surface velocity files (SeaWaterVelocityX/Y) of the
latest complete CIOPS-East / CIOPS-West / CIOPS-Salish Sea run from the MSC
Datamart, cuts each into the regions in sources/eccc_ciops.py, and encodes
one multi-message GRIB2 file per region with the shared grib2_writer tail
(same wire format as the OFS/IBI generators — zero plugin changes).

Like IBI, the source is already a regular lat/lon grid with true
east/north components (see sources/eccc_ciops.py for the live checks), so
there is no regridding or vector rotation. Differences from IBI:

  - The Datamart only has whole-domain files, one file per variable per
    forecast hour (CIOPS-East is ~1.9 MB per file), so every hour is
    downloaded, cut into all of its domain's regions in memory and dropped.
  - Coordinate axes are rebuilt as first + k * increment from a linear fit
    of the file's own axis: the Salish Sea axes are stored as float32 and
    jitter by ~0.4% of a cell, and an end latitude has been seen masked in
    a CIOPS-East file. A fit-residual check (check_uniform's tolerance)
    still aborts on a genuinely non-uniform grid.
  - Optional wet-aware block pooling per region (pool_step), shared with
    the OFS generator via grib2_writer.pool_weighted.

GRIB2 files go to --output-dir. This script only writes files — uploading to
the rolling GitHub Release is done by .github/workflows/generate-ciops-gribs.yml
and the catalog entry comes from sources/eccc_ciops.py.

Usage:
    python generate_ciops_gribs.py [--output-dir DIR] [--regions r1,r2]
                                   [--forecast-hours N] [--run YYYYMMDDHH]
                                   [--no-waterlevel]

Water level: the SeaSfcHeight_Sfc file (sossheig) of each hour is fetched
next to the velocities and written per region as <rid>_wl_native.grb2 (see
waterlevel_writer.py). It is optional: a missing file, grid mismatch or failed
check only drops that hour or file, never the currents; the run then exits 2
if a region lost its water-level file.

Requires: numpy, netCDF4, eccodes (not installed by the weekly index
generator — this script runs in its own workflow).
"""

import argparse
import os
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import netCDF4
import numpy as np

from grib2_writer import UNIFORMITY_TOLERANCE_FRACTION, encode_grib2, pool_weighted, retry
from waterlevel_writer import (
    DEFAULT_MIN_WL_STEP_FRACTION, enough_wl_steps, try_write_waterlevel, wl_hour_usable,
)

_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import eccc_ciops  # noqa: E402

REGIONS = eccc_ciops.REGIONS
DOMAINS = eccc_ciops.DOMAINS

USER_AGENT = "signalk-router-data-ciops/1.0"
HTTP_TIMEOUT = 60
DOWNLOAD_WORKERS = 8
# Velocities beyond this (m/s) are treated as missing — guards against an
# unmasked fill value slipping through (CIOPS uses 1e20).
MAX_ABS_VELOCITY = 20.0
# Sea surface heights beyond this (m) are treated as missing: only catches an
# unmasked fill value (1e20). netCDF4's auto-mask already masks values outside
# the file's valid_min/max (+-30 m); outliers between 12 m and that are left to
# check_waterlevel's 12 m rule, which fails the file instead of hiding them.
FILL_GUARD_WL_M = 100.0
# How many past days of runs to probe when looking for a complete run.
SEARCH_DAYS = 2


def _request(url: str, method: str = "GET") -> urllib.request.Request:
    return urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})


def _exists(url: str) -> bool:
    try:
        with urllib.request.urlopen(_request(url, "HEAD"), timeout=HTTP_TIMEOUT) as r:
            return r.status == 200
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(_request(url), timeout=HTTP_TIMEOUT) as r:
        return r.read()


def find_latest_run(domains: list, last_hour: int, now: datetime) -> tuple:
    """Newest (YYYYMMDD, HH) whose last forecast hour exists for every
    needed domain and both components. Files of a run appear in hour order,
    so the last hour being present means the run is complete."""
    for back in range(SEARCH_DAYS):
        d = (now - timedelta(days=back)).strftime("%Y%m%d")
        for hh in reversed(eccc_ciops.RUN_HOURS):
            run_time = datetime.strptime(d + hh, "%Y%m%d%H").replace(tzinfo=timezone.utc)
            if run_time > now:
                continue
            ok = all(
                retry(_exists, label=f"probe {dom} {d}T{hh}Z", attempts=3, delay=10,
                      url=eccc_ciops.file_url(dom, d, hh, comp, last_hour))
                for dom in domains for comp in ("X", "Y")
            )
            print(f"  run {d}T{hh}Z: {'complete' if ok else 'incomplete/missing'}", file=sys.stderr)
            if ok:
                return d, hh
    return None


def _regular_axis(values, name: str, label: str) -> tuple:
    """Fit first + k * inc to a 1-D coordinate axis (ignoring masked/NaN
    entries), returning (first, inc, n). Raises if the fit residual shows
    a genuinely non-uniform axis."""
    a = np.ma.filled(np.ma.masked_invalid(np.ma.asarray(values, dtype=np.float64)), np.nan)
    k = np.arange(a.size, dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        raise ValueError(f"{label}: {name} axis has fewer than 2 valid values")
    inc, first = np.polyfit(k[ok], a[ok], 1)
    # Same tolerance as check_uniform, but measured against the fitted line
    # so a masked entry (a gap in a[ok]) doesn't read as a 2-cell step.
    max_dev = float(np.max(np.abs(a[ok] - (first + inc * k[ok]))))
    if max_dev > abs(inc) * UNIFORMITY_TOLERANCE_FRACTION:
        raise ValueError(f"{label}: {name} axis not uniform (max deviation {max_dev:.6f} deg "
                         f"from a regular {inc:.6f} deg axis) — aborting")
    return float(first), float(inc), a.size


def _region_slices(lat0, inc_lat, nlat, lon0, inc_lon, nlon, b: dict) -> tuple:
    lat = lat0 + inc_lat * np.arange(nlat)
    lon = lon0 + inc_lon * np.arange(nlon)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    j = np.nonzero((lat >= b["min_lat"]) & (lat <= b["max_lat"]))[0]
    i = np.nonzero((lon >= b["min_lon"]) & (lon <= b["max_lon"]))[0]
    if j.size == 0 or i.size == 0:
        raise ValueError(f"region bounds {b} outside the domain grid")
    return slice(j[0], j[-1] + 1), slice(i[0], i[-1] + 1), float(lat[j[0]]), float(lon[i[0]])


def _read_component(data: bytes, var: str, label: str) -> tuple:
    ds = netCDF4.Dataset("inmemory.nc", memory=data)
    try:
        ds.set_auto_mask(True)
        lat = ds["latitude"][:]
        lon = ds["longitude"][:]
        arr = np.ma.filled(ds[var][0].astype(np.float64), np.nan)
    finally:
        ds.close()
    arr[~np.isfinite(arr) | (np.abs(arr) > MAX_ABS_VELOCITY)] = np.nan
    return lat, lon, arr


def _read_ssh(data: bytes, label: str) -> tuple:
    """(lat, lon, sea surface height in m, NaN where missing) of a
    SeaSfcHeight_Sfc file."""
    ds = netCDF4.Dataset("inmemory.nc", memory=data)
    try:
        ds.set_auto_mask(True)
        lat = ds["latitude"][:]
        lon = ds["longitude"][:]
        arr = np.ma.filled(ds["sossheig"][0].astype(np.float64), np.nan)
    finally:
        ds.close()
    arr[~np.isfinite(arr) | (np.abs(arr) > FILL_GUARD_WL_M)] = np.nan
    return lat, lon, arr


def max_failed_ssh_hours(regions: list, n_hours: int) -> int:
    """Circuit breaker limit: the number of SSH hours a domain may lose before
    water level can no longer pass the step-fraction rule anyway (the hours the
    strictest region's min_wl_step_fraction tolerates missing, plus one).
    Bounds the delay when SSH is down while the velocity files are fine."""
    frac = max(r.get("min_wl_step_fraction", DEFAULT_MIN_WL_STEP_FRACTION) for r in regions)
    return int((1 - frac) * n_hours + 1e-9) + 1


def _raw_axis(a):
    """The stored coordinate values, ignoring the mask: two files whose
    latitude has different valid_min/max mask different entries of the same
    values, which must not read as a different grid."""
    return np.asarray(np.ma.getdata(a), dtype=np.float64)


def process_domain(domain: str, rids: list, run_date: str, run_hour: str,
                   hours: list, out_dir: str, waterlevel: bool = True) -> dict:
    """Download every hour of one domain and encode all of its regions.
    Returns {region_id: (output path or None, water-level ok)}; water level
    is ok when it was not requested."""
    label = f"{domain} {run_date}T{run_hour}Z"
    grid = {}       # domain-wide axis description, fixed by the first file
    slabs = {rid: {"u": [], "v": [], "valid": [], "hours": [],
                   "wl": [], "wl_valid": [], "wl_hours": [], "wl_thin": 0} for rid in rids}
    meta = {}       # per-region (lat0, lon0, inc_lat, inc_lon, ni, nj)
    # Set once water level is given up for the whole domain: no further SSH
    # files are fetched (fetch_hour runs in the download threads).
    wl_off = threading.Event()
    ssh_failed = {"n": 0}
    ssh_limit = max_failed_ssh_hours([REGIONS[rid] for rid in rids], len(hours))
    ssh_lock = threading.Lock()

    def fetch_ssh(h, attempts=2, delay=5):
        """The SSH file of hour h, or None when water level is off. wl_off is
        checked before every attempt (also the one after the backoff); a
        request already started may still finish. After ssh_limit failed hours
        water level could not pass the step-fraction rule any more and is
        given up for the domain."""
        url = eccc_ciops.wl_file_url(domain, run_date, run_hour, h)
        for attempt in range(1, attempts + 1):
            if wl_off.is_set():
                return None
            try:
                return _fetch(url)
            except Exception as e:
                if attempt < attempts:
                    print(f"  {label} SSH+{h:03d}: attempt {attempt}/{attempts} failed "
                          f"({type(e).__name__}: {e}); retrying in {delay}s", file=sys.stderr)
                    time.sleep(delay)
                    continue
                print(f"  {label} +{h:03d}h: no sea surface height ({type(e).__name__}: {e})",
                      file=sys.stderr)
        with ssh_lock:
            ssh_failed["n"] += 1
            if ssh_failed["n"] >= ssh_limit and not wl_off.is_set():
                print(f"  {label}: sea surface height failed for {ssh_failed['n']} hours; "
                      f"no water level for this domain", file=sys.stderr)
                wl_off.set()
        return None

    def fetch_hour(h):
        ux = retry(_fetch, label=f"{label} X+{h:03d}",
                   url=eccc_ciops.file_url(domain, run_date, run_hour, "X", h))
        vy = retry(_fetch, label=f"{label} Y+{h:03d}",
                   url=eccc_ciops.file_url(domain, run_date, run_hour, "Y", h))
        # Water level never costs the currents hour: fewer attempts than the
        # velocities (a missing file is not worth a long wait x hours).
        sb = fetch_ssh(h) if waterlevel else None
        return h, ux, vy, sb

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        # map() yields in submission order, so hours stay ascending. It submits
        # every hour at once, so finished downloads wait in memory (at most one
        # hour's files per hour not yet cut, ~2 MB each for CIOPS-East) until
        # the loop below reaches them; the bytes are dropped once cut.
        for h, xb, yb, sb in pool.map(fetch_hour, hours):
            lat, lon, u = _read_component(xb, "vozocrtx", label)
            lat_v, lon_v, v = _read_component(yb, "vomecrty", label)
            del xb, yb
            if not grid:
                lat0, inc_lat, nlat = _regular_axis(lat, "latitude", label)
                lon0, inc_lon, nlon = _regular_axis(lon, "longitude", label)
                if inc_lat <= 0 or inc_lon <= 0:
                    raise ValueError(f"{label}: expected ascending lat/lon axes")
                grid.update(lat0=lat0, inc_lat=inc_lat, nlat=nlat,
                            lon0=lon0, inc_lon=inc_lon, nlon=nlon)
                for rid in rids:
                    js, is_, rlat0, rlon0 = _region_slices(
                        lat0, inc_lat, nlat, lon0, inc_lon, nlon, REGIONS[rid]["bounds"])
                    meta[rid] = (js, is_, rlat0, rlon0)
            if u.shape != (grid["nlat"], grid["nlon"]) or v.shape != u.shape \
                    or len(lat_v) != grid["nlat"] or len(lon_v) != grid["nlon"]:
                raise ValueError(f"{label}: grid shape changed at +{h:03d}h")

            valid = np.isfinite(u) & np.isfinite(v)
            for rid in rids:
                js, is_, _, _ = meta[rid]
                step = REGIONS[rid].get("pool_step", 1)
                # Copy: a basic slice is a view that would keep this hour's
                # full-domain arrays (~22 MB for CIOPS-East) alive until
                # encoding, i.e. ~1 GB across 48 hours.
                ru, rv, rvalid = u[js, is_].copy(), v[js, is_].copy(), valid[js, is_].copy()
                if step > 1:
                    ru, cnt = pool_weighted(ru, rvalid, step)
                    rv, _ = pool_weighted(rv, rvalid, step)
                    rvalid = cnt > 0
                s = slabs[rid]
                s["u"].append(ru)
                s["v"].append(rv)
                s["valid"].append(rvalid)
                s["hours"].append(h)

            if sb is None or wl_off.is_set():
                continue
            # Water level from here on: any problem drops this hour (read
            # error) or the whole domain (grid mismatch), never the currents.
            try:
                lat_z, lon_z, z = _read_ssh(sb, label)
                # Same axes as this hour's velocity file (raw values, mask
                # ignored), within a hundredth of a cell: lengths alone would
                # not catch a shift.
                if len(lat_z) != grid["nlat"] or len(lon_z) != grid["nlon"] \
                        or z.shape != (grid["nlat"], grid["nlon"]) \
                        or not (np.allclose(_raw_axis(lat_z), _raw_axis(lat), rtol=0,
                                            atol=0.01 * grid["inc_lat"], equal_nan=True)
                                and np.allclose(_raw_axis(lon_z), _raw_axis(lon), rtol=0,
                                                atol=0.01 * grid["inc_lon"], equal_nan=True)):
                    print(f"  {label}: sea surface height grid ({z.shape}, {len(lat_z)}x"
                          f"{len(lon_z)}) differs from the velocity grid "
                          f"({grid['nlat']}x{grid['nlon']}); no water level for this domain",
                          file=sys.stderr)
                    wl_off.set()
                    for s in slabs.values():
                        s["wl"], s["wl_valid"], s["wl_hours"] = [], [], []
                    continue
            except Exception as e:
                print(f"  {label} +{h:03d}h: sea surface height unreadable "
                      f"({type(e).__name__}: {e})", file=sys.stderr)
                continue
            finally:
                del sb
            # Only where there are currents this hour: a wet/dry model can
            # keep sea surface height finite on cells without velocities.
            zvalid = np.isfinite(z) & valid
            for rid in rids:
                js, is_, _, _ = meta[rid]
                step = REGIONS[rid].get("pool_step", 1)
                rz, rzv = z[js, is_].copy(), zvalid[js, is_].copy()
                if step > 1:
                    rz, cnt = pool_weighted(rz, rzv, step)
                    rzv = cnt > 0
                s = slabs[rid]
                if not wl_hour_usable(REGIONS[rid], rzv, s["valid"][-1]):
                    s["wl_thin"] += 1  # readable but (nearly) empty: dropped like a missing hour
                    continue
                s["wl"].append(rz.astype(np.float32))
                s["wl_valid"].append(rzv)
                s["wl_hours"].append(h)

    bd = int(run_date)
    bt = int(run_hour) * 100
    results = {}
    for rid in rids:
        s = slabs[rid]
        js, is_, rlat0, rlon0 = meta[rid]
        step = REGIONS[rid].get("pool_step", 1)
        inc_lat = grid["inc_lat"] * step
        inc_lon = grid["inc_lon"] * step
        # A pooled cell's centre sits (step-1)/2 native cells in from its
        # first native cell.
        lat0 = rlat0 + grid["inc_lat"] * (step - 1) / 2.0
        lon0 = rlon0 + grid["inc_lon"] * (step - 1) / 2.0
        nj, ni = s["u"][0].shape
        out = os.path.join(out_dir, f"{rid}_currents.grb2")
        geometry = (round(lat0, 6), round(lon0, 6), round(inc_lat, 6), round(inc_lon, 6))
        # Per-region isolation: one region failing to encode must not stop
        # the domain's other regions (main() reports the missing ones and
        # exits 2, so the workflow still uploads the rest).
        try:
            # Round the grid geometry to what GRIB2 stores (micro-degrees) so
            # the declared last grid point is consistent with Ni/Nj x increment.
            encode_grib2(*geometry, ni, nj,
                         s["u"], s["v"], s["valid"], s["valid"], s["hours"], bd, bt, out)
        except Exception as e:
            print(f"  {rid}: encode ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
            traceback.print_exc()
            results[rid] = (None, True)
            slabs[rid] = None
            continue
        wet = int(s["valid"][0].sum())
        print(f"  {rid}: {ni}x{nj} cells, {wet} wet, {len(s['hours'])} steps, "
              f"{os.path.getsize(out)} bytes", file=sys.stderr)
        wl_ok = True
        if waterlevel:
            wl_ok = False
            if s["wl_thin"] and not wl_off.is_set():
                print(f"  {rid}: water level dropped {s['wl_thin']} hour(s) whose sea surface "
                      f"height covers too few currents cells", file=sys.stderr)
            if not wl_off.is_set() and enough_wl_steps(rid, REGIONS[rid], len(s["wl_hours"]),
                                                  len(s["hours"])):
                arr = dict(lat0=geometry[0], lon0=geometry[1], inc_lat=geometry[2],
                           inc_lon=geometry[3], ni=ni, nj=nj, bd=bd, bt=bt,
                           hours=s["hours"], valid=s["valid"], wl=s["wl"],
                           wl_valid=s["wl_valid"], wl_hours=s["wl_hours"])
                wl_ok = try_write_waterlevel(rid, REGIONS[rid], arr, out_dir)
        slabs[rid] = None
        results[rid] = (out, wl_ok)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/ciops_gribs")
    parser.add_argument("--regions", default=None,
                        help="Comma-separated region ids to process (default: all regions)")
    parser.add_argument("--forecast-hours", type=int, default=None,
                        help="Override the forecast horizon for every region (testing only)")
    parser.add_argument("--run", default=None,
                        help="Use this run (YYYYMMDDHH) instead of the latest complete one")
    parser.add_argument("--no-waterlevel", action="store_true",
                        help="Skip the water-level file and do not fetch the SeaSfcHeight files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    selected = args.regions.split(",") if args.regions else list(REGIONS.keys())
    unknown = [r for r in selected if r not in REGIONS]
    for r in unknown:
        print(f"Unknown region id: {r}", file=sys.stderr)
    selected = [r for r in selected if r in REGIONS]
    if not selected:
        sys.exit(1)

    by_domain = {}
    for rid in selected:
        by_domain.setdefault(REGIONS[rid]["domain"], []).append(rid)
    max_hours = max(args.forecast_hours or REGIONS[r]["forecast_hours"] for r in selected)

    if args.run:
        run_date, run_hour = args.run[:8], args.run[8:10]
    else:
        found = find_latest_run(sorted(by_domain), max_hours, datetime.now(timezone.utc))
        if not found:
            print("No complete CIOPS run found on the Datamart — failing.", file=sys.stderr)
            sys.exit(1)
        run_date, run_hour = found
    print(f"Using CIOPS run {run_date}T{run_hour}Z", file=sys.stderr)

    generated, failed, wl_failed = 0, list(unknown), []
    for domain, rids in by_domain.items():
        hours = list(range(1, max(args.forecast_hours or REGIONS[r]["forecast_hours"]
                                  for r in rids) + 1))
        print(f"\n=== {domain}: {', '.join(rids)} ({len(hours)} h) ===", file=sys.stderr)
        try:
            results = process_domain(domain, rids, run_date, run_hour, hours, args.output_dir,
                                     waterlevel=not args.no_waterlevel)
        except Exception as e:
            print(f"  {domain}: ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
            traceback.print_exc()
            results = {}
        for rid in rids:
            path, wl_ok = results.get(rid, (None, True))
            if path and os.path.exists(path):
                generated += 1
                if not wl_ok:
                    wl_failed.append(rid)
            else:
                print(f"  {rid}: Failed to generate GRIB2", file=sys.stderr)
                failed.append(rid)

    # Same exit-code contract as generate_ibi_gribs.py: 1 = nothing produced,
    # 2 = some regions failed, or lost their water-level file (the workflow
    # still uploads the others).
    if generated == 0:
        print("\nNo GRIB2 files generated for any region — failing.", file=sys.stderr)
        sys.exit(1)
    if failed:
        print(f"\n{len(failed)} region(s) failed to generate: {', '.join(failed)} — failing.",
              file=sys.stderr)
    if wl_failed:
        print(f"\nWater level failed for {len(wl_failed)} region(s): "
              f"{', '.join(wl_failed)} — failing.", file=sys.stderr)
    if failed or wl_failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
