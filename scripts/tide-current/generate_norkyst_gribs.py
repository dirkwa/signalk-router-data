#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
GRIB2 generator for MET Norway NorKyst v3 (800 m) forecast surface currents
along the Norwegian coast, read over OPeNDAP from thredds.met.no.

Pipeline: open the "best estimate" aggregation -> find the latest run from
forecast_reference_time -> per region, read only the grid window covering
the region at the surface level -> regrid onto a regular lat/lon grid with
the DCSM regridder (Delaunay on the source grid, triangles restricted to
grid neighbours, so water is never interpolated across land) -> blank open
sea farther than offshore_km from land -> write one multi-message GRIB2 per
region with the shared grib2_writer tail.

Source facts (checked on the live server, Nov 2026):
  - Dataset norkystv3_800m_m00_be: polar-stereographic ROMS grid, Y x X =
    1148 x 2747 with 2-D lon/lat. The legacy fou-hi/norkyst800m-1h product
    stopped on 2025-10-05.
  - u_eastward / v_northward are already rotated to east/north (m/s), on
    z-levels; depth index 0 is the surface (0 m). Land is _FillValue.
  - One run per day at 00 UTC, hourly to about +120 h. `time` is a long
    best-estimate axis (analysis hours of earlier runs followed by the
    latest forecast), so the hours are selected relative to
    forecast_reference_time.
  - Licence CC-BY-4.0, MET Norway.

Water level: zeta (sea_surface_elevation, "Sea surface height above geoid",
2-D, no depth axis) is regridded with the currents regridder and written to
`<region>_wl_native.grb2` (waterlevel_writer.py). It is optional: nothing in
that path can lose or change the currents file, which is written first. The
water-level cells are a subset of the currents cells (same offshore cut).
zeta is above the geoid, so it includes the mean dynamic topography and is
not MSL (tagged model_native). The model has no wetting/drying (depth >= 10 m
everywhere), so no depth rule is needed. A few closed-basin cells are stuck
(range < 1 cm over the run; the source has 1 mm resolution); they are
dropped from the source. If zeta cannot be read (after two attempts), or the
water-level time budget is used, water level is skipped for the remaining
regions of the run, which then exits 2.

Usage:
    python generate_norkyst_gribs.py [--output-dir DIR] [--regions r1,r2]
        [--forecast-hours N] [--no-waterlevel]

Requires: numpy, scipy, netCDF4 (with OPeNDAP support, as in the PyPI
wheels), eccodes.
"""

import argparse
import os
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

from grib2_writer import encode_grib2, retry
from generate_dcsm_gribs import KM_PER_DEG_LAT, _project, build_regridder, target_axes
from waterlevel import regrid_wet
from waterlevel_writer import enough_wl_steps, try_write_waterlevel, wl_hour_usable

_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import norkyst  # noqa: E402

REGIONS = norkyst.REGIONS
DATASET_URL = norkyst.DATASET_URL

# Source cells this far outside a region box are still read, so the
# triangulation reaches the box edges.
CROP_MARGIN_DEG = 0.03
# Hours per OPeNDAP request: a 1000 x 1000 window is ~2 MB per hour per
# component, keeping each request well below the server's size limit.
HOURS_PER_REQUEST = 12
# A water-level source cell that is finite at every step and moves less than
# this over the run is stuck (a closed basin in the model), not tidal. Only
# judged with at least one full tide (~12.4 h) of steps.
STUCK_RANGE_M = 0.01
MIN_STEPS_FOR_STUCK_CHECK = 13
# Wall-clock budget for the water-level steps of a run, from the very start
# of main() (so the dataset open counts). The workflow times out at 90 min
# and uploads afterwards, so slow zeta reads must not eat the currents. A
# region whose water-level step would start after the budget skips it, a zeta
# read checks it before every chunk, and the later regions skip too.
WL_TIME_BUDGET_S = 40 * 60
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _open():
    ds = netCDF4.Dataset(DATASET_URL)
    ds.set_auto_mask(True)
    return ds


def _seconds(var) -> np.ndarray:
    units = getattr(var, "units", "")
    if not units.startswith("seconds since 1970-01-01"):
        raise RuntimeError(f"unexpected time units {units!r}")
    return np.ma.filled(var[:], np.nan).astype(np.float64)


def select_hours(ds, min_hours: int, max_hours: int) -> tuple:
    """(run datetime, [(time index, lead hour), ...]) for the contiguous
    hourly slots from the run time up to +max_hours. Fails if fewer than
    +min_hours are available."""
    ref = float(np.ravel(_seconds(ds["forecast_reference_time"]))[0])
    run = EPOCH + timedelta(seconds=ref)
    t = _seconds(ds["time"])
    # The best-estimate axis is long; the run is at its tail.
    first = int(np.searchsorted(t, ref - 1.0))
    picked = {}
    for i in range(first, t.size):
        lead = (t[i] - ref) / 3600.0
        if 0 <= lead <= max_hours + 1e-6 and abs(lead - round(lead)) < 1e-6:
            picked.setdefault(int(round(lead)), i)
    last = -1
    while last + 1 in picked:
        last += 1
    if last < min_hours:
        raise RuntimeError(f"run {run:%Y-%m-%d %HZ} only reaches +{last} h (need +{min_hours} h)")
    return run, [(picked[h], h) for h in range(last + 1)]


def crop_window(lat, lon, bounds: dict, m_lat: float = CROP_MARGIN_DEG,
                m_lon: float = CROP_MARGIN_DEG) -> tuple:
    inside = ((lon >= bounds["min_lon"] - m_lon) & (lon <= bounds["max_lon"] + m_lon)
              & (lat >= bounds["min_lat"] - m_lat) & (lat <= bounds["max_lat"] + m_lat))
    r, c = np.where(inside)
    if r.size == 0:
        raise RuntimeError("region lies outside the model grid")
    return slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1)


def read_surface(ds, name, slots, rs, cs) -> np.ndarray:
    """(n_hours, ny, nx) float64 with NaN on land, read in chunks of
    consecutive time indices."""
    out = []
    idx = [ti for ti, _ in slots]
    for k in range(0, len(idx), HOURS_PER_REQUEST):
        chunk = idx[k:k + HOURS_PER_REQUEST]
        lo, hi = chunk[0], chunk[-1] + 1
        if hi - lo != len(chunk):
            raise RuntimeError(f"{name}: time indices not contiguous")
        block = retry(lambda: ds[name][lo:hi, 0, rs, cs], label=f"{name}[{lo}:{hi}]")
        out.append(np.ma.filled(block.astype(np.float64), np.nan))
    return np.concatenate(out, axis=0)


class WlBudgetExceeded(RuntimeError):
    """The water-level time budget ran out (see WL_TIME_BUDGET_S)."""


def _read_zeta_chunk(ds, lo, hi, rs, cs, deadline):
    """One attempt at one zeta chunk. The deadline is checked before every
    attempt, not only before every chunk: a stalled DAP transfer can take
    ~30 min before it fails, so a retry started after the budget could push the
    job past its 90-min limit. The chunk check in read_zeta passed before the
    first attempt, so WlBudgetExceeded can only come from the last attempt and
    leaves retry() without another wait."""
    if deadline is not None and time.monotonic() > deadline:
        raise WlBudgetExceeded("time budget used")
    return ds["zeta"][lo:hi, rs, cs]


def read_zeta(ds, slots, rs, cs, deadline=None) -> np.ndarray:
    """(n_hours, ny, nx) float64 sea surface height with NaN for fill. zeta is
    2-D (no depth axis). Two attempts per chunk, not three: the regions run one
    after another, so retries here delay the currents of every later region.
    Any chunk failing raises; there is no partial result. With a deadline
    (time.monotonic()), WlBudgetExceeded is raised before a chunk that would
    start after it."""
    out = []
    idx = [ti for ti, _ in slots]
    for k in range(0, len(idx), HOURS_PER_REQUEST):
        chunk = idx[k:k + HOURS_PER_REQUEST]
        lo, hi = chunk[0], chunk[-1] + 1
        if deadline is not None and time.monotonic() > deadline:
            raise WlBudgetExceeded("time budget used")
        if hi - lo != len(chunk):
            raise RuntimeError("zeta: time indices not contiguous")
        block = retry(lambda: _read_zeta_chunk(ds, lo, hi, rs, cs, deadline),
                      label=f"zeta[{lo}:{hi}]", attempts=2)
        out.append(np.ma.filled(block.astype(np.float64), np.nan))
    return np.concatenate(out, axis=0)


def stuck_cells(z: np.ndarray, wet: np.ndarray) -> np.ndarray:
    """(ny, nx) bool: wet cells that are finite at every step and whose
    peak-to-peak is below STUCK_RANGE_M. Empty with fewer than
    MIN_STEPS_FOR_STUCK_CHECK steps. Reduces only over all-finite cells, so
    land (all NaN) never reaches a max/min."""
    stuck = np.zeros(wet.shape, dtype=bool)
    if z.shape[0] < MIN_STEPS_FOR_STUCK_CHECK:
        return stuck
    cand = wet & np.isfinite(z).all(axis=0)
    if not cand.any():
        return stuck
    zc = z[:, cand]
    stuck[cand] = (zc.max(axis=0) - zc.min(axis=0)) < STUCK_RANGE_M
    return stuck


def land_cells(ds, lat, lon, bounds: dict, time_index: int, km: float) -> tuple:
    """lat/lon of the land cells within km of the region box. Read from a
    window padded by km (one hour of u only), so land just outside the box
    still counts when measuring how far a sea cell is from the coast."""
    mid = np.radians(0.5 * (bounds["min_lat"] + bounds["max_lat"]))
    pad_lat = km / KM_PER_DEG_LAT
    pad_lon = km / (KM_PER_DEG_LAT * np.cos(mid))
    rs, cs = crop_window(lat, lon, bounds, pad_lat, pad_lon)
    u = retry(lambda: ds["u_eastward"][time_index, 0, rs, cs], label="land mask")
    land = np.ma.getmaskarray(u)
    return lat[rs, cs][land], lon[rs, cs][land]


def offshore_mask(land_lat, land_lon, lats, lons, km: float) -> np.ndarray:
    """True for target cells within km of a land cell."""
    lon_g, lat_g = np.meshgrid(lons, lats)
    if land_lat.size == 0:
        return np.zeros(lat_g.shape, dtype=bool)
    lat0 = float(np.mean(lats))
    tree = cKDTree(_project(land_lon, land_lat, lat0))
    d, _ = tree.query(_project(lon_g.ravel(), lat_g.ravel(), lat0), distance_upper_bound=km)
    return np.isfinite(d).reshape(lat_g.shape)


def process_region(rid, r, ds, lat, lon, run, slots, out_dir, waterlevel=True, wl_state=None):
    out = os.path.join(out_dir, f"{rid}_currents.grb2")
    rs, cs = crop_window(lat, lon, r["bounds"])
    lat2d, lon2d = lat[rs, cs], lon[rs, cs]
    lats, lons = target_axes(r["bounds"], r["target_res_lat_deg"], r["target_res_lon_deg"])
    nj, ni = len(lats), len(lons)

    u = read_surface(ds, "u_eastward", slots, rs, cs)
    v = read_surface(ds, "v_northward", slots, rs, cs)
    wet = np.isfinite(u[0]) & np.isfinite(v[0])
    if (np.isfinite(u) != wet).any() or (np.isfinite(v) != wet).any():
        raise RuntimeError(f"{rid}: land mask changes between hours")

    mat, valid, st = build_regridder(lat2d, lon2d, wet, lats, lons)
    if r.get("offshore_km"):
        km = float(r["offshore_km"])
        land_lat, land_lon = land_cells(ds, lat, lon, r["bounds"], slots[0][0], km)
        near = offshore_mask(land_lat, land_lon, lats, lons, km)
        valid = valid & near
    print(f"  {rid}: source window {lat2d.shape[0]}x{lat2d.shape[1]}, {int(wet.sum())} wet cells; "
          f"target {ni}x{nj}, {int(valid.sum())} valid after offshore cut "
          f"({st['valid']} before; {st['interp']} interpolated, {st['nearest']} nearest)",
          file=sys.stderr)

    au, av, avu, ah = [], [], [], []
    for k, (_, lead) in enumerate(slots):
        au.append((mat @ u[k][wet]).reshape(nj, ni))
        av.append((mat @ v[k][wet]).reshape(nj, ni))
        avu.append(valid)
        ah.append(lead)

    encode_grib2(
        float(lats[0]), float(lons[0]), float(r["target_res_lat_deg"]), float(r["target_res_lon_deg"]),
        ni, nj, au, av, avu, avu, ah,
        int(f"{run:%Y%m%d}"), run.hour * 100, out,
        bits_per_value=r.get("bits_per_value"),
    )
    if not waterlevel:
        return out, True
    u = v = au = av = None  # free memory (~0.6 GB each for norkyst_north at 73 h)
    return out, _write_region_waterlevel(
        rid, r, ds, rs, cs, slots, wet, mat, valid, lats, lons, ni, nj, avu, ah, run, out_dir,
        wl_state)


def _write_region_waterlevel(rid, r, ds, rs, cs, slots, wet, mat, valid, lats, lons, ni, nj,
                             cur_valid, hours, run, out_dir, wl_state):
    """The optional water-level file. Never raises: the currents are already
    written, any error only costs the water-level file (returns False).
    wl_state["zeta_failed"] is set when zeta could not be read."""
    try:
        deadline = (wl_state or {}).get("deadline")
        if deadline is not None and time.monotonic() > deadline:
            print(f"  {rid}: water level skipped: time budget used", file=sys.stderr)
            wl_state["zeta_failed"] = True
            wl_state["stop_reason"] = "the time budget was used"
            return False
        try:
            z = read_zeta(ds, slots, rs, cs, deadline=deadline)
        except Exception as e:
            if wl_state is not None:
                wl_state["zeta_failed"] = True
                wl_state["stop_reason"] = ("the time budget was used"
                                           if isinstance(e, WlBudgetExceeded)
                                           else "an earlier zeta read failure")
            raise
        stuck = stuck_cells(z, wet)
        if stuck.any():
            print(f"  {rid}: {int(stuck.sum())} stuck source cells dropped from water level",
                  file=sys.stderr)
        wl, wl_valid, wl_hours = [], [], []
        for k, (_, lead) in enumerate(slots):
            wl_wet_k = wet & np.isfinite(z[k]) & ~stuck
            out_k, ok_k = regrid_wet(mat, valid.ravel(), z[k][wet], wl_wet_k[wet])
            ok_k = ok_k.reshape(nj, ni)
            if not wl_hour_usable(r, ok_k, valid):
                print(f"  {rid}: +{lead} h: water level too sparse, hour dropped", file=sys.stderr)
                continue
            wl.append(out_k.reshape(nj, ni))
            wl_valid.append(ok_k)
            wl_hours.append(lead)
        if not enough_wl_steps(rid, r, len(wl_hours), len(slots)):
            return False
        arr = {
            "lat0": float(lats[0]), "lon0": float(lons[0]),
            "inc_lat": float(r["target_res_lat_deg"]), "inc_lon": float(r["target_res_lon_deg"]),
            "ni": ni, "nj": nj, "hours": hours, "valid": cur_valid,
            "wl": wl, "wl_valid": wl_valid, "wl_hours": wl_hours,
            "bd": int(f"{run:%Y%m%d}"), "bt": run.hour * 100,
        }
        return try_write_waterlevel(rid, r, arr, out_dir)
    except Exception as e:
        print(f"  {rid}: water level ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
        traceback.print_exc()
        return False


def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/norkyst_gribs")
    parser.add_argument("--regions", default=None,
                        help="Comma-separated region ids (default: all)")
    parser.add_argument("--forecast-hours", type=int, default=None,
                        help="Require and write exactly this horizon (testing only)")
    parser.add_argument("--no-waterlevel", action="store_true",
                        help="Do not read zeta or write the water-level files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    selected = args.regions.split(",") if args.regions else list(REGIONS)
    unknown = [rid for rid in selected if rid not in REGIONS]
    if unknown:
        sys.exit(f"Unknown region id(s): {', '.join(unknown)}")

    try:
        ds = retry(_open, label="open dataset")
        fh = args.forecast_hours
        want = fh if fh is not None else max(REGIONS[rid]["forecast_hours"] for rid in selected)
        run, slots = select_hours(ds, want, want)
        print(f"Run {run:%Y-%m-%d %HZ}, lead hours {slots[0][1]}..{slots[-1][1]} "
              f"({len(slots)} steps)", file=sys.stderr)
        lat = retry(lambda: np.ma.filled(ds["lat"][:].astype(np.float64), np.nan), label="lat")
        lon = retry(lambda: np.ma.filled(ds["lon"][:].astype(np.float64), np.nan), label="lon")
    except Exception as e:
        print(f"Cannot read the dataset: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)

    generated, failed, wl_failed = 0, [], []
    wl_state = {"zeta_failed": False, "stop_reason": "", "deadline": t0 + WL_TIME_BUDGET_S}
    try:
        for rid in selected:
            r = REGIONS[rid]
            print(f"\n=== {rid} ({r['name']}) ===", file=sys.stderr)
            h = fh if fh is not None else r["forecast_hours"]
            wl_wanted = (not args.no_waterlevel) and r.get("waterlevel", True)
            if wl_wanted and wl_state["zeta_failed"]:
                print(f"  {rid}: water level skipped: {wl_state['stop_reason']}",
                      file=sys.stderr)
                wl_wanted = False
                wl_skipped = True
            else:
                wl_skipped = False
            try:
                path, wl_ok = process_region(rid, r, ds, lat, lon, run,
                                             [s for s in slots if s[1] <= h], args.output_dir,
                                             waterlevel=wl_wanted, wl_state=wl_state)
            except Exception as e:
                print(f"  {rid}: ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
                traceback.print_exc()
                failed.append(rid)
                continue
            print(f"  {os.path.basename(path)}: {os.path.getsize(path)} bytes", file=sys.stderr)
            generated += 1
            if not wl_ok or wl_skipped:
                wl_failed.append(rid)
    finally:
        ds.close()

    # Same exit codes as the other generators: 1 = nothing produced,
    # 2 = some regions failed, or lost their water-level file (the workflow
    # still uploads the others).
    if generated == 0:
        print("\nNo GRIB2 files generated — failing.", file=sys.stderr)
        sys.exit(1)
    if failed:
        print(f"\n{len(failed)} region(s) failed: {', '.join(failed)} — failing.", file=sys.stderr)
    if wl_failed:
        print(f"\nWater level failed for {len(wl_failed)} region(s): "
              f"{', '.join(wl_failed)} — failing.", file=sys.stderr)
    if failed or wl_failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
