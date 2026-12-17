#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Water-level GRIB2 files for the BSH surface-current regions.

The BSH current files (sources/bsh_currents.py) are linked straight to the
BSH FTP; we do not produce them, and nothing here reads or changes them
beyond taking their grid and land mask. Their water level comes from the same
model (BSH HBM), published separately as NetCDF:

    <HBM_BASE>/elev_<grid>/BSHHBMNOKU_WATERLEVEL_<grid>_<YYYYMMDDHH>-<h0>-<h1>.nc

Source facts (checked on the live server, 2026-12-16):
  - `elev(time, lat, lon)` int16, scale 0.001 m, _FillValue -9999, "sea
    surface elevation above model reference level" (README: relative to mean
    sea level; not a defined MSL, so tagged model_native). Dry cells are
    masked, so the mask changes per step.
  - 6-hour chunks of 24 quarter-hour steps (h0:15 .. h1:00), lat descending.
  - Grids: `ku` 30" x 50" (every fine currents grid is a window of it, offset
    < 1e-4 deg); `noku` 3' x 5' (`no` and `ba`). Plain `elev_no` is blank
    where the fine grid is nested, so it is not used.
  - Four runs a day; only the latest is in the folder and it is rewritten in
    place (0-byte files seen mid-update).
  - Licence CC BY 4.0, BSH.

Pipeline: list elev_<grid> for the grids needed -> take the newest run stamp
and require every chunk up to --forecast-hours to be listed with a size > 0 ->
download -> list again (a changed size means BSH was rewriting the run: wait,
try once more) -> keep the full-hour steps (lead hours 1..N) -> per region,
take grid and mask from the newest listed `Current_<code>_*_00.grb2` -> crop
the HBM grid to exactly that window (no regridding; a grid that no longer
lines up refuses that region) -> write `<rid>_wl_native.grb2` through
waterlevel_writer (checks first, R3).

Exit codes, as the other generators: 0 all written, 2 some regions failed,
1 nothing written.

Usage:
    python generate_bsh_waterlevel.py [--output-dir DIR] [--regions r1,r2]
        [--forecast-hours N] [--work-dir DIR] [--retry-delay S]

Requires: numpy, netCDF4, eccodes.
"""

import argparse
import ftplib
import os
import re
import sys
import tempfile
import time
import traceback
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import numpy as np

from grib2_writer import retry
from waterlevel_writer import enough_wl_steps, try_write_waterlevel, wl_hour_usable

_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import bsh_currents  # noqa: E402

CHUNK_HOURS = 6
STEPS_PER_CHUNK = 24  # quarter-hourly
DEFAULT_FORECAST_HOURS = 72
# A currents grid point and its HBM cell may differ by this share of a cell.
# BSH writes the increments rounded to 1e-6 deg (0.008333 for 30"), so the
# declared positions drift from the HBM axis along a row: live up to 1.3e-4 deg
# (1.5% of a ku cell) for the larger fine grids, 2e-4 deg (0.4%) for `ba`. Cell
# k of the currents file is still HBM cell k; a one-cell shift is 100%.
GRID_TOL_CELLS = 0.05
# The folder holds only the latest run; an older one means BSH stopped
# updating it, and a stale forecast must not be shipped as the latest.
MAX_RUN_AGE_H = 30
DEFAULT_RETRY_DELAY_S = 900

CHUNK_RE = re.compile(r"^BSHHBMNOKU_WATERLEVEL_(?P<grid>[a-z]+)_(?P<stamp>\d{10})"
                      r"-(?P<h0>\d{3})-(?P<h1>\d{3})\.nc$")
CURRENT_RE = re.compile(r"^Current_(?P<code>[A-Za-z0-9]+)_(?P<stamp>\d{10})_00\.grb2$")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RunNotReady(Exception):
    """The HBM run on the server is incomplete or was rewritten while read."""


class GridMismatch(Exception):
    """A currents grid is not a window of the HBM grid (any more)."""


def chunk_name(grid: str, stamp: str, h0: int) -> str:
    return f"BSHHBMNOKU_WATERLEVEL_{grid}_{stamp}-{h0:03d}-{h0 + CHUNK_HOURS:03d}.nc"


def hbm_dir(grid: str) -> str:
    return f"{bsh_currents.HBM_BASE}/elev_{grid}"


def basin_dir(basin: str) -> str:
    return f"{bsh_currents.BSH_BASE}/{basin}"


# --- FTP -----------------------------------------------------------------------

class FtpClient:
    """Anonymous FTP: list a directory (name -> size) and fetch a file.
    One connection per call, each retried; tests replace this class."""

    def __init__(self, timeout: int = 60):
        self.timeout = timeout

    def _connect(self, url):
        u = urlparse(url)
        ftp = ftplib.FTP(u.hostname, timeout=self.timeout)
        ftp.login()
        return ftp, u.path

    def _list(self, url):
        ftp, path = self._connect(url)
        lines = []
        try:
            ftp.retrlines(f"LIST {path}", lines.append)
        finally:
            ftp.close()
        return parse_list(lines)

    def _fetch(self, url, dest):
        ftp, path = self._connect(url)
        tmp = dest + ".part"
        try:
            with open(tmp, "wb") as f:
                ftp.retrbinary(f"RETR {path}", f.write)
            os.replace(tmp, dest)
        finally:
            ftp.close()
            if os.path.exists(tmp):
                os.remove(tmp)

    def list(self, url) -> dict:
        return retry(self._list, label=f"list {url}", url=url)

    def fetch(self, url, dest) -> None:
        retry(self._fetch, label=f"fetch {url}", url=url, dest=dest)


def parse_list(lines) -> dict:
    """Unix `ls -l` lines of an FTP LIST -> {file name: size}. Directories,
    links and lines that do not parse are skipped."""
    out = {}
    for line in lines:
        parts = line.split(None, 8)
        if len(parts) != 9 or not parts[0].startswith("-"):
            continue
        try:
            out[parts[8]] = int(parts[4])
        except ValueError:
            continue
    return out


# --- run selection ---------------------------------------------------------------

def select_run(listings: dict, grids, forecast_hours: int):
    """Newest run stamp listed in any of `grids`, and its chunk names per grid.
    Raises RunNotReady unless every chunk up to forecast_hours is listed with a
    size > 0 in every grid. Chunks of an older run left in the folder are
    ignored, never mixed in."""
    stamps = set()
    for g in grids:
        for name in listings[g]:
            m = CHUNK_RE.match(name)
            if m and m["grid"] == g:
                stamps.add(m["stamp"])
    if not stamps:
        raise RunNotReady("no water-level chunks listed")
    stamp = max(stamps)
    names, problems = {}, []
    for g in grids:
        names[g] = []
        for h0 in range(0, forecast_hours, CHUNK_HOURS):
            n = chunk_name(g, stamp, h0)
            size = listings[g].get(n)
            if size is None:
                problems.append(f"{n} missing")
            elif size <= 0:
                problems.append(f"{n} is empty (being written)")
            names[g].append(n)
    if problems:
        shown = "; ".join(problems[:4]) + (f"; +{len(problems) - 4} more" if len(problems) > 4 else "")
        raise RunNotReady(f"run {stamp} incomplete: {shown}")
    return stamp, names


def run_time(stamp: str) -> datetime:
    return datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=timezone.utc)


def fetch_run(ftp, grids, forecast_hours, work_dir):
    """Download one complete run. Returns (stamp, {grid: [local paths]}).
    Raises RunNotReady when the run is incomplete, too old, or its listing
    changed while it was downloaded."""
    listings = {g: ftp.list(hbm_dir(g)) for g in grids}
    stamp, names = select_run(listings, grids, forecast_hours)
    age_h = (_utcnow() - run_time(stamp)).total_seconds() / 3600
    if age_h > MAX_RUN_AGE_H:
        raise RunNotReady(f"newest run {stamp} is {age_h:.0f} h old (more than {MAX_RUN_AGE_H} h)")
    paths = {}
    for g in grids:
        os.makedirs(os.path.join(work_dir, g), exist_ok=True)
        paths[g] = []
        for n in names[g]:
            dest = os.path.join(work_dir, g, n)
            ftp.fetch(f"{hbm_dir(g)}/{n}", dest)
            if os.path.getsize(dest) != listings[g][n]:
                raise RunNotReady(f"{n}: got {os.path.getsize(dest)} bytes, listed "
                                  f"{listings[g][n]} (being rewritten)")
            paths[g].append(dest)
    for g in grids:
        again = ftp.list(hbm_dir(g))
        changed = [n for n in names[g] if again.get(n) != listings[g][n]]
        if changed:
            raise RunNotReady(f"run {stamp} changed while downloading ({len(changed)} chunk(s) "
                              f"in elev_{g}, e.g. {changed[0]})")
    return stamp, paths


def fetch_run_with_retry(ftp, grids, forecast_hours, work_dir, retry_delay_s, *, sleep=time.sleep):
    try:
        return fetch_run(ftp, grids, forecast_hours, work_dir)
    except RunNotReady as e:
        print(f"HBM run not usable yet: {e}; trying again in {retry_delay_s} s", file=sys.stderr)
        sleep(retry_delay_s)
        return fetch_run(ftp, grids, forecast_hours, work_dir)


# --- HBM NetCDF ---------------------------------------------------------------------

def read_hourly(paths, run: datetime):
    """Read the full-hour steps of one grid's chunks (in lead order). Returns
    (lat ascending, lon, lead hours, stack (n_hours, n_lat, n_lon) float32 with
    NaN where the model has no water level). Each chunk must have 24
    quarter-hour steps continuing the previous one, on the same axes."""
    import netCDF4

    lat = lon = None
    hours, fields = [], []
    for k, path in enumerate(paths):
        h0 = k * CHUNK_HOURS
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_maskandscale(True)
            elev = ds["elev"]
            units = getattr(elev, "units", None)
            if units != "m":
                raise ValueError(f"{os.path.basename(path)}: elev units {units!r}, expected 'm'")
            if elev.dimensions != ("time", "lat", "lon"):
                raise ValueError(f"{os.path.basename(path)}: elev dimensions {elev.dimensions}")
            t = ds["time"]
            times = netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False,
                                     only_use_python_datetimes=True)
            expect = [run.replace(tzinfo=None) + timedelta(minutes=60 * h0 + 15 * (i + 1))
                      for i in range(STEPS_PER_CHUNK)]
            if len(times) != STEPS_PER_CHUNK or any(
                    abs((a - b).total_seconds()) > 1 for a, b in zip(times, expect)):
                raise ValueError(f"{os.path.basename(path)}: time axis is not "
                                 f"+{h0}:15 .. +{h0 + CHUNK_HOURS}:00 in 15-min steps")
            la, lo = np.asarray(ds["lat"][:], dtype=float), np.asarray(ds["lon"][:], dtype=float)
            if lat is None:
                lat, lon = la, lo
            elif not (np.array_equal(la, lat) and np.array_equal(lo, lon)):
                raise ValueError(f"{os.path.basename(path)}: lat/lon differ from the first chunk")
            for i in range(3, STEPS_PER_CHUNK, 4):  # hh:00
                a = np.ma.filled(np.ma.asarray(elev[i]).astype(np.float32), np.nan)
                fields.append(a)
                hours.append(h0 + (i + 1) // 4)
    flip = lat[0] > lat[-1]
    if flip:
        lat = lat[::-1]
        fields = [f[::-1] for f in fields]
    if np.any(np.diff(lat) <= 0) or np.any(np.diff(lon) <= 0):
        raise ValueError("HBM lat/lon axes are not monotonic")
    return lat, lon, hours, np.stack(fields)


# --- currents grid ---------------------------------------------------------------------

def newest_currents_file(listing: dict, code: str):
    """Name of the newest listed nowcast file `Current_<code>_<stamp>_00.grb2`
    (BSH keeps only the latest cycle, so the date is not built, it is listed),
    or None."""
    best = None
    for name, size in listing.items():
        m = CURRENT_RE.match(name)
        if m and m["code"] == code and size > 0 and (best is None or m["stamp"] > best[0]):
            best = (m["stamp"], name)
    return best[1] if best else None


GRID_KEYS = ("gridType", "Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
             "longitudeOfFirstGridPointInDegrees", "iDirectionIncrementInDegrees",
             "jDirectionIncrementInDegrees", "iScansNegatively", "jScansPositively")


def read_currents_grid(path):
    """Grid and land mask of a BSH currents file. Every message must share the
    grid and the mask (it is static: live, all 192 messages); the mask is
    returned (nj, ni), south->north."""
    import eccodes as ec

    grid, mask, n = None, None, 0
    with open(path, "rb") as f:
        while (h := ec.codes_grib_new_from_file(f)) is not None:
            try:
                g = tuple(ec.codes_get(h, k) for k in GRID_KEYS)
                ni, nj = g[1], g[2]
                bm = ec.codes_get(h, "bitmapPresent")
                m = (np.asarray(ec.codes_get_array(h, "bitmap"), dtype=bool) if bm
                     else np.ones(ni * nj, dtype=bool)).reshape(nj, ni)
            finally:
                ec.codes_release(h)
            n += 1
            if grid is None:
                grid, mask = g, m
            elif g != grid:
                raise GridMismatch(f"{os.path.basename(path)}: grid differs between messages")
            elif not np.array_equal(m, mask):
                raise GridMismatch(f"{os.path.basename(path)}: land mask differs between messages")
    if grid is None:
        raise GridMismatch(f"{os.path.basename(path)}: no GRIB messages")
    d = dict(zip(GRID_KEYS, grid))
    if d["gridType"] != "regular_ll" or d["iScansNegatively"] != 0 or d["jScansPositively"] != 1:
        raise GridMismatch(f"{os.path.basename(path)}: unexpected grid {d}")
    return {
        "lat0": d["latitudeOfFirstGridPointInDegrees"],
        "lon0": d["longitudeOfFirstGridPointInDegrees"],
        "inc_lat": d["jDirectionIncrementInDegrees"],
        "inc_lon": d["iDirectionIncrementInDegrees"],
        "ni": d["Ni"], "nj": d["Nj"], "mask": mask, "messages": n,
    }


def crop_window(lat, lon, cg):
    """(j0, i0, offset) of the currents grid `cg` inside the ascending HBM axes, or
    GridMismatch if any of its points is more than GRID_TOL_CELLS of a cell
    off or the window does not fit."""
    lon0 = (cg["lon0"] + 180.0) % 360.0 - 180.0
    want_lat = cg["lat0"] + cg["inc_lat"] * np.arange(cg["nj"])
    want_lon = lon0 + cg["inc_lon"] * np.arange(cg["ni"])
    j0 = int(np.abs(lat - want_lat[0]).argmin())
    i0 = int(np.abs(lon - want_lon[0]).argmin())
    if j0 + cg["nj"] > lat.size or i0 + cg["ni"] > lon.size:
        raise GridMismatch(f"currents window {cg['nj']}x{cg['ni']} at ({j0}, {i0}) does not fit "
                           f"the HBM grid {lat.size}x{lon.size}")
    off = max(np.abs(lat[j0:j0 + cg["nj"]] - want_lat).max() / cg["inc_lat"],
              np.abs(lon[i0:i0 + cg["ni"]] - want_lon).max() / cg["inc_lon"])
    if off > GRID_TOL_CELLS:
        raise GridMismatch(f"currents grid is {100 * off:.1f}% of a cell off the HBM grid "
                           f"(tolerance {100 * GRID_TOL_CELLS:.0f}%)")
    return j0, i0, off


# --- per region ---------------------------------------------------------------------------

def region_waterlevel(rid, cfg, cg, hbm, run, out_dir):
    """Crop, check and write one region. True when the file was written."""
    lat, lon, hours, stack = hbm
    j0, i0, off = crop_window(lat, lon, cg)
    print(f"  {rid}: window ({j0}, {i0}) {cg['nj']}x{cg['ni']} of the "
          f"{cfg['hbm_grid']} grid, at most {100 * off:.1f}% of a cell off", file=sys.stderr)
    sub = stack[:, j0:j0 + cg["nj"], i0:i0 + cg["ni"]]
    cur = cg["mask"]
    wl, wl_valid, wl_hours = [], [], []
    for h, f in zip(hours, sub):
        v = np.isfinite(f)
        if not wl_hour_usable(cfg, v & cur, cur):
            print(f"  {rid}: +{h} h dropped: water level on {int((v & cur).sum())} of "
                  f"{int(cur.sum())} currents cells", file=sys.stderr)
            continue
        wl.append(np.where(v, f, 0.0).astype(float))
        wl_valid.append(v)
        wl_hours.append(h)
    if not enough_wl_steps(rid, cfg, len(wl_hours), len(hours)):
        return False
    if wl_valid:
        frac = min(int((v & cur).sum()) / int(cur.sum()) for v in wl_valid)
        print(f"  {rid}: lowest share of currents cells with water level {frac:.3f}",
              file=sys.stderr)
    arr = {
        "lat0": cg["lat0"], "lon0": cg["lon0"], "inc_lat": cg["inc_lat"], "inc_lon": cg["inc_lon"],
        "ni": cg["ni"], "nj": cg["nj"],
        "bd": int(run.strftime("%Y%m%d")), "bt": run.hour * 100,
        "hours": list(hours), "valid": [cur] * len(hours),
        "wl": wl, "wl_valid": wl_valid, "wl_hours": wl_hours,
    }
    return try_write_waterlevel(rid, cfg, arr, out_dir)


def waterlevel_regions(selected=None):
    """[(rid, region, wl config)] of the regions with water level, in REGIONS order."""
    out = []
    for r in bsh_currents.REGIONS:
        rid = r["region_id"]
        cfg = bsh_currents.WATERLEVEL_REGIONS.get(rid)
        if cfg is None or cfg.get("waterlevel", True) is False:
            continue
        if selected and rid not in selected:
            continue
        out.append((rid, r, cfg))
    return out


def main(argv=None, *, ftp=None, sleep=time.sleep):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", default="./bsh-wl")
    parser.add_argument("--regions", help="comma-separated region ids (default: all with water level)")
    parser.add_argument("--forecast-hours", type=int, default=DEFAULT_FORECAST_HOURS,
                        help=f"lead hours to write, a multiple of {CHUNK_HOURS} "
                             f"(default {DEFAULT_FORECAST_HOURS})")
    parser.add_argument("--work-dir", help="where the downloads go (default: a temp dir)")
    parser.add_argument("--retry-delay", type=int, default=DEFAULT_RETRY_DELAY_S,
                        help="seconds to wait before the one retry of an incomplete run")
    args = parser.parse_args(argv)

    if args.forecast_hours <= 0 or args.forecast_hours % CHUNK_HOURS:
        sys.exit(f"--forecast-hours must be a positive multiple of {CHUNK_HOURS}")
    known = {r["region_id"] for r in bsh_currents.REGIONS}
    selected = set(args.regions.split(",")) if args.regions else None
    if selected and selected - known:
        sys.exit(f"Unknown region id(s): {', '.join(sorted(selected - known))}")
    regions = waterlevel_regions(selected)
    if not regions:
        sys.exit("No selected region has water level")
    os.makedirs(args.output_dir, exist_ok=True)
    ftp = ftp or FtpClient()
    if args.work_dir:  # kept: the caller chose it
        os.makedirs(args.work_dir, exist_ok=True)
        _run(args, regions, ftp, sleep, args.work_dir)
    else:  # removed on every exit path, sys.exit included
        with tempfile.TemporaryDirectory(prefix="bsh-wl-") as work:
            _run(args, regions, ftp, sleep, work)


def _run(args, regions, ftp, sleep, work):
    """Download, crop and write; exits 1 or 2 as described in main's module doc."""
    grids = sorted({cfg["hbm_grid"] for _, _, cfg in regions})
    try:
        stamp, paths = fetch_run_with_retry(ftp, grids, args.forecast_hours, work,
                                            args.retry_delay, sleep=sleep)
        run = run_time(stamp)
        print(f"HBM run {stamp}, grids {', '.join(grids)}, +1..+{args.forecast_hours} h",
              file=sys.stderr)
        hbm = {g: read_hourly(paths[g], run) for g in grids}
    except Exception as e:
        print(f"ERROR: no usable HBM water-level run: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)

    written, failed = [], []
    listings = {}
    for rid, r, cfg in regions:
        print(f"{rid}:", file=sys.stderr)
        try:
            basin = r["basin"]
            if basin not in listings:
                listings[basin] = ftp.list(basin_dir(basin))
            name = newest_currents_file(listings[basin], r["bsh_code"])
            if name is None:
                raise GridMismatch(f"no Current_{r['bsh_code']}_*_00.grb2 listed in {basin}")
            dest = os.path.join(work, name)
            if not os.path.exists(dest):
                ftp.fetch(f"{basin_dir(basin)}/{name}", dest)
            cg = read_currents_grid(dest)
            ok = region_waterlevel(rid, cfg, cg, hbm[cfg["hbm_grid"]], run, args.output_dir)
        except Exception as e:
            print(f"  {rid}: water level ERROR — {type(e).__name__}: {e}", file=sys.stderr)
            ok = False
        (written if ok else failed).append(rid)

    print(f"\nWater level written for {len(written)} of {len(regions)} region(s).", file=sys.stderr)
    if not written:
        sys.exit(1)
    if failed:
        print(f"Water level failed for: {', '.join(failed)} — failing.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
