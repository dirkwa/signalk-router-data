#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
GRIB2 generator for Rijkswaterstaat DCSM-FM 100 m forecast currents and
water level (Dutch Wadden Sea + Delta), from the open NOOS Matroos server.

Pipeline: pick a run -> fetch each region's block of the native model grid
with get_matroos (server-side crop) -> regrid the curvilinear source onto a
regular lat/lon grid -> write one multi-message GRIB2 per region with the
shared grib2_writer tail (same wire format as the CMEMS/CIOPS/OFS files).
The water level (`sep`) is written as a second file per region,
`<rid>_wl_native.grb2`, after the currents; see "Water level" below.

Source quirks (checked on real runs, Nov-Dec 2026):
  - get_netcdf.php only serves a whole run: one ~4.5 GB NetCDF for the NW
    European shelf (~95 min on a GitHub runner). get_matroos.php crops on
    the server instead: with xmin/xmax/ymin/ymax (WGS84) and no xn/yn it
    returns the model's own ZUNO v4 curvilinear cells covering the box,
    values identical to the full file. A region is ~25 MB per 24 hourly
    steps (~20 s); one request is capped somewhere around 75-100 MB, so the
    forecast is fetched in CHUNK_HOURS pieces.
  - get_matroos answers any analysis time, also one that does not exist,
    and labels the data with the requested time; so only runs listed by
    get_anal_times are requested. Asking past the end of a run returns a
    plain-text "geen data beschikbaar" message, which ends the forecast.
    The atime variable echoes the requested time, but the global
    analysis_time attribute names the run actually served; it is checked
    against the requested run.
  - Runs start every 3 h. Every run seen in Dec 2026 reached +48 h (some
    in Nov stopped at +25 h): every full hour up to max_forecast_hours is
    kept as long as the hours are contiguous, and a run that does not reach
    forecast_hours (the guaranteed minimum) is rejected.
  - lat/lon (variables y/x) hold fill values outside the model domain.
  - velu/velv are depth-averaged east/north components in m/s. Their land
    mask does not change in time. Dry cells are NOT masked there: velocity
    is exactly 0, and stays 0 in the currents file (a dry flat has no
    current; it is not missing data). Zero velocity is no dry signal (12-41
    cells per hour have u=v=0 and a valid sep).
  - sep (sea_surface_height_above_sea_level, m, fill value -9999) is the
    water level. Its mask changes every hour and the velu mask is always a
    subset of it, but it does NOT mark dry cells: a dry flat keeps a
    stagnant "pond" level above the real water (live check: 203 cells flat
    at ~1.29 m for 13 h while the regional median ran -0.62..+0.93 m) and is
    masked only once it is 1-2 m above the tide. Zero velocity is no dry
    signal either (12-41 cells per hour have u=v=0 and a valid sep), and no
    depth field is served. So the sep mask is necessary, not sufficient:
    ponds are removed on the source grid by waterlevel.mask_ponded.

Regridding: Delaunay triangulation of the wet source cells, keeping only
triangles whose three corners are neighbours in the source grid's own
(row, col) indexing. A triangle that spans a masked (land) cell, a dam or
an island therefore never exists, so linear interpolation cannot smear
water across land. Target points not inside any kept triangle (the outer
half-cell along coasts, channels one cell wide) take the nearest wet
source cell if it is within half a target-cell diagonal; everything else
is missing (GRIB2 bitmap). The interpolation weights depend only on the
geometry, so they are built once per region as a sparse matrix and applied
to every hour.

Water level: sep is regridded with regrid_wet (waterlevel.py) using the same
sparse matrix as the currents, but only the source cells that pass the sep
mask and mask_ponded at that hour contribute (weighted mean), and a target
with too little weight is missing. So a dry flat is normally missing in the
file, not a stagnant level bleeding into the neighbouring water. The filter
is a bound, not a proof: a surviving value is at most max_above_m above the
tile's 20th-percentile level of the cells that tide over the run. It needs
at least one full tide of hourly steps (min_wl_steps, 13); with fewer, water
level is skipped (exit 2). The result must pass check_waterlevel first;
otherwise only that file is dropped and the run exits 2 after the currents
are written. The values are in the model's own reference level, hence the
`native` datum tag. The currents path does not depend on sep at all.

Usage:
    python generate_dcsm_gribs.py [--output-dir DIR] [--regions r1,r2]
        [--cycles 00,03,...] [--analysis YYYYMMDDHHMM] [--keep-raw]
        [--forecast-hours N] [--no-waterlevel]

Requires: numpy, scipy, netCDF4, eccodes, curl.
"""

import argparse
import os
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timedelta, timezone

import netCDF4
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import Delaunay, cKDTree

from grib2_writer import (
    CATEGORY_SURFACE_PROPERTIES, PARAM_SEA_LEVEL_DEVIATION,
    encode_grib2, encode_scalar_grib2, retry,
)
from waterlevel import WL_BITS_PER_VALUE, check_waterlevel, mask_above_local, mask_ponded, regrid_wet, wl_filename

_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import rws_dcsm  # noqa: E402

REGIONS = rws_dcsm.REGIONS

# Source cells this far outside a region box are still requested and read,
# so the triangulation reaches the box edges.
CROP_MARGIN_DEG = 0.03
# Lead hours per get_matroos request. One request seems capped somewhere
# between ~75 and ~100 MB (a 48 h Wadden request at 30-min steps got a 503);
# 25 hourly steps of the larger region are ~29 MB (two requests for +48 h).
CHUNK_HOURS = 25
# stridetime=12 gives hourly steps from the 10-min source (checked Dec 2026:
# the stride unit is 5 min, not one source step).
STRIDE_HOURLY = 12
# A chunk normally takes ~20 s. Each attempt may use REQUEST_TIMEOUT_S, and
# all downloads of one job together get DOWNLOAD_BUDGET_S: the workflow's job
# timeout (40 min) must leave room after it for processing and the release
# upload, or a slow server would get the whole job killed and even a finished
# region would not be published.
REQUEST_TIMEOUT_S = 180
REQUEST_ATTEMPTS = 3
RETRY_WAIT_S = 30
DOWNLOAD_BUDGET_S = 20 * 60
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
KM_PER_DEG_LAT = 110.57


class NoData(Exception):
    """Matroos has no data for the requested period (past the end of the run)."""


class NotNetCDF(RuntimeError):
    """Matroos answered with something that is not a NetCDF file (and not the
    "no data" message), e.g. an error page for a field it does not serve."""


class OutOfTime(Exception):
    """The download budget (DOWNLOAD_BUDGET_S) is used up."""


# ---------------------------------------------------------------------------
# Run selection and download
# ---------------------------------------------------------------------------

def list_runs(days_back: int = 3) -> list:
    now = datetime.now(timezone.utc)
    url = (f"{rws_dcsm.MATROOS_BASE}/get_anal_times.php?database={rws_dcsm.MATROOS_DATABASE}"
           f"&source={rws_dcsm.MATROOS_SOURCE}"
           f"&tstart={(now - timedelta(days=days_back)):%Y%m%d%H%M}&tstop={now:%Y%m%d%H%M}")
    with urllib.request.urlopen(url, timeout=120) as r:
        tokens = r.read().decode().split()
    return sorted(datetime.strptime(s, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
                  for s in tokens if s.isdigit() and len(s) == 12)


def pick_run(cycles: list, wanted: datetime = None) -> datetime:
    """The latest listed run whose hour is in cycles, or `wanted` if it is
    listed. get_matroos answers any analysis time, even one that does not
    exist (it then labels data from another run with the requested time), so
    only listed runs may be requested."""
    runs = retry(list_runs, label="list runs")
    if wanted is not None:
        if wanted not in runs:
            raise RuntimeError(f"run {wanted:%Y%m%d%H%M} is not listed on Matroos (last 3 days)")
        return wanted
    runs = [t for t in runs if f"{t:%H}" in cycles and t.minute == 0]
    if not runs:
        raise RuntimeError(f"no {'/'.join(cycles)}Z run listed on Matroos in the last 3 days")
    return runs[-1]


def _fetch_chunk(analysis: datetime, bounds: dict, t0: datetime, t1: datetime, dest: str,
                 timeout_s: int, fields: str = "velu,velv,sep") -> None:
    """One get_matroos request: the given fields (velu/velv, plus sep for
    water level) on the native curvilinear cells covering bounds (+ margin),
    hourly from t0 to t1, as NetCDF."""
    m = CROP_MARGIN_DEG
    url = (f"{rws_dcsm.MATROOS_BASE}/get_matroos.php?source={rws_dcsm.MATROOS_SOURCE}"
           f"&anal={analysis:%Y%m%d%H%M}&from={t0:%Y%m%d%H%M}&to={t1:%Y%m%d%H%M}"
           f"&stridetime={STRIDE_HOURLY}&field={fields}&format=nc&coords=WGS84"
           f"&xmin={bounds['min_lon'] - m:.4f}&xmax={bounds['max_lon'] + m:.4f}"
           f"&ymin={bounds['min_lat'] - m:.4f}&ymax={bounds['max_lat'] + m:.4f}")
    tmp = dest + ".part"
    try:
        subprocess.run(["curl", "-fsS", "-m", str(timeout_s), "-o", tmp, url], check=True)
        with open(tmp, "rb") as f:
            head = f.read(400)
        if not head.startswith((b"CDF", b"\x89HDF")):
            text = head.decode("utf-8", "replace").strip()
            # "er is geen data beschikbaar ... in de gevraagde periode"
            if "geen data" in text:
                raise NoData(text)
            raise NotNetCDF(f"not a NetCDF file: {text[:200]!r}")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _fetch_chunk_retrying(label: str, deadline: float, **kwargs) -> None:
    """_fetch_chunk with retries for transient failures, within the overall
    download deadline (time.monotonic()). NoData is an answer, not a
    failure, so it is passed on at once."""
    for attempt in range(1, REQUEST_ATTEMPTS + 1):
        left = int(deadline - time.monotonic())
        if left < 30:
            raise OutOfTime(f"{label}: download budget of {DOWNLOAD_BUDGET_S // 60} min used up")
        try:
            return _fetch_chunk(timeout_s=min(REQUEST_TIMEOUT_S, left), **kwargs)
        except NoData:
            raise
        except Exception as e:
            # With sep requested a non-NetCDF answer most likely means a
            # refused field: let the caller fall back at once instead of
            # spending the retry budget on the same request.
            if isinstance(e, NotNetCDF) and "sep" in kwargs.get("fields", ""):
                raise
            wait = RETRY_WAIT_S * attempt
            if attempt == REQUEST_ATTEMPTS or deadline - time.monotonic() - wait < 30:
                raise
            print(f"  {label}: attempt {attempt}/{REQUEST_ATTEMPTS} failed "
                  f"({type(e).__name__}: {e}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)


def _parse_analysis_attr(ds) -> datetime:
    """The run the server actually used, from the global analysis_time
    attribute ("2026-12-05 12:00:00 GMT"). Unlike the atime variable, which
    echoes the requested time, it names the run the data came from (checked
    Dec 2026: anal=...1800 before that run existed came back as 15:00)."""
    raw = getattr(ds, "analysis_time", None)
    if raw is None:
        raise RuntimeError("get_matroos NetCDF has no analysis_time attribute; cannot verify the run")
    try:
        return datetime.strptime(raw.strip(), "%Y-%m-%d %H:%M:%S GMT").replace(tzinfo=timezone.utc)
    except ValueError:
        raise RuntimeError(f"unexpected analysis_time attribute {raw!r}") from None


def download_region(rid: str, analysis: datetime, bounds: dict, max_hours: int, work_dir: str,
                    deadline: float, keep: bool = False, waterlevel: bool = True) -> dict:
    """Hourly velu/velv (and sep for water level) for one region from +0 h to
    +max_hours (or the end of the run, whichever comes first), fetched in
    CHUNK_HOURS pieces and joined. Returns lat/lon (2-D), analysis/time
    (minutes since epoch) and the masked u/v stacks (time, row, col), plus
    `sep` (None when it was not requested or a chunk lacks the variable: that
    only fails water level, never the currents)."""
    fields = "velu,velv,sep" if waterlevel else "velu,velv"
    sep_ok = waterlevel
    parts, start = [], 0
    try:
        while start <= max_hours:
            stop = min(start + CHUNK_HOURS - 1, max_hours)
            dest = os.path.join(work_dir, f"_dcsm_{analysis:%Y%m%d%H%M}_{rid}_{start:02d}.nc")
            t0 = time.monotonic()
            try:
                try:
                    _fetch_chunk_retrying(f"get_matroos +{start}..+{stop} h", deadline,
                                          analysis=analysis, bounds=bounds,
                                          t0=analysis + timedelta(hours=start),
                                          t1=analysis + timedelta(hours=stop), dest=dest,
                                          fields=fields)
                except NotNetCDF as e:
                    if "sep" not in fields:
                        raise
                    # Matroos may reject the sep field; the currents must not
                    # depend on it. Retry this chunk once without sep and give
                    # up water level for the region (it then fails -> exit 2).
                    print(f"  {rid}: get_matroos refused {fields} ({type(e).__name__}: {e}); "
                          f"this may be transient rather than a refused field; "
                          f"retrying without sep, no water level for this region", file=sys.stderr)
                    fields, sep_ok = "velu,velv", False
                    _fetch_chunk_retrying(f"get_matroos +{start}..+{stop} h", deadline,
                                          analysis=analysis, bounds=bounds,
                                          t0=analysis + timedelta(hours=start),
                                          t1=analysis + timedelta(hours=stop), dest=dest,
                                          fields=fields)
            except NoData:
                if not parts:
                    raise RuntimeError(f"Matroos has no data for run {analysis:%Y%m%d%H%M}")
                break  # the run ends before this chunk
            parts.append(dest)
            print(f"  +{start}..+{stop} h: {os.path.getsize(dest) / 1e6:.1f} MB in "
                  f"{time.monotonic() - t0:.0f} s", file=sys.stderr)
            start = stop + 1

        lat = lon = None
        times, us, vs, seps = [], [], [], []
        for path in parts:
            with netCDF4.Dataset(path) as ds:
                ds.set_auto_mask(True)
                served = _parse_analysis_attr(ds)
                if served != analysis:
                    raise RuntimeError(f"Matroos served run {served:%Y%m%d%H%M} for requested run "
                                       f"{analysis:%Y%m%d%H%M} ({os.path.basename(path)})")
                la = np.ma.filled(ds["y"][:].astype(np.float64), np.nan)
                lo = np.ma.filled(ds["x"][:].astype(np.float64), np.nan)
                if lat is None:
                    lat, lon = la, lo
                elif not (np.array_equal(la, lat, equal_nan=True) and np.array_equal(lo, lon, equal_nan=True)):
                    raise RuntimeError("chunks of one run came back on different grids")
                times.append(_minutes_since_epoch(ds["time"]))
                us.append(ds["velu"][:])
                vs.append(ds["velv"][:])
                if sep_ok:
                    # sep is optional: an unreadable sep only drops water level
                    # for this region, never the currents read above.
                    try:
                        seps.append(ds["sep"][:] if "sep" in ds.variables else None)
                    except Exception as e:
                        print(f"  sep unreadable in {os.path.basename(path)} "
                              f"({type(e).__name__}: {e}); no water level for this region",
                              file=sys.stderr)
                        sep_ok = False
                        seps = []
    finally:
        if not keep:
            for path in parts:
                if os.path.exists(path):
                    os.remove(path)
    return {"lat": lat, "lon": lon,
            "analysis": (analysis - EPOCH).total_seconds() / 60.0,
            "time": np.concatenate(times),
            "velu": np.ma.concatenate(us), "velv": np.ma.concatenate(vs),
            "sep": (np.ma.concatenate(seps) if sep_ok and seps and all(x is not None for x in seps)
                    else None)}


# ---------------------------------------------------------------------------
# Source data checks
# ---------------------------------------------------------------------------

def _minutes_since_epoch(var) -> np.ndarray:
    """Matroos stores times as 'minutes since 1970-01-01 00:00:00'; read the
    units anyway so a change shows up as an error, not as shifted data."""
    units = getattr(var, "units", "")
    vals = np.ma.filled(var[:], 0).astype(np.float64)
    if units.startswith("minutes since 1970-01-01"):
        return vals
    if units.startswith("seconds since 1970-01-01"):
        return vals / 60.0
    if units.startswith("hours since 1970-01-01"):
        return vals * 60.0
    raise RuntimeError(f"unexpected time units {units!r}")


def select_hours(src: dict, min_hours: int, max_hours: int) -> list:
    """[(time index, lead hour), ...] for the contiguous full-hour steps from
    the analysis up to +max_hours. Fails if they do not reach +min_hours."""
    anal_min = src["analysis"]
    picked = {}
    for i, m in enumerate(src["time"]):
        lead = (m - anal_min) / 60.0
        if 0 <= lead <= max_hours + 1e-6 and abs(lead - round(lead)) < 1e-6:
            picked.setdefault(int(round(lead)), i)
    hours = sorted(picked)
    if not hours or hours[0] != 0:
        raise RuntimeError("no analysis-time step in the data")
    # Keep the contiguous hours from 0; the guaranteed minimum must be there,
    # or a truncated run would be published while the notes promise +min_hours.
    last = 0
    while last + 1 in picked:
        last += 1
    if last < min_hours:
        missing = sorted(set(range(min_hours + 1)) - set(hours))
        raise RuntimeError(f"missing lead hours {missing} (need at least 0..{min_hours})")
    return [(picked[h], h) for h in range(last + 1)]


def read_crop(src: dict, bounds: dict) -> tuple:
    """Row/col slices of the downloaded block covering bounds (+ margin), and
    the lat/lon there (NaN where the grid is filled)."""
    lat, lon = src["lat"], src["lon"]
    m = CROP_MARGIN_DEG
    inside = ((lon >= bounds["min_lon"] - m) & (lon <= bounds["max_lon"] + m)
              & (lat >= bounds["min_lat"] - m) & (lat <= bounds["max_lat"] + m))
    r, c = np.where(inside)
    if r.size == 0:
        raise RuntimeError("region lies outside the model grid")
    rs, cs = slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1)
    return rs, cs, lat[rs, cs], lon[rs, cs]


# ---------------------------------------------------------------------------
# Regridding
# ---------------------------------------------------------------------------

def _project(lon, lat, lat0):
    """Local equirectangular km, good enough over a ~1 deg region."""
    kx = KM_PER_DEG_LAT * np.cos(np.radians(lat0))
    return np.column_stack([np.asarray(lon) * kx, np.asarray(lat) * KM_PER_DEG_LAT])


def build_regridder(lat2d, lon2d, wet, lats, lons):
    """Sparse (n_target x n_wet) interpolation matrix and the target-valid
    mask. See the module docstring for the method."""
    rows, cols = np.nonzero(wet)
    lat0 = float(np.mean(lats))
    src = _project(lon2d[wet], lat2d[wet], lat0)
    lon_g, lat_g = np.meshgrid(lons, lats)
    tgt = _project(lon_g.ravel(), lat_g.ravel(), lat0)
    n_t, n_s = tgt.shape[0], src.shape[0]

    tri = Delaunay(src)
    simp = tri.simplices
    r, c = rows[simp], cols[simp]
    # Keep a triangle only if its corners are grid neighbours: every pair
    # differs by at most one row and one column.
    ok = ((np.abs(r[:, [0, 0, 1]] - r[:, [1, 2, 2]]) <= 1).all(axis=1)
          & (np.abs(c[:, [0, 0, 1]] - c[:, [1, 2, 2]]) <= 1).all(axis=1))

    s = tri.find_simplex(tgt)
    in_tri = s >= 0
    in_tri[in_tri] = ok[s[in_tri]]
    idx_t = np.nonzero(in_tri)[0]
    st = s[idx_t]
    # Barycentric weights from scipy's stored affine transform.
    T = tri.transform[st]
    b = np.einsum("nij,nj->ni", T[:, :2, :], tgt[idx_t] - T[:, 2, :])
    w = np.column_stack([b, 1.0 - b.sum(axis=1)])
    w = np.clip(w, 0.0, 1.0)
    w /= w.sum(axis=1, keepdims=True)

    # Fallback: nearest wet cell within half a target-cell diagonal.
    dx = abs(lons[1] - lons[0]) * KM_PER_DEG_LAT * np.cos(np.radians(lat0))
    dy = abs(lats[1] - lats[0]) * KM_PER_DEG_LAT
    radius = 0.5 * float(np.hypot(dx, dy))
    rest = np.nonzero(~in_tri)[0]
    d, nn = cKDTree(src).query(tgt[rest], distance_upper_bound=radius)
    near = np.isfinite(d)
    idx_n = rest[near]

    mat = csr_matrix(
        (np.concatenate([w.ravel(), np.ones(idx_n.size)]),
         (np.concatenate([np.repeat(idx_t, 3), idx_n]),
          np.concatenate([simp[st].ravel(), nn[near]]))),
        shape=(n_t, n_s))
    valid = np.zeros(n_t, dtype=bool)
    valid[idx_t] = True
    valid[idx_n] = True
    stats = {"triangles_kept": float(ok.mean()), "interp": idx_t.size,
             "nearest": idx_n.size, "valid": int(valid.sum()), "total": n_t}
    return mat, valid.reshape(lat_g.shape), stats


def target_axes(bounds: dict, res_lat: float, res_lon: float) -> tuple:
    ni = int(round((bounds["max_lon"] - bounds["min_lon"]) / res_lon)) + 1
    nj = int(round((bounds["max_lat"] - bounds["min_lat"]) / res_lat)) + 1
    lons = bounds["min_lon"] + res_lon * np.arange(ni)
    lats = bounds["min_lat"] + res_lat * np.arange(nj)
    return lats, lons


# ---------------------------------------------------------------------------
# Per region
# ---------------------------------------------------------------------------

def process_region(rid, r, src, analysis, slots, out_dir, waterlevel=True):
    """Write the currents file, then (if requested) the water-level file.
    Returns (currents path, water-level ok); water level is ok when not
    requested, and its failure never costs the currents file."""
    out = os.path.join(out_dir, f"{rid}_currents.grb2")
    rs, cs, lat2d, lon2d = read_crop(src, r["bounds"])
    lats, lons = target_axes(r["bounds"], r["target_res_lat_deg"], r["target_res_lon_deg"])
    nj, ni = len(lats), len(lons)

    # Land mask from the analysis-time slot; it is static, which is checked
    # below on every hour.
    u0 = src["velu"][slots[0][0], rs, cs]
    wet = ~np.ma.getmaskarray(u0) & np.isfinite(lat2d) & np.isfinite(lon2d)
    mat, valid, st = build_regridder(lat2d, lon2d, wet, lats, lons)
    print(f"  {rid}: source block {lat2d.shape[0]}x{lat2d.shape[1]}, {int(wet.sum())} wet cells; "
          f"target {ni}x{nj}, {st['valid']} valid ({100 * st['valid'] / st['total']:.0f}%: "
          f"{st['interp']} interpolated, {st['nearest']} nearest); "
          f"{100 * st['triangles_kept']:.1f}% of triangles kept", file=sys.stderr)

    au, av, avu, ah = [], [], [], []
    for ti, lead in slots:
        u = src["velu"][ti, rs, cs]
        v = src["velv"][ti, rs, cs]
        if np.ma.getmaskarray(u)[wet].any() or np.ma.getmaskarray(v)[wet].any():
            raise RuntimeError(f"{rid}: a wet cell is masked at +{lead} h (land mask not static?)")
        uw = np.ma.filled(u, np.nan)[wet].astype(np.float64)
        vw = np.ma.filled(v, np.nan)[wet].astype(np.float64)
        if not (np.isfinite(uw).all() and np.isfinite(vw).all()):
            raise RuntimeError(f"{rid}: non-finite velocity in a wet cell at +{lead} h")
        au.append((mat @ uw).reshape(nj, ni))
        av.append((mat @ vw).reshape(nj, ni))
        avu.append(valid)
        ah.append(lead)

    encode_grib2(
        float(lats[0]), float(lons[0]), float(r["target_res_lat_deg"]), float(r["target_res_lon_deg"]),
        ni, nj, au, av, avu, avu, ah,
        int(f"{analysis:%Y%m%d}"), analysis.hour * 100, out,
        bits_per_value=r.get("bits_per_value"),
    )
    if not waterlevel:
        return out, True
    try:
        wl_ok = write_waterlevel(rid, r, src, analysis, slots, out_dir, (rs, cs), wet, mat, valid,
                                 (lats, lons)) is not None
    except Exception as e:
        print(f"  {rid}: water level ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
        traceback.print_exc()
        wl_ok = False
    return out, wl_ok


def write_waterlevel(rid, r, src, analysis, slots, out_dir, crop, wet, mat, valid, axes):
    """Regrid sep per hour (only the cells wet at that hour contribute),
    check it and write `<rid>_wl_<datum>.grb2`. Returns the path, or None
    (nothing written) when sep is missing or a check fails. `crop`, `wet`,
    `mat`, `valid` and `axes` are the currents' crop, wet mask, regridding
    matrix, target-valid mask and (lats, lons), so both files share a grid."""
    if src.get("sep") is None:
        print(f"  {rid}: water level skipped: no sep in the data", file=sys.stderr)
        return None
    rs, cs = crop
    lats, lons = axes
    nj, ni = len(lats), len(lons)
    min_steps = r["min_wl_steps"]
    if len(slots) < min_steps:
        print(f"  {rid}: water level skipped: {len(slots)} steps, need at least {min_steps} "
              f"(one full tide) to tell tidal cells from stuck dry ones", file=sys.stderr)
        return None
    u_mask = np.ma.getmaskarray(src["velu"][slots[0][0], rs, cs])
    problems = []
    sv_all, wet_all = [], []
    for ti, lead in slots:
        s = src["sep"][ti, rs, cs]
        smask = np.ma.getmaskarray(s)
        sv = np.ma.filled(s, np.nan).astype(np.float64)
        # The static velu land mask must lie inside the hourly sep mask,
        # otherwise a land cell would carry a water level.
        if (u_mask & ~smask).any():
            problems.append(f"+{lead} h: velu land mask is not a subset of the sep mask")
        sv_all.append(sv)
        wet_all.append(wet & ~smask & np.isfinite(sv))
    # sep does not mask dry cells until they stand 1-2 m above the tide:
    # drop the stagnant ponds on the source grid, before regridding. Needs
    # the whole run, to find the cells that really tide.
    sv_all, wet_before = np.stack(sv_all), np.stack(wet_all)
    wet_all, tiles_dropped = mask_ponded(sv_all, wet_before, **r["ponded_filter"])
    removed = (wet_before.sum(axis=(1, 2)) - wet_all.sum(axis=(1, 2))).tolist()

    fields, valids, hours, fracs, spikes = [], [], [], [], []
    for (ti, lead), sv, wet_t in zip(slots, sv_all, wet_all):
        out_v, ok = regrid_wet(mat, valid, sv[wet], wet_t[wet])
        out_v = out_v.reshape(nj, ni)
        ok = ok.reshape(nj, ni)
        # Dry flats / marsh that stand far above the water around them
        # survive the pond filter: drop them on the output grid.
        ok, n_spike = mask_above_local(out_v, ok, **r["above_local_filter"])
        spikes.append(n_spike)
        fields.append(out_v)
        valids.append(ok)
        hours.append(lead)
        fracs.append(float(wet_t.sum()) / float(wet.sum()))

    problems += check_waterlevel(fields, valids, hours, currents_valid=[valid] * len(hours),
                                 currents_hours=hours, cfg=r)
    eta = np.concatenate([f[m] for f, m in zip(fields, valids)])
    eta_txt = f"{eta.min():.2f}..{eta.max():.2f} m" if eta.size else "no valid cells"
    print(f"  {rid}: water level: wet {100 * min(fracs):.1f}-{100 * max(fracs):.1f}% of source "
          f"cells; pond filter removed {min(removed)}-{max(removed)} cells per step "
          f"and dropped {tiles_dropped} tile(s) without enough tidal cells; above-local filter "
          f"removed {min(spikes)}/{int(np.median(spikes))}/{max(spikes)} output cells per step "
          f"(min/median/max); eta {eta_txt}", file=sys.stderr)
    if problems:
        print(f"  {rid}: water level failed checks, not written:", file=sys.stderr)
        for p in problems:
            print(f"    - {p}", file=sys.stderr)
        return None

    path = os.path.join(out_dir, wl_filename(rid, r["vertical_datum"]))
    encode_scalar_grib2(
        float(lats[0]), float(lons[0]), float(r["target_res_lat_deg"]), float(r["target_res_lon_deg"]),
        ni, nj, fields, valids, hours, int(f"{analysis:%Y%m%d}"), analysis.hour * 100, path,
        category=CATEGORY_SURFACE_PROPERTIES, parameter=PARAM_SEA_LEVEL_DEVIATION,
        bits_per_value=WL_BITS_PER_VALUE,
    )
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/dcsm_gribs")
    parser.add_argument("--regions", default=None,
                        help="Comma-separated region ids (default: all)")
    parser.add_argument("--cycles", default=",".join(rws_dcsm.CYCLES),
                        help="Analysis hours to choose from, latest wins (default: %(default)s)")
    parser.add_argument("--analysis", default=None,
                        help="Use this run (YYYYMMDDHHMM) instead of the latest; must be listed on Matroos")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Keep the downloaded NetCDF pieces")
    parser.add_argument("--forecast-hours", type=int, default=None,
                        help="Require and write exactly this horizon (testing only)")
    parser.add_argument("--no-waterlevel", action="store_true",
                        help="Skip the water-level (sep) file and do not request sep")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    selected = args.regions.split(",") if args.regions else list(REGIONS)
    unknown = [rid for rid in selected if rid not in REGIONS]
    if unknown:
        sys.exit(f"Unknown region id(s): {', '.join(unknown)}")

    wanted = None
    if args.analysis:
        try:
            wanted = datetime.strptime(args.analysis, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        except ValueError:
            sys.exit(f"--analysis must be YYYYMMDDHHMM, got {args.analysis!r}")
    try:
        analysis = pick_run([c.strip() for c in args.cycles.split(",")], wanted)
    except Exception as e:
        print(f"Run selection failed: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Run: {analysis:%Y-%m-%d %H:%MZ}", file=sys.stderr)

    fh = args.forecast_hours
    deadline = time.monotonic() + DOWNLOAD_BUDGET_S
    generated, failed, wl_failed = 0, [], []
    for rid in selected:
        r = REGIONS[rid]
        print(f"\n=== {rid} ({r['name']}) ===", file=sys.stderr)
        min_h = fh if fh is not None else r["forecast_hours"]
        max_h = fh if fh is not None else r.get("max_forecast_hours", r["forecast_hours"])
        try:
            src = download_region(rid, analysis, r["bounds"], max_h, args.output_dir,
                                  deadline, keep=args.keep_raw,
                                  waterlevel=not args.no_waterlevel)
            slots = select_hours(src, min_h, max_h)
            print(f"  lead hours {slots[0][1]}..{slots[-1][1]} ({len(slots)} steps)", file=sys.stderr)
            path, wl_ok = process_region(rid, r, src, analysis, slots, args.output_dir,
                                         waterlevel=not args.no_waterlevel)
        except Exception as e:
            print(f"  {rid}: ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
            traceback.print_exc()
            failed.append(rid)
            continue
        print(f"  {os.path.basename(path)}: {os.path.getsize(path)} bytes", file=sys.stderr)
        generated += 1
        if not wl_ok:
            wl_failed.append(rid)

    # Same exit codes as the other generators: 1 = nothing produced,
    # 2 = some regions failed (the workflow still uploads the others).
    if generated == 0:
        print("\nNo GRIB2 files generated — failing.", file=sys.stderr)
        sys.exit(1)
    if failed:
        print(f"\n{len(failed)} region(s) failed: {', '.join(failed)} — failing.", file=sys.stderr)
        sys.exit(2)
    # Currents were written for these regions (and uploaded by the workflow);
    # only their water-level file is missing. Same exit code.
    if wl_failed:
        print(f"\nWater level failed for {len(wl_failed)} region(s): "
              f"{', '.join(wl_failed)} — failing.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
