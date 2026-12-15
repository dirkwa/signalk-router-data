#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
GRIB2 generator for NOAA NOS OFS surface currents.

Fetches surface current data from the NOAA NOS THREDDS DAP server (falling
back to NOAA's noaa-nos-ofs-pds open-data S3 bucket, which mirrors the same
files, when THREDDS is down) and encodes it as a multi-message GRIB2 file per model (grid_simple packing,
discipline 10 "oceanographic" / category 1 "currents", params 2=u/3=v).
Two model shapes, two code paths, same GRIB2 writer at the tail:

  - process_model(): MODELS in sources/nos_ofs.py — models publishing
    NOAA's pre-regridded regulargrid netCDF product. Extracts surface u/v
    and wet-aware block-pools the already-regular native grid down to its
    own target_res_deg (fine inside estuaries/sounds, coarser offshore).
  - process_curvilinear_model(): CURVILINEAR_MODELS in sources/nos_ofs.py
    — NYOFS/SJROFS, which only publish a curvilinear (non-regular) native
    grid. Regrids surface u/v onto a regular lat/lon output grid via
    scipy.interpolate.griddata instead of block-pooling.

GRIB2 files go to --output-dir. This script only writes files — it does
NOT upload them or touch the catalog. Uploading to the rolling GitHub
Release and updating tide-current-index.json are handled elsewhere (see
.github/workflows/generate-ofs-gribs.yml and sources/nos_ofs.py, which
owns the static catalog entry and is run weekly by generate_index.py).

Usage:
    python generate_ofs_gribs.py [--output-dir DIR] [--models m1,m2] [--max-hour N]
                                 [--no-waterlevel]

Water level (zeta, the free surface) is written next to the currents as
<model>_wl_native.grb2 on the same grid (see waterlevel_writer.py). It is
optional: whatever goes wrong with it only drops that file, never the
currents, and the run then exits 2.

Requires: numpy, xarray, netCDF4, eccodes, scipy, fsspec, aiohttp, h5netcdf, h5py
(not installed by the weekly index generator — this script runs in a
dedicated daily workflow that supplies these deps.)
"""

import argparse
import io
import os
import sys
import traceback
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta

import fsspec
import numpy as np
import xarray as xr
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from grib2_writer import (
    UNIFORMITY_TOLERANCE_FRACTION, check_uniform, encode_grib2, pool_mean as _pool_mean,
    pool_weighted as _pool_weighted,
)
from waterlevel_writer import enough_wl_steps, try_write_waterlevel, wl_hour_usable

# sources/nos_ofs.py is the single source of truth for the NOS OFS model
# metadata (MODELS) and the shared polygon/bbox helpers — it is stdlib-only
# and lives in the sibling sources/ directory alongside the other weekly
# collectors, so it is reached via sys.path rather than a package import.
_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import nos_ofs  # noqa: E402

MODELS = nos_ofs.MODELS
# Curvilinear-grid models (NYOFS, SJROFS — issue #4 phase 2): fetched and
# regridded by process_curvilinear_model() below, not process_model() —
# see nos_ofs.py's module docstring for why these can't go through the
# regulargrid/block-pooling path the other MODELS entries use.
CURVILINEAR_MODELS = nos_ofs.CURVILINEAR_MODELS

THREDDS_BASE = "https://opendap.co-ops.nos.noaa.gov/thredds"
THREDDS_DODS = f"{THREDDS_BASE}/dodsC"
THREDDS_CAT = f"{THREDDS_BASE}/catalog"
# NOAA Open Data mirror of the same files ({model}/netcdf/YYYY/MM/DD/<file>).
# THREDDS has had multi-day 503 outages; S3 has no OPeNDAP endpoint, so files
# from it are read with HTTP range requests (fsspec + h5netcdf) — the files
# hold every depth level (up to 1.7 GB each), so downloading them whole would
# pull >200 GB per run, while only the surface u/v slice is needed.
S3_BLOCK_SIZE = 8 * 2**20
S3_BASE = "https://noaa-nos-ofs-pds.s3.amazonaws.com"
# Flipped off for the rest of the run once THREDDS proves unreachable, so a
# hard outage doesn't cost a 30 s timeout per model per day probed.
_thredds_ok = True
# Fallback target resolution used only if a model in MODELS is missing
# target_res_deg — every current model sets it explicitly (see nos_ofs.py).
DEFAULT_RES_DEG = 0.05
# Water level is only taken where the water is deeper than this (zeta + bathymetry,
# m). A dry ROMS cell keeps zeta at the bed level, and the regulargrid
# interpolation can still give it finite near-zero u/v, so "finite currents"
# does not mean wet (live CIOFS: ~1400 such native cells, some pooled blocks
# made only of them). The threshold is above ROMS' Dcrit (0.1 m) because the
# interpolation noise in zeta + h exceeds 0.1 m: live CIOFS f003 had a dry
# intertidal cell (h -2.95, zeta 3.10, zeta + h 0.16) pass at 0.1 m and give a
# single-cell block ~1.5 m above its neighbours; at 0.3 m that block goes and
# only 3 more of ~4554 blocks are lost. Less water is the safe direction.
WL_MIN_DEPTH_M = 0.3

# Curvilinear output times: a record within ON_HOUR_TOL_S of a whole hour is
# used for that hour as is (NYOFS: always, up to float jitter); other hours are
# interpolated between neighbours closer than MAX_INTERP_GAP_H. A forecast time
# within DUP_TIME_TOL_S of a nowcast time is the same time.
ON_HOUR_TOL_S = 60
MAX_INTERP_GAP_H = 1.5
# Linear interpolation in time smooths extremes by at most A*(w*dt)^2/8, about
# 3 % of the tidal amplitude for dt = 1 h and M2: near low water a little more
# water (~1 cm for SJROFS), well inside the WL_MIN_DEPTH_M margin and far better
# than labelling half-hour data with the nearest hour.
DUP_TIME_TOL_S = 60


def _regulargrid_name(model_id: str, cycle: str, d: date, hour: int) -> str:
    tag = f"f{hour:03d}" if hour >= 0 else f"n{abs(hour):03d}"
    return f"{model_id}.t{cycle}z.{d.strftime('%Y%m%d')}.regulargrid.{tag}.nc"


def _dods_url(model_id: str, upper: str, cycle: str, d: date, hour: int) -> str:
    ds = _regulargrid_name(model_id, cycle, d, hour)
    return f"{THREDDS_DODS}/NOAA/{upper}/MODELS/{d.strftime('%Y/%m/%d')}/{ds}"


def _s3_url(model_id: str, d: date, filename: str) -> str:
    return f"{S3_BASE}/{model_id}/netcdf/{d.strftime('%Y/%m/%d')}/{filename}"


def _open_dataset(dods_url: str, s3_url: str, source: str) -> xr.Dataset:
    """Open one OFS netCDF file from `source` ("thredds" or "s3"). A THREDDS
    open failure falls back to S3 for that file. Always close the result via
    _close_dataset() so the S3 file handle is released too."""
    if source == "thredds" and _thredds_ok:
        try:
            return xr.open_dataset(dods_url, engine="netcdf4")
        except Exception as e:
            print(f"    THREDDS open failed ({e}); trying S3", file=sys.stderr)
    f = fsspec.filesystem("http").open(
        s3_url, block_size=S3_BLOCK_SIZE, cache_type="blockcache")
    try:
        if f.read(4) == b"\x89HDF":
            f.seek(0)
            ds = xr.open_dataset(f, engine="h5netcdf")
        else:
            # Classic netCDF3 (NYOFS/SJROFS fields files): h5netcdf can't
            # range-read these, but they're small — fetch whole, read in memory.
            f.seek(0)
            ds = xr.open_dataset(io.BytesIO(f.read()), engine="scipy")
    except Exception:
        f.close()
        raise
    ds.encoding["_s3_file"] = f
    return ds


def _close_dataset(ds: xr.Dataset) -> None:
    f = ds.encoding.get("_s3_file")
    ds.close()
    if f is not None:
        f.close()


def _extract_grid(ds: xr.Dataset) -> tuple:
    """Lat/lon/mask — identical across every forecast-hour file for a given
    model/cycle, so callers should fetch this only once per model (see
    process_model) rather than re-downloading it with every hour's file."""
    lat = ds["Latitude"].values.astype(np.float64)
    lon = ds["Longitude"].values.astype(np.float64)
    # A flaky THREDDS/DAP response can hand back NaN-filled coordinates
    # (seen once on CIOFS during a 502 burst: lon[0,0]=NaN broke the GRIB
    # encoder for the whole model). Raising here — before the caller keeps
    # anything — makes that file a per-hour SKIP so the next hour supplies
    # the grid instead.
    if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise ValueError("non-finite Latitude/Longitude in source file")
    if "mask" in ds:
        mask = ds["mask"].values.astype(bool)
    else:
        mask = np.ones(lat.shape, dtype=bool)
    return lat, lon, mask


def _extract_uv(ds: xr.Dataset) -> tuple:
    u = ds["u_eastward"].isel(time=0, Depth=0).values.astype(np.float64)
    v = ds["v_northward"].isel(time=0, Depth=0).values.astype(np.float64)
    return u, v


def _extract_zeta(ds: xr.Dataset) -> np.ndarray:
    """Free-surface elevation (m) of the single time step in a regulargrid
    file, on the same grid as u/v."""
    return ds["zeta"].isel(time=0).values.astype(np.float64)


def _extract_depth(ds: xr.Dataset, shape, name: str, mid: str):
    """Bathymetry (m, positive down) on the model grid as (depth, read_failed).

    - present and readable: (array, False)
    - absent from the product, or of another shape: (None, False); printed.
      The product has no bathymetry, so water level falls back to "finite
      currents" as its only wet test.
    - present but the read raised: (None, True); printed. The caller must NOT
      fall back (dry cells would enter the water level): it drops water level
      for that hour or file and tries again later."""
    if name not in ds:
        print(f"    {mid}: no {name} variable; water level is not checked for dry cells",
              file=sys.stderr)
        return None, False
    try:
        depth = ds[name].values.astype(np.float64)
    except Exception as e:
        print(f"    {mid}: {name} unreadable ({type(e).__name__}: {e}); no water level "
              f"from this hour/file, will retry", file=sys.stderr)
        return None, True
    if depth.shape != tuple(shape):
        print(f"    {mid}: {name} shape {depth.shape} differs from {tuple(shape)}; water "
              f"level is not checked for dry cells", file=sys.stderr)
        return None, False
    return depth, False


def _native_spacing(lat: np.ndarray, lon: np.ndarray, mid: str) -> float:
    """Native grid spacing in degrees, verifying lat and lon spacing agree
    (block pooling below assumes a single uniform step works for both
    axes — see module docstring / spec: "native lat/lon spacing are equal
    in these files")."""
    ny, nx = lat.shape
    nr_lat = abs(float(lat[-1, 0]) - float(lat[0, 0])) / max(ny - 1, 1)
    nr_lon = abs(float(lon[0, -1]) - float(lon[0, 0])) / max(nx - 1, 1)
    if nr_lat > 0 and nr_lon > 0:
        rel_dev = abs(nr_lat - nr_lon) / max(nr_lat, nr_lon)
        if rel_dev > UNIFORMITY_TOLERANCE_FRACTION:
            raise ValueError(
                f"{mid}: native latitude spacing ({nr_lat:.6f} deg) and "
                f"longitude spacing ({nr_lon:.6f} deg) differ by "
                f"{rel_dev:.1%}, exceeding tolerance "
                f"{UNIFORMITY_TOLERANCE_FRACTION:.0%} — cannot pool with a "
                f"single step"
            )
    nr = nr_lat if nr_lat > 0 else nr_lon
    check_uniform(lat[:, 0], nr_lat, "native latitude", mid)
    check_uniform(lon[0, :], nr_lon, "native longitude", mid)
    return nr


def _pool_step(native_spacing_deg: float, target_res_deg: float) -> int:
    """Number of native grid cells per pooled output cell."""
    if native_spacing_deg <= 0:
        return 1
    return max(1, int(round(target_res_deg / native_spacing_deg)))


def process_model(mid, m, d, ch, out_dir, max_hour_override=None, source="thredds",
                  waterlevel=True):
    """Returns (currents path or None, water-level ok). Water level is
    reported ok when it was not requested; a failure there never costs the
    currents file or a currents hour."""
    upper = mid.upper()
    step = m["forecast_step_hours"]
    max_h = max_hour_override if max_hour_override is not None else m["forecast_hours"]
    first_h = m.get("first_forecast_hour", 0)
    hours = list(range(first_h, max_h + 1, step))
    out = os.path.join(out_dir, f"{mid}_currents.grb2")

    mask = None  # native-resolution, flip-applied land/sea mask
    bathy = None  # same grid and flips: bathymetry, for the water-level wet test
    bathy_known = False  # True once h was read, or found absent (fallback rule)
    pool_step = None
    flip_j = flip_i = False
    lat_p = lon_p = None
    inc_lat = inc_lon = None

    au, av, avu, avv, ah = [], [], [], [], []
    # Water level: pooled zeta (float32, to bound memory: Great Lakes are up
    # to 121 steps x 200k cells), its validity and its lead hours. Hours
    # without zeta are simply absent; the currents hour is never skipped.
    wl, wl_valid, wl_hours = [], [], []
    wl_noted = False
    wl_thin = 0  # hours whose zeta covers too little of the currents cells

    for h in hours:
        url = _dods_url(mid, upper, ch, d, h)
        s3_url = _s3_url(mid, d, _regulargrid_name(mid, ch, d, h))
        try:
            ds = _open_dataset(url, s3_url, source)
        except Exception as e:
            print(f"    SKIP +{h:03d}h: {e}", file=sys.stderr)
            continue
        try:
            if mask is None:
                # Grid geometry is identical across every hour of a cycle —
                # fetched exactly once, not re-downloaded per file.
                lat, lon, mask = _extract_grid(ds)
                nr = _native_spacing(lat, lon, mid)

                # Defensive: encode as ascending south->north / west->east
                # regardless of the source's storage order (regulargrid
                # files verified ascending in practice, but don't assume it
                # forever). Flip the NATIVE arrays here, before pooling, so
                # block boundaries fall the same way regardless of source
                # order — flip AFTER pooling would pool mismatched blocks.
                flip_j = lat.shape[0] > 1 and lat[-1, 0] < lat[0, 0]
                if flip_j:
                    lat = lat[::-1, :]
                    lon = lon[::-1, :]
                    mask = mask[::-1, :]
                flip_i = lat.shape[1] > 1 and lon[0, -1] < lon[0, 0]
                if flip_i:
                    lat = lat[:, ::-1]
                    lon = lon[:, ::-1]
                    mask = mask[:, ::-1]

                target_res = m.get("target_res_deg", DEFAULT_RES_DEG)
                pool_step = _pool_step(nr, target_res)
                lat_p = _pool_mean(lat, pool_step)
                lon_p = _pool_mean(lon, pool_step)
                # Safety cap: if the pooled grid is still unreasonably
                # large (e.g. target_res_deg finer than expected relative
                # to native spacing), coarsen further.
                while lat_p.size > 200_000:
                    pool_step *= 2
                    lat_p = _pool_mean(lat, pool_step)
                    lon_p = _pool_mean(lon, pool_step)

                nj, ni = lat_p.shape
                inc_lat = (lat_p[-1, 0] - lat_p[0, 0]) / (nj - 1) if nj > 1 else 0.0
                inc_lon = (lon_p[0, -1] - lon_p[0, 0]) / (ni - 1) if ni > 1 else 0.0
                check_uniform(lat_p[:, 0], inc_lat, "latitude", mid)
                check_uniform(lon_p[0, :], inc_lon, "longitude", mid)

            u, v = _extract_uv(ds)
            z = None
            if waterlevel and not bathy_known:
                # Read h once (flipped like mask). A failed read is retried at
                # the next hour and meanwhile drops water level for this hour:
                # no fallback to the finite-currents rule, which would let dry
                # cells in.
                depth, depth_failed = _extract_depth(ds, mask.shape, "h", mid)
                if not depth_failed:
                    bathy_known = True
                    if depth is not None:
                        bathy = depth[::-1, :] if flip_j else depth
                        bathy = bathy[:, ::-1] if flip_i else bathy
            if waterlevel and bathy_known:
                try:
                    z = _extract_zeta(ds)
                except Exception as e:
                    if not wl_noted:
                        print(f"    no zeta at +{h:03d}h ({type(e).__name__}: {e}); "
                              f"water level drops the hours without it", file=sys.stderr)
                        wl_noted = True
        except Exception as e:
            print(f"    SKIP +{h:03d}h: {e}", file=sys.stderr)
            continue
        finally:
            _close_dataset(ds)

        if flip_j:
            u = u[::-1, :]
            v = v[::-1, :]
        if flip_i:
            u = u[:, ::-1]
            v = v[:, ::-1]

        # Land AND non-finite values (even at points the static mask calls
        # wet) are both treated as missing before pooling — a masked-wet
        # native point with a NaN/Inf fill value must not contaminate a
        # block's mean or falsely mark that block wet. Wetness is
        # per-hour: a block is wet in the output iff at least one native
        # point inside it is both mask-wet and finite at that hour.
        valid_u = mask & np.isfinite(u)
        valid_v = mask & np.isfinite(v)
        u_p, count_u = _pool_weighted(u, valid_u, pool_step)
        v_p, count_v = _pool_weighted(v, valid_v, pool_step)

        au.append(u_p)
        av.append(v_p)
        avu.append(count_u > 0)
        avv.append(count_v > 0)
        ah.append(h)

        if z is not None:
            try:
                if flip_j:
                    z = z[::-1, :]
                if flip_i:
                    z = z[:, ::-1]
                # Only where there are currents this hour. The static mask counts
                # intertidal cells wet, and ROMS wet/dry sets u/v to NaN on dry
                # cells but keeps zeta finite (about the bed level): live CIOFS
                # f003 had 1733 such native cells, zeta up to +14 m. (So the
                # "zeta finite exactly where u is" fact does not hold for every
                # model.) Pooling them would bias the pooled cells that also
                # have currents.
                wl_wet = valid_u & valid_v & np.isfinite(z)
                if bathy is not None:
                    # Finite u/v are not enough either: see WL_MIN_DEPTH_M.
                    wl_wet &= (z + bathy) > WL_MIN_DEPTH_M
                z_p, count_z = _pool_weighted(z, wl_wet, pool_step)
            except Exception as e:
                if not wl_noted:
                    print(f"    zeta unusable at +{h:03d}h ({type(e).__name__}: {e}); "
                          f"water level drops the hours without it", file=sys.stderr)
                    wl_noted = True
            else:
                if wl_hour_usable(m, count_z > 0, (count_u > 0) & (count_v > 0)):
                    wl.append(z_p.astype(np.float32))
                    wl_valid.append(count_z > 0)
                    wl_hours.append(h)
                else:
                    wl_thin += 1

    if not au:
        return None, True
    bd = int(d.strftime("%Y%m%d"))
    bt = int(ch) * 100
    nj, ni = lat_p.shape
    lat0, lon0 = float(lat_p[0, 0]), float(lon_p[0, 0])
    encode_grib2(lat0, lon0, inc_lat, inc_lon, ni, nj, au, av, avu, avv, ah, bd, bt, out)
    if not waterlevel:
        return out, True
    if wl_thin:
        print(f"  {mid}: water level dropped {wl_thin} hour(s) whose zeta covers too few "
              f"currents cells", file=sys.stderr)
    if not enough_wl_steps(mid, m, len(wl), len(ah)):
        return out, False
    arr = dict(lat0=lat0, lon0=lon0, inc_lat=inc_lat, inc_lon=inc_lon, ni=ni, nj=nj,
               bd=bd, bt=bt, hours=ah, valid=[a & b for a, b in zip(avu, avv)],
               wl=wl, wl_valid=wl_valid, wl_hours=wl_hours)
    return out, try_write_waterlevel(mid, m, arr, out_dir)


def _curvilinear_name(model_id: str, cycle: str, d: date, kind: str) -> str:
    return f"{model_id}.t{cycle}z.{d.strftime('%Y%m%d')}.fields.{kind}.nc"


def _dods_url_curvilinear(model_id: str, upper: str, cycle: str, d: date, kind: str) -> str:
    ds = _curvilinear_name(model_id, cycle, d, kind)
    return f"{THREDDS_DODS}/NOAA/{upper}/MODELS/{d.strftime('%Y/%m/%d')}/{ds}"


def _target_grid(bounds: dict, target_res_deg: float) -> tuple:
    """Regular south->north / west->east lat/lon meshgrid spanning bounds,
    matching the ascending-order convention grib2_writer.write_msg assumes for every
    other model. Returns (lon_g, lat_g) each shaped (nj, ni), plus the 1-D
    lats/lons axes."""
    ni = max(2, int(round((bounds["max_lon"] - bounds["min_lon"]) / target_res_deg)) + 1)
    nj = max(2, int(round((bounds["max_lat"] - bounds["min_lat"]) / target_res_deg)) + 1)
    lons = np.linspace(bounds["min_lon"], bounds["max_lon"], ni)
    lats = np.linspace(bounds["min_lat"], bounds["max_lat"], nj)
    lon_g, lat_g = np.meshgrid(lons, lats)
    return lon_g, lat_g, lats, lons


def _regrid_zeta(rec, z, valid, depth, wet, out_nn, lon2d, lat2d, lon_g, lat_g,
                 land_bridge, kind, t_h):
    """Regrids one step's zeta into rec["z"] / rec["zok"] (left None when there
    is too little to regrid)."""
    # Only where there are currents this hour (wet/dry models keep zeta finite
    # on dry cells, see process_model); the clip to the currents mask stays as
    # a safety net for the hull difference.
    wl_points = valid & np.isfinite(z)
    if depth is not None:
        wl_points &= (z + depth) > WL_MIN_DEPTH_M
    if wl_points.sum() < 3:
        print(f"    {kind} {t_h:+.2f}h: fewer than 3 valid zeta points", file=sys.stderr)
        return
    try:
        z_reg = griddata(np.column_stack([lon2d[wl_points], lat2d[wl_points]]),
                         z[wl_points], (lon_g, lat_g), method="linear")
    except Exception as e:
        print(f"    {kind} {t_h:+.2f}h: zeta regrid failed — {e}", file=sys.stderr)
        return
    z_ok = np.isfinite(z_reg) & ~land_bridge
    # griddata's input selection only thins the points; linear interpolation
    # still fills a dry patch (or a hole without currents) inside the wet hull.
    # An output point keeps water level only if its nearest native wet point
    # was itself part of that input.
    dry_ok = wl_points[wet][out_nn].reshape(lon_g.shape)
    rec["n_dry"] = int((z_ok & ~dry_ok).sum())
    rec["z"], rec["zok"] = z_reg, z_ok & dry_ok


def _merge_nowcast_forecast(recs):
    """Time-ordered records. A forecast record within DUP_TIME_TOL_S of a
    nowcast one is dropped: the nowcast is the assimilated state (SJROFS: the
    last nowcast time is the first forecast time)."""
    now = [r["t"] for r in recs if r["kind"] == "nowcast"]
    keep = [r for r in recs
            if r["kind"] == "nowcast"
            or not any(abs(r["t"] - t) * 3600 < DUP_TIME_TOL_S for t in now)]
    return sorted(keep, key=lambda r: r["t"])


def _interp_whole_hours(recs, mid):
    """(hour, record) for every whole hour covered by the records. A record
    within ON_HOUR_TOL_S of the hour is used as is (that hour is never
    interpolated as well); any other hour is interpolated linearly between its
    two bracketing records, which must be less than MAX_INTERP_GAP_H apart
    (else the hour is skipped and printed). Never extrapolates. Interpolates
    the regridded fields; a cell is valid only if valid at both neighbours
    (water level likewise)."""
    out = []
    if not recs:
        return out
    ts = np.array([r["t"] for r in recs])
    tol_h = ON_HOUR_TOL_S / 3600
    for h in range(int(np.ceil(ts[0] - tol_h)), int(np.floor(ts[-1] + tol_h)) + 1):
        near = int(np.argmin(np.abs(ts - h)))
        if abs(ts[near] - h) <= tol_h:
            out.append((h, recs[near]))
            continue
        k = int(np.searchsorted(ts, h, side="right")) - 1  # ts[k] < h
        if k < 0 or k + 1 >= len(recs):
            continue
        a, b = recs[k], recs[k + 1]
        if b["t"] - a["t"] >= MAX_INTERP_GAP_H:
            print(f"    {mid}: no output at {h:+d}h: neighbours {a['t']:+.2f}h and "
                  f"{b['t']:+.2f}h are {b['t'] - a['t']:.2f}h apart", file=sys.stderr)
            continue
        w = (h - a["t"]) / (b["t"] - a["t"])
        r = dict(t=float(h), vu=a["vu"] & b["vu"], vv=a["vv"] & b["vv"],
                 u=(1 - w) * a["u"] + w * b["u"], v=(1 - w) * a["v"] + w * b["v"],
                 z=None, zok=None)
        if a["z"] is not None and b["z"] is not None:
            r["z"] = (1 - w) * a["z"] + w * b["z"]
            r["zok"] = a["zok"] & b["zok"]
        out.append((h, r))
    return out


def process_curvilinear_model(mid, m, d, ch, out_dir, source="thredds", waterlevel=True):
    """Returns (currents path or None, water-level ok), like process_model().

    Curvilinear-grid counterpart to process_model(): fetches the two
    fields.{nowcast,forecast}.nc files (each holding a whole time series,
    unlike the regulargrid path's one-file-per-hour), regrids the native
    curvilinear (2D lon/lat) surface u/v onto a regular lat/lon output grid
    via linear interpolation, and hands off to the same GRIB2 writer. See
    nos_ofs.py's module docstring for the live-verified quirks this
    depends on (fill-padding outside the wet mask, per-model time epoch,
    no rotation needed since u/v are already east/north)."""
    upper = mid.upper()
    sigma_idx = m["sigma_surface_index"]
    bounds = m["bounds"]
    target_res = m.get("target_res_deg", DEFAULT_RES_DEG)
    out = os.path.join(out_dir, f"{mid}_currents.grb2")

    lon_g, lat_g, lats, lons = _target_grid(bounds, target_res)
    nj, ni = lat_g.shape
    inc_lat = float(lats[1] - lats[0]) if nj > 1 else 0.0
    inc_lon = float(lons[1] - lons[0]) if ni > 1 else 0.0

    cycle_ref = datetime.combine(d, datetime.min.time()) + timedelta(hours=int(ch))
    bd = int(d.strftime("%Y%m%d"))
    bt = int(ch) * 100

    au, av, avu, avv, ah = [], [], [], [], []
    # zeta is regridded with the same griddata + land_bridge path as u/v, at
    # the steps whose currents were written.
    wl, wl_valid, wl_hours = [], [], []
    wl_thin = 0
    recs, wl_noted = [], False

    for kind in ("nowcast", "forecast"):
        url = _dods_url_curvilinear(mid, upper, ch, d, kind)
        s3_url = _s3_url(mid, d, _curvilinear_name(mid, ch, d, kind))
        try:
            ds = _open_dataset(url, s3_url, source)
        except Exception as e:
            print(f"    SKIP {kind}: {e}", file=sys.stderr)
            continue
        try:
            # lon/lat/mask carry no time dimension — fetched once per file.
            # mask==0 also covers the fill-padding cells outside the actual
            # curvilinear domain (verified live on SJROFS: every 0.0/0.0
            # padding point is mask==0), so filtering on mask alone keeps
            # bogus (0,0) points out of the interpolation input.
            lon2d = ds["lon"].values.astype(np.float64)
            lat2d = ds["lat"].values.astype(np.float64)
            wet = ds["mask"].values.astype(bool)
            times = ds["time"].values  # CF-decoded to datetime64[ns] by xarray
            u_all = ds["u"].isel(sigma=sigma_idx).values.astype(np.float64)
            v_all = ds["v"].isel(sigma=sigma_idx).values.astype(np.float64)
            zeta_all = None
            depth = None
            if waterlevel:
                depth, depth_failed = _extract_depth(ds, wet.shape, "depth", mid)
                try:
                    if depth_failed:
                        # no fallback to finite currents: dry cells would get in
                        raise ValueError("depth unreadable")
                    zeta_all = ds["zeta"].values.astype(np.float64)
                    if zeta_all.shape != (len(times),) + wet.shape:
                        raise ValueError(f"zeta shape {zeta_all.shape} differs from "
                                         f"{(len(times),) + wet.shape}")
                except Exception as e:
                    zeta_all = None
                    print(f"    {kind}: no usable zeta ({type(e).__name__}: {e}); "
                          f"no water level from this file", file=sys.stderr)
        except Exception as e:
            print(f"    SKIP {kind}: {e}", file=sys.stderr)
            continue
        finally:
            _close_dataset(ds)

        # griddata's linear interpolation fills the ENTIRE convex hull of
        # the wet input points. For a domain where land sits between two
        # wet arms (e.g. NY Harbor wraps around Manhattan on both sides),
        # that hull bridges straight across the landmass and fabricates
        # plausible-looking current values over dry land — confirmed live
        # on NYOFS (a point in the middle of Manhattan, 2.5 km from the
        # nearest actual wet native point, still got a non-null regridded
        # value). Explicitly mask any output point whose nearest wet
        # native point is farther than a few native grid spacings away,
        # regardless of what griddata itself returned. Geometry-only, so
        # computed once per file (wet doesn't vary by timestep) rather
        # than once per hour.
        wet_points = np.column_stack([lon2d[wet], lat2d[wet]])
        wet_tree = cKDTree(wet_points)
        nn_dist, _ = wet_tree.query(wet_points, k=2)
        native_spacing_est = float(np.median(nn_dist[:, 1]))
        out_dist, out_nn = wet_tree.query(np.column_stack([lon_g.ravel(), lat_g.ravel()]))
        land_bridge = (out_dist > native_spacing_est * 2.5).reshape(lon_g.shape)

        for i in range(len(times)):
            t_py = times[i].astype("datetime64[s]").item()
            t_h = (t_py - cycle_ref).total_seconds() / 3600

            u = u_all[i]
            v = v_all[i]
            valid = wet & np.isfinite(u) & np.isfinite(v)
            if valid.sum() < 3:
                print(f"    SKIP {kind} {t_h:+.2f}h: fewer than 3 valid points", file=sys.stderr)
                continue

            points = np.column_stack([lon2d[valid], lat2d[valid]])
            try:
                u_reg = griddata(points, u[valid], (lon_g, lat_g), method="linear")
                v_reg = griddata(points, v[valid], (lon_g, lat_g), method="linear")
            except Exception as e:
                print(f"    SKIP {kind} {t_h:+.2f}h: regrid failed — {e}", file=sys.stderr)
                continue

            rec = dict(t=t_h, kind=kind, u=u_reg, v=v_reg,
                       vu=np.isfinite(u_reg) & ~land_bridge,
                       vv=np.isfinite(v_reg) & ~land_bridge, z=None, zok=None)
            recs.append(rec)

            if zeta_all is not None:
                try:
                    _regrid_zeta(rec, zeta_all[i], valid, depth, wet, out_nn, lon2d, lat2d,
                                 lon_g, lat_g, land_bridge, kind, t_h)
                except Exception as e:
                    # water level must never cost the currents
                    rec["z"] = rec["zok"] = None
                    if not wl_noted:
                        print(f"    {kind} {t_h:+.2f}h: water level failed "
                              f"({type(e).__name__}: {e}); no water level for such steps",
                              file=sys.stderr)
                        wl_noted = True

    recs = _merge_nowcast_forecast(recs)
    steps = _interp_whole_hours(recs, mid)
    hrs = [h for h, _ in steps]
    if any(b <= a for a, b in zip(hrs, hrs[1:])):
        raise ValueError(f"{mid}: output hours not strictly increasing: {hrs}")
    for step, r in steps:
        au.append(r["u"])
        av.append(r["v"])
        avu.append(r["vu"])
        avv.append(r["vv"])
        ah.append(step)
        if r["z"] is not None:
            if wl_hour_usable(m, r["zok"], r["vu"] & r["vv"]):
                wl.append(r["z"].astype(np.float32))
                wl_valid.append(r["zok"])
                wl_hours.append(step)
            else:
                wl_thin += 1
    dry_removed = [r["n_dry"] for r in recs if r.get("n_dry")]
    if dry_removed:
        print(f"  {mid}: dry-hole rule removed up to {max(dry_removed)} water-level output "
              f"point(s) per step ({len(dry_removed)} step(s) affected)", file=sys.stderr)

    if not au:
        return None, True
    lat0, lon0 = float(lats[0]), float(lons[0])
    encode_grib2(lat0, lon0, inc_lat, inc_lon, ni, nj, au, av, avu, avv, ah, bd, bt, out)
    if not waterlevel:
        return out, True
    if wl_thin:
        print(f"  {mid}: water level dropped {wl_thin} step(s) whose zeta covers too few "
              f"currents cells", file=sys.stderr)
    if not enough_wl_steps(mid, m, len(wl), len(ah)):
        return out, False
    arr = dict(lat0=lat0, lon0=lon0, inc_lat=inc_lat, inc_lon=inc_lon, ni=ni, nj=nj,
               bd=bd, bt=bt, hours=ah, valid=[a & b for a, b in zip(avu, avv)],
               wl=wl, wl_valid=wl_valid, wl_hours=wl_hours)
    return out, try_write_waterlevel(mid, m, arr, out_dir)


def _find_cycle_thredds(upper, cycles, d, pattern):
    """Newest cycle listed in THREDDS' catalog for day d, else None. A 404
    just means nothing is published for that day; anything else (503, timeout,
    DNS) marks THREDDS down for the rest of the run and is logged."""
    global _thredds_ok
    import re
    if not _thredds_ok:
        return None
    url = f"{THREDDS_CAT}/NOAA/{upper}/MODELS/{d.strftime('%Y/%m/%d')}/catalog.xml"
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=30) as resp:
            content = resp.read().decode()
    except urllib.error.HTTPError as e:
        if e.code != 404:
            print(f"  THREDDS unavailable ({upper} {d}: HTTP {e.code}) — using S3 from now on", file=sys.stderr)
            _thredds_ok = False
        return None
    except Exception as e:
        print(f"  THREDDS unavailable ({upper} {d}: {e}) — using S3 from now on", file=sys.stderr)
        _thredds_ok = False
        return None
    # Iterate newest-first so a late-day workflow_dispatch packages the
    # most recent cycle instead of always the earliest one available.
    for c in reversed(cycles):
        if re.search(rf'\.t{c}z\..*{pattern}', content):
            return c
    return None


def _find_cycle_s3(upper, cycles, d, pattern):
    """Same as _find_cycle_thredds, via the S3 bucket's object listing."""
    import re
    mid = upper.lower()
    day = d.strftime('%Y/%m/%d')
    for c in reversed(cycles):
        url = f"{S3_BASE}/?prefix={mid}/netcdf/{day}/{mid}.t{c}z.&max-keys=1000"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                keys = re.findall(r'<Key>([^<]*)</Key>', resp.read().decode())
        except Exception as e:
            print(f"  S3 listing failed ({upper} {d} t{c}z: {e})", file=sys.stderr)
            return None
        if any(re.search(rf'\.t{c}z\..*{pattern}', k) for k in keys):
            return c
    return None


def _find_latest_cycle(upper, cycles, d, pattern="regulargrid"):
    """Returns (cycle, source) for the newest published cycle on day d —
    THREDDS first, S3 as fallback — or None."""
    c = _find_cycle_thredds(upper, cycles, d, pattern)
    if c:
        return c, "thredds"
    c = _find_cycle_s3(upper, cycles, d, pattern)
    if c:
        return c, "s3"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/ofs_gribs")
    parser.add_argument(
        "--models", default=None,
        help="Comma-separated model ids to process (default: all models)",
    )
    parser.add_argument(
        "--max-hour", type=int, default=None,
        help="Override the max forecast hour per model (testing only)",
    )
    parser.add_argument(
        "--no-waterlevel", action="store_true",
        help="Skip the water-level (zeta) file",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    today = date.today()

    all_models = {**MODELS, **CURVILINEAR_MODELS}
    selected = args.models.split(",") if args.models else list(all_models.keys())

    # Processed serially — netCDF4/xarray DAP reads are not thread-safe and
    # a ThreadPoolExecutor here is a known segfault risk. This is a daily
    # batch job with no latency requirement, so there's no reason to risk it.
    generated = 0
    failed = []
    wl_failed = []
    waterlevel = not args.no_waterlevel
    for mid in selected:
        is_curvilinear = mid in CURVILINEAR_MODELS
        m = all_models.get(mid)
        if m is None:
            print(f"Unknown model id: {mid}", file=sys.stderr)
            continue

        d = ch = source = None
        cycle_pattern = "fields\\.forecast" if is_curvilinear else "regulargrid"
        for offset in range(3):
            dd = today - timedelta(days=offset)
            found = _find_latest_cycle(mid.upper(), m["cycles"], dd, cycle_pattern)
            if found:
                d, (ch, source) = dd, found
                break

        if ch is None:
            print(f"\n=== {mid} — No data available (last 3 days) ===", file=sys.stderr)
            continue

        print(f"\n=== {mid} ({m['name']}) — cycle {d} {ch}Z via {source} ===", file=sys.stderr)
        # A model can opt out of water level ("waterlevel": False in
        # nos_ofs.py, with the reason there); its currents are unaffected.
        wl_model = waterlevel and m.get("waterlevel", True)
        try:
            if is_curvilinear:
                path, wl_ok = process_curvilinear_model(
                    mid, m, d, ch, args.output_dir, source, waterlevel=wl_model)
            else:
                path, wl_ok = process_model(
                    mid, m, d, ch, args.output_dir, args.max_hour, source, waterlevel=wl_model)
        except Exception as e:
            print(f"  {mid}: ERROR — {type(e).__name__}: {e}", file=sys.stderr)
            traceback.print_exc()
            path, wl_ok = None, True

        if not path or not os.path.exists(path):
            print(f"  {mid}: Failed to generate GRIB2", file=sys.stderr)
            failed.append(mid)
            continue

        sz = os.path.getsize(path)
        print(f"  {os.path.basename(path)}: {sz} bytes", file=sys.stderr)
        generated += 1
        if not wl_ok:
            wl_failed.append(mid)

    # A model with no published cycle in the last 3 days is tolerated (OFS
    # models lag or skip cycles routinely). But a model whose data WAS found
    # and still produced no file is a real fault (missing dependency, schema
    # change, source error) that would otherwise go green while its release
    # asset silently goes stale. Exit 2 for that — the workflow still uploads
    # the models that did succeed, then fails the job. Exit 1 means nothing
    # at all was produced (e.g. THREDDS and S3 both down). Exit 2 also when
    # only water level failed for a model whose currents were written (a model
    # whose currents failed skips water level, so the two lists never overlap).
    if generated == 0:
        print("\nNo GRIB2 files generated for any model — failing.", file=sys.stderr)
        sys.exit(1)
    if failed:
        print(f"\n{len(failed)} model(s) had data but failed to generate: "
              f"{', '.join(failed)} — failing.", file=sys.stderr)
    if wl_failed:
        print(f"\nWater level failed for {len(wl_failed)} model(s): "
              f"{', '.join(wl_failed)} — failing.", file=sys.stderr)
    if failed or wl_failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
