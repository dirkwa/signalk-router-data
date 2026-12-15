#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Shared GRIB2 encoding tail for the daily current-forecast generators
(generate_ofs_gribs.py, generate_ibi_gribs.py, generate_ciops_gribs.py, ...). Extracted once a second
generator needed the identical output side: grid_simple packing, discipline
10 "oceanographic", bitmap-encoded missing values, regular_ll
south->north / west->east scanning. encode_grib2 writes currents
(category 1, params 2=u/3=v); encode_scalar_grib2 writes one single-parameter
field per hour (e.g. water level: category 3, param 1). Each caller
owns everything upstream of this (fetching, pooling/regridding, per-model
quirks) — this module only knows how to write already-regular-grid
arrays as GRIB2 messages, plus the wet-aware block-pooling helpers shared
by the generators that downsample a regular native grid (OFS, CIOPS).

Requires: numpy, eccodes.
"""

import os
import sys
import time

import numpy as np

# Sentinel written at masked/non-finite grid points. eccodes excludes any
# point equal to this value from the packed data section and builds the
# GRIB2 bitmap accordingly (bitmapPresent=1) — the plugin's parser then
# decodes those points as NaN via the bitmap, not as a fake 0.0 current.
MISSING_VALUE = -9999.0
# Max deviation from perfectly uniform spacing tolerated in a coordinate
# axis, as a fraction of the computed increment, before treating the grid
# as non-uniform and aborting.
UNIFORMITY_TOLERANCE_FRACTION = 0.03

# GRIB2 product identification (discipline 10 = oceanographic products).
DISCIPLINE_OCEANOGRAPHIC = 10
# Category 1 "currents": param 2 = u (eastward), 3 = v (northward).
CATEGORY_CURRENTS = 1
# The plugin (src/gribcurrents.ts isCurrentField/buildSlots) pairs strictly on
# params (2,3) or (0,1); u=1/v=2 would be silently misread as something else.
PARAM_CURRENT_U = 2
PARAM_CURRENT_V = 3
# Category 3 "surface properties": param 1 = deviation of sea level from
# mean, in metres.
CATEGORY_SURFACE_PROPERTIES = 3
PARAM_SEA_LEVEL_DEVIATION = 1


def check_uniform(coords_1d: np.ndarray, inc: float, axis_name: str, label: str) -> None:
    """Sanity check that a coordinate axis is (close to) uniformly spaced.
    Encoding a non-uniform axis as a regular_ll grid with a single
    increment would silently mislocate every sample past the first
    non-uniform gap, so we abort with a clear error instead."""
    if len(coords_1d) < 2:
        return
    diffs = np.diff(coords_1d)
    max_dev = float(np.max(np.abs(diffs - inc)))
    tol = max(abs(inc) * UNIFORMITY_TOLERANCE_FRACTION, 1e-9)
    if max_dev > tol:
        raise ValueError(
            f"{label}: {axis_name} spacing not uniform "
            f"(max deviation {max_dev:.6f} deg exceeds tolerance {tol:.6f} deg) — aborting"
        )


def pool_mean(arr: np.ndarray, step: int) -> np.ndarray:
    """Plain (unweighted) step x step block-mean pool, truncating to whole
    blocks. Used for the lat/lon coordinate arrays, which are always
    defined (never masked) on the NOS OFS regulargrid files — the block mean of
    a uniform axis is exactly the block center."""
    ny, nx = arr.shape
    ny2, nx2 = (ny // step) * step, (nx // step) * step
    pny, pnx = ny2 // step, nx2 // step
    return arr[:ny2, :nx2].reshape(pny, step, pnx, step).mean(axis=(1, 3))


def pool_weighted(arr: np.ndarray, valid: np.ndarray, step: int) -> tuple:
    """Wet-aware step x step block-mean pool: averages only the native
    points where `valid` is True (mask AND per-hour isfinite — see
    caller), truncating to whole blocks. A dry/land native cell in a
    mostly-wet block does not drag the mean toward zero, and a channel
    narrower than one output cell still contributes its wet points to that
    cell's mean instead of vanishing entirely.

    Returns (mean, wet_count) both shaped (ny // step, nx // step); mean is
    NaN wherever wet_count is 0 (the caller must treat those as missing —
    NaN is never itself a valid packed value)."""
    ny, nx = arr.shape
    ny2, nx2 = (ny // step) * step, (nx // step) * step
    pny, pnx = ny2 // step, nx2 // step
    arr_t = arr[:ny2, :nx2].reshape(pny, step, pnx, step)
    valid_t = valid[:ny2, :nx2].reshape(pny, step, pnx, step)
    count = valid_t.sum(axis=(1, 3))
    total = np.where(valid_t, arr_t, 0.0).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return mean, count


def write_msg(f, data, valid, lat0, lon0, inc_lat, inc_lon, ni, nj, date_val, time_val, step,
              category, parameter, bits_per_value=None):
    """Write one GRIB2 message (discipline 10) with the given parameterCategory
    and parameterNumber to the open binary file `f`."""
    if data.shape != (nj, ni) or valid.shape != (nj, ni):
        raise ValueError(
            f"write_msg: data/valid shape {data.shape}/{valid.shape} != (nj, ni) = {(nj, ni)}")
    import eccodes as ec

    gid = ec.codes_grib_new_from_samples("GRIB2")
    try:
        ec.codes_set(gid, "centre", 7)  # NCEP/US (NOAA-derived data); also used for Copernicus-derived output
        ec.codes_set(gid, "dataDate", date_val)
        ec.codes_set(gid, "dataTime", time_val)
        ec.codes_set(gid, "stepRange", step)
        ec.codes_set(gid, "stepType", "instant")
        ec.codes_set(gid, "typeOfLevel", "surface")
        ec.codes_set(gid, "level", 0)
        ec.codes_set(gid, "gridType", "regular_ll")
        ec.codes_set(gid, "Ni", ni)
        ec.codes_set(gid, "Nj", nj)
        ec.codes_set(gid, "latitudeOfFirstGridPointInDegrees", lat0)
        ec.codes_set(gid, "longitudeOfFirstGridPointInDegrees", lon0)
        # Last grid point is derived from first point + (N-1)*increment so
        # it is exactly consistent with Ni/Nj and the increments, rather
        # than an independently-measured corner that could disagree by a
        # fraction of a cell with the declared increment.
        ec.codes_set(gid, "latitudeOfLastGridPointInDegrees", lat0 + (nj - 1) * inc_lat)
        ec.codes_set(gid, "longitudeOfLastGridPointInDegrees", lon0 + (ni - 1) * inc_lon)
        ec.codes_set(gid, "iDirectionIncrementInDegrees", abs(inc_lon))
        ec.codes_set(gid, "jDirectionIncrementInDegrees", abs(inc_lat))
        # Callers are responsible for flipping their arrays to ascending
        # (south->north / west->east) before calling in — this is always
        # that scan order.
        ec.codes_set(gid, "iScansNegatively", 0)
        ec.codes_set(gid, "jScansPositively", 1)
        ec.codes_set(gid, "discipline", DISCIPLINE_OCEANOGRAPHIC)
        ec.codes_set(gid, "parameterCategory", category)
        ec.codes_set(gid, "parameterNumber", parameter)
        ec.codes_set(gid, "packingType", "grid_simple")
        # None keeps eccodes' default (24 bits). 12 bits still resolves
        # currents to ~1 mm/s; see generate_dcsm_gribs.py.
        if bits_per_value is not None:
            ec.codes_set(gid, "bitsPerValue", int(bits_per_value))
        ec.codes_set(gid, "bitmapPresent", 1)
        ec.codes_set(gid, "missingValue", MISSING_VALUE)
        out = data.astype(np.float64)
        out[~valid] = MISSING_VALUE
        ec.codes_set_values(gid, out.ravel())
        ec.codes_write(gid, f)
    finally:
        ec.codes_release(gid)


def _write_atomic(path, write_all):
    # Written to a temp name and renamed only on success: the workflows
    # upload every ./*.grb2 in the output dir, so a failed encode must never
    # leave a truncated file under the final name (it would clobber the
    # previous good release asset).
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            write_all(f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def encode_grib2(lat0, lon0, inc_lat, inc_lon, ni, nj, all_u, all_v, all_valid_u, all_valid_v, hours, bd, bt, path,
                 bits_per_value=None):
    """Write u/v current messages (category 1, params 2/3), one u+v pair per
    hour, atomically. The per-hour sequences must have equal length."""
    def write_all(f):
        for h, u, v, valid_u, valid_v in zip(hours, all_u, all_v, all_valid_u, all_valid_v, strict=True):
            write_msg(f, u, valid_u, lat0, lon0, inc_lat, inc_lon, ni, nj, bd, bt, h,
                      CATEGORY_CURRENTS, PARAM_CURRENT_U, bits_per_value)
            write_msg(f, v, valid_v, lat0, lon0, inc_lat, inc_lon, ni, nj, bd, bt, h,
                      CATEGORY_CURRENTS, PARAM_CURRENT_V, bits_per_value)

    _write_atomic(path, write_all)


def encode_scalar_grib2(lat0, lon0, inc_lat, inc_lon, ni, nj, fields, valids, hours, bd, bt, path, *,
                        category, parameter, bits_per_value=None):
    """Write one message per hour of a single scalar parameter (e.g. water
    level: CATEGORY_SURFACE_PROPERTIES / PARAM_SEA_LEVEL_DEVIATION). Same grid
    conventions and atomic temp-file + rename behaviour as encode_grib2."""
    def write_all(f):
        for h, data, valid in zip(hours, fields, valids, strict=True):
            write_msg(f, data, valid, lat0, lon0, inc_lat, inc_lon, ni, nj, bd, bt, h,
                      category, parameter, bits_per_value)

    _write_atomic(path, write_all)


def retry(fn, *, label, attempts=3, delay=30, **kwargs):
    """Call fn(**kwargs), retrying transient failures with a growing delay.
    Meant for network calls (CMEMS subset); deterministic errors should not
    be wrapped in it."""
    for i in range(1, attempts + 1):
        try:
            return fn(**kwargs)
        except Exception as e:
            if i == attempts:
                raise
            wait = delay * i
            print(f"  {label}: attempt {i}/{attempts} failed "
                  f"({type(e).__name__}: {e}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
