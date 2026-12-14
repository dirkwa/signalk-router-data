#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Shared GRIB2 encoding tail for the daily current-forecast generators
(generate_ofs_gribs.py, generate_ibi_gribs.py, generate_ciops_gribs.py, ...). Extracted once a second
generator needed the identical output side: grid_simple packing, discipline
10 "oceanographic" / category 1 "currents", params 2=u/3=v (and, when the
model has it, category 3 param 1 "deviation of sea level from mean" for the
water level), bitmap-encoded
missing values, regular_ll south->north / west->east scanning. Each caller
owns everything upstream of this (fetching, pooling/regridding, per-model
quirks) — this module only knows how to write already-regular-grid u/v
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


# Water level message: discipline 10, category 3 "surface properties",
# param 1 "deviation of sea level from mean" (m) — what ocean models give as
# their sea surface height (zos, zeta). The plugin writes it as S-104.
WATER_LEVEL = (3, 1)


def write_msg(f, data, valid, lat0, lon0, inc_lat, inc_lon, ni, nj, date_val, time_val, step, is_u,
              bits_per_value=None, parameter=None):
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
        ec.codes_set(gid, "discipline", 10)
        # 2 = u-component (eastward), 3 = v-component (northward) — the
        # plugin (src/gribcurrents.ts isCurrentField/buildSlots) pairs
        # strictly on params (2,3) or (0,1); u=1/v=2 would be silently
        # misread as something else entirely. `parameter` overrides both
        # (category, number), e.g. WATER_LEVEL.
        category, number = parameter if parameter is not None else (1, 2 if is_u else 3)
        ec.codes_set(gid, "parameterCategory", category)
        ec.codes_set(gid, "parameterNumber", number)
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


def encode_grib2(lat0, lon0, inc_lat, inc_lon, ni, nj, all_u, all_v, all_valid_u, all_valid_v, hours, bd, bt, path,
                 bits_per_value=None, all_level=None, all_valid_level=None):
    """Writes u and v per hour, plus the water level where `all_level` gives
    one for that hour (None entries, or no `all_level` at all, write none) —
    on the same grid, metres above mean sea level."""
    levels = all_level if all_level is not None else [None] * len(hours)
    valid_levels = all_valid_level if all_valid_level is not None else [None] * len(hours)
    # Written to a temp name and renamed only on success: the workflows
    # upload every ./*.grb2 in the output dir, so a failed encode must never
    # leave a truncated file under the final name (it would clobber the
    # previous good release asset).
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            for h, u, v, valid_u, valid_v, level, valid_level in zip(
                    hours, all_u, all_v, all_valid_u, all_valid_v, levels, valid_levels):
                write_msg(f, u, valid_u, lat0, lon0, inc_lat, inc_lon, ni, nj, bd, bt, h, True,
                          bits_per_value)
                write_msg(f, v, valid_v, lat0, lon0, inc_lat, inc_lon, ni, nj, bd, bt, h, False,
                          bits_per_value)
                if level is not None:
                    # Heights need finer steps than currents: keep eccodes'
                    # default packing, not the caller's current-sized one.
                    write_msg(f, level, valid_level, lat0, lon0, inc_lat, inc_lon, ni, nj, bd, bt, h, False,
                              parameter=WATER_LEVEL)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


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


def subset_currents(subset, *, label, variables, optional, **kwargs):
    """Subset the currents with the optional variables (the water level)
    when the dataset has them; a dataset that lacks one fails the whole
    request, so the currents are then asked for alone."""
    if optional:
        try:
            return retry(subset, label=label, variables=variables + optional, **kwargs)
        except Exception as e:
            print(f"  {label}: subset with {', '.join(optional)} failed ({type(e).__name__}: {e}); "
                  "retrying without", file=sys.stderr)
    return retry(subset, label=label, variables=variables, **kwargs)


def fetch_mdt(subset, *, label, dataset_id, path, **bounds):
    """Fetch the model's mean dynamic topography (its mean sea surface above
    the geoid) into `path`; False (with a note) when that fails."""
    try:
        retry(
            subset,
            label=f"{label} mdt",
            dataset_id=dataset_id,
            dataset_part="mdt",
            variables=["mdt"],
            output_filename=os.path.basename(path),
            output_directory=os.path.dirname(path),
            overwrite=True,
            disable_progress_bar=True,
            **bounds,
        )
        return True
    except Exception as e:
        print(f"  {label}: no mean dynamic topography ({type(e).__name__}: {e}) — no water level", file=sys.stderr)
        return False


def open_optional(open_dataset, path, label, what):
    """Open a dataset only the water level needs; None (with a note) when
    that fails, so the currents are still written."""
    try:
        return open_dataset(path)
    except Exception as e:
        print(f"  {label}: cannot open the {what} ({type(e).__name__}: {e}) — no water level", file=sys.stderr)
        return None


def _same_grid(a, b, label, what):
    for axis in ("latitude", "longitude"):
        x = a[axis].values
        y = b[axis].values
        if x.shape != y.shape or not np.allclose(x, y, atol=1e-6):
            print(f"  {label}: {what} {axis} differs from the currents' — no water level", file=sys.stderr)
            return False
    return True


def water_level_source(ssh_ds, ds, variable, label, mdt_ds=None, needs_mdt=False):
    """The water level above the model's mean sea surface for the water level
    messages, or None (with a note) when the dataset lacks it or lies on
    another grid than the currents in `ds` — the messages share the currents'
    grid definition. A height above the geoid (`needs_mdt`) has the model's
    mean dynamic topography from `mdt_ds` taken off, and without it gives no
    water level."""
    if ssh_ds is None:
        return None
    if variable not in ssh_ds:
        print(f"  {label}: no {variable} in the dataset — no water level", file=sys.stderr)
        return None
    if ssh_ds is not ds and not _same_grid(ssh_ds, ds, label, variable):
        return None
    ssh = ssh_ds[variable]
    if "depth" in ssh.dims:
        ssh = ssh.isel(depth=0)
    if needs_mdt:
        if mdt_ds is None or "mdt" not in mdt_ds or not _same_grid(mdt_ds, ds, label, "mdt"):
            if mdt_ds is not None:
                print(f"  {label}: no usable mean dynamic topography — no water level", file=sys.stderr)
            return None
        mdt = mdt_ds["mdt"]
        for dim in ("time", "depth"):
            if dim in mdt.dims:
                mdt = mdt.isel({dim: 0})
    try:
        # Read now, so a file that fails to read costs the water level only.
        if needs_mdt:
            return ssh.load() - mdt.transpose("latitude", "longitude").values
        return ssh.load()
    except Exception as e:
        print(f"  {label}: cannot read the {variable} ({type(e).__name__}: {e}) — no water level", file=sys.stderr)
        return None


def water_level_at(ssh, time, flip_lat, flip_lon):
    """The water level field at `time` in the currents' scan order, or None
    when there is no source or no field at exactly that time."""
    if ssh is None:
        return None
    try:
        level = ssh.sel(time=time).values.astype(np.float64)
    except KeyError:
        return None
    if flip_lat:
        level = level[::-1, :]
    if flip_lon:
        level = level[:, ::-1]
    return level
