#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Shared water-level helpers for the daily forecast generators
(generate_ibi_gribs.py, generate_dcsm_gribs.py, ...): output file naming,
grid comparison, the sanity checks run before a water-level file is
written, and wet-aware regridding for models that dry out.

Water level is written next to the currents as its own file per region
(`<rid>_wl_<datum tag>.grb2`, one message per hour: discipline 10, category 3,
parameter 1, see grib2_writer.encode_scalar_grib2). It is optional: a failed
check drops only that file, never the currents.

Datum tag: the raw model fields are not a "model mean". IBI `zos` is above
the geoid (it includes the mean dynamic topography) and DCSM `sep` is above
the model's own reference level, so unprocessed output is tagged `native`
(catalog `vertical_datum: "model_native"`). A file with the model mean
removed would be `_wl_msl`; chart-datum files are `_wl_lat`, `_wl_mllw`,
`_wl_cd`.

Requires: numpy.
"""

import numpy as np

# 12 bits over a ~16 m range (+-8 m) is a ~4 mm step, well below the
# accuracy of the models themselves, and about half the size of the writer's
# 24-bit default.
WL_BITS_PER_VALUE = 12

# Region config "vertical_datum" -> file name tag.
DATUM_TAGS = {"model_native": "native", "msl": "msl", "lat": "lat", "mllw": "mllw", "chs_cd": "cd"}

DEFAULT_MAX_ABS_WL_M = 12.0
DEFAULT_MIN_WET_FRACTION = 0.9
DEFAULT_MIN_TIDAL_STD_M = 0.05
# The tidal-signal check needs a few hours to see a tide at all.
MIN_STEPS_FOR_TIDAL_CHECK = 6


def wl_filename(rid: str, vertical_datum: str) -> str:
    try:
        tag = DATUM_TAGS[vertical_datum]
    except KeyError:
        raise ValueError(f"{rid}: unknown vertical datum {vertical_datum!r} "
                         f"(known: {', '.join(DATUM_TAGS)})") from None
    return f"{rid}_wl_{tag}.grb2"


def mask_ponded(eta2d, valid2d, block=16, quantile=20, max_above_m=0.3, min_block_cells=20):
    """Return a copy of `valid2d` with stagnant "pond" cells removed.

    Some models (DCSM) do not mask dry cells in the water level: a dry flat
    keeps a stagnant level that sits above the real water around it (live
    check: 203 cells flat at ~1.29 m for 13 h while the regional median ran
    -0.62..+0.93 m), and the cell is only masked once it is already 1-2 m
    above the tide. Regridded as-is, such ponds bleed into their wet
    neighbours.

    The source array is tiled into block x block tiles. In each tile with at
    least min_block_cells valid cells, ref = the `quantile`-th percentile of
    the valid values (a low quantile: roughly the local water level), and a
    cell stays valid only if eta <= ref + max_above_m. Cells in tiles with
    fewer valid cells (mostly land) become invalid, the safe side.

    A dry cell can only sit above the surrounding water, so masking too much
    only loses data and never adds a wrong value: whatever survives is at
    most max_above_m above its tile's low-quantile water level. On the live
    file this removed 85% of the stuck cells and 4% of the truly tidal ones.
    Non-finite values are never valid and never enter a percentile."""
    eta2d = np.asarray(eta2d, dtype=float)
    ok = np.asarray(valid2d, dtype=bool) & np.isfinite(eta2d)
    out = np.zeros_like(ok)
    nr, nc = ok.shape
    for r0 in range(0, nr, block):
        for c0 in range(0, nc, block):
            t_ok = ok[r0:r0 + block, c0:c0 + block]
            if t_ok.sum() < min_block_cells:
                continue
            t_eta = eta2d[r0:r0 + block, c0:c0 + block]
            ref = np.percentile(t_eta[t_ok], quantile)
            out[r0:r0 + block, c0:c0 + block] = t_ok & (t_eta <= ref + max_above_m)
    return out


def check_waterlevel(fields, valids, hours, *, currents_valid, currents_hours, cfg) -> list:
    """Sanity-check water-level steps before they are written. Returns a list
    of problem descriptions; an empty list means pass.

    fields/valids: per step (nj, ni) arrays, hours: lead hour per step.
    currents_valid/currents_hours: the same for the currents already written
    (water level may only be defined where there are currents, and only at
    hours that have currents). cfg keys (all optional): max_abs_wl_m,
    min_wet_fraction, min_tidal_std_m. Wetting and drying is expected, so
    the wet-fraction check is a floor on the share of currents cells that
    still have a water level, not an equality."""
    max_abs = cfg.get("max_abs_wl_m", DEFAULT_MAX_ABS_WL_M)
    min_wet = cfg.get("min_wet_fraction", DEFAULT_MIN_WET_FRACTION)
    min_std = cfg.get("min_tidal_std_m", DEFAULT_MIN_TIDAL_STD_M)
    problems = []

    if len(hours) == 0:
        return ["no water-level steps"]
    if not (len(fields) == len(valids) == len(hours)):
        return [f"{len(fields)} fields / {len(valids)} masks / {len(hours)} hours differ in length"]
    if any(b <= a for a, b in zip(hours, hours[1:])):
        problems.append(f"hours not strictly increasing: {list(hours)}")
    cur_idx = {h: i for i, h in enumerate(currents_hours)}
    not_in = [h for h in hours if h not in cur_idx]
    if not_in:
        problems.append(f"hours without currents: {not_in}")

    for data, valid, h in zip(fields, valids, hours):
        n_valid = int(valid.sum())
        if not np.isfinite(data[valid]).all():
            problems.append(f"+{h} h: non-finite water level on valid cells")
            continue
        if n_valid and np.abs(data[valid]).max() > max_abs:
            problems.append(f"+{h} h: |water level| up to {np.abs(data[valid]).max():.2f} m "
                            f"exceeds {max_abs} m")
        if h not in cur_idx:
            continue
        cv = currents_valid[cur_idx[h]]
        if (valid & ~cv).any():
            problems.append(f"+{h} h: {int((valid & ~cv).sum())} water-level cells outside "
                            f"the currents mask")
        n_cur = int(cv.sum())
        if n_cur and n_valid / n_cur < min_wet:
            problems.append(f"+{h} h: only {100 * n_valid / n_cur:.0f}% of the currents cells "
                            f"have a water level (minimum {100 * min_wet:.0f}%)")

    if len(hours) >= MIN_STEPS_FOR_TIDAL_CHECK and not problems:
        stack = np.stack([np.asarray(v, dtype=bool) for v in valids])
        always = stack.all(axis=0)
        if not always.any():
            problems.append("no cell has a water level at every step")
        else:
            std = np.std(np.stack([np.asarray(f)[always] for f in fields]), axis=0)
            if float(np.median(std)) < min_std:
                problems.append(f"no tidal signal: median temporal std "
                                f"{float(np.median(std)):.3f} m < {min_std} m")
    return problems


def regrid_wet(mat, target_valid, values, wet, min_wet_weight: float = 0.5):
    """Apply the sparse interpolation matrix `mat` (n_target x n_source) to
    `values`, using only the source cells where `wet` is True: a weighted
    mean over the wet contributors. Targets where `target_valid` is False or
    the wet weight is below min_wet_weight are NaN (missing). Returns
    (out, out_valid), both shaped like the target vector.

    Dry source values are zero-filled before the product: they may be NaN
    and NaN x 0 = NaN, while `mat` stores explicit zero weights (np.clip),
    so one dry cell would otherwise poison its neighbours. The nearest-cell
    fallback rows (weight 1) need no special case: a dry source gives
    den 0, so the target is missing."""
    wet = np.asarray(wet, dtype=bool)
    num = mat @ np.where(wet, values, 0.0)
    den = mat @ wet.astype(float)
    out_valid = np.asarray(target_valid, dtype=bool).ravel() & (den >= min_wet_weight)
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=out_valid)
    return out, out_valid
