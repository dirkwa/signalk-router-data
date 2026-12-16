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

import warnings

import numpy as np

# Datum vocabulary lives in datum_vocab (stdlib only); re-exported here.
from datum_vocab import (  # noqa: F401
    DATUM_METHODS, DATUM_S100, DATUM_TAGS, METHODS_FOR_DATUM, wl_filename,
)

# 12 bits over a ~16 m range (+-8 m) is a ~4 mm step, well below the
# accuracy of the models themselves, and about half the size of the writer's
# 24-bit default.
WL_BITS_PER_VALUE = 12

DEFAULT_MAX_ABS_WL_M = 12.0
DEFAULT_MIN_WET_FRACTION = 0.9
DEFAULT_MIN_TIDAL_STD_M = 0.05
# The tidal-signal check needs a few hours to see a tide at all.
MIN_STEPS_FOR_TIDAL_CHECK = 6


def mask_ponded(eta3d, valid3d, block=16, quantile=20, max_above_m=0.3, min_block_cells=20,
                min_tidal_range_m=0.3, stagnant_m=0.01, ref_rate_m=0.10):
    """Remove stagnant "pond" cells from a (time, row, col) water-level stack.
    Returns (valid3d_out, tiles_dropped).

    Some models (DCSM) do not mask dry cells in the water level: a dry flat
    keeps a stagnant level that sits above the real water around it (live
    check: 203 cells flat at ~1.29 m for 13 h while the regional median ran
    -0.62..+0.93 m), and is only masked once it is 1-2 m above the tide.
    Regridded as-is, such ponds bleed into their wet neighbours.

    The reference must not contain the ponds themselves (in a tile that is
    mostly ponds a low quantile of all cells is a pond level), so it is taken
    from TIDAL cells only: valid at every step, with a temporal range over
    the whole run above min_tidal_range_m. The stack is tiled into block x
    block tiles; a tile with fewer than min_block_cells tidal cells is
    dropped (all its cells invalid at every step, the safe side; counted in
    tiles_dropped when it had any valid cell). In the other tiles, per step,
    a cell stays valid only if eta <= the `quantile`-th percentile of the
    tidal cells' eta at that step + max_above_m.

    Masking too much only loses data. The real bound on what survives: a
    value is at most max_above_m above the tile's `quantile`-th percentile
    level of the cells that tide over the run, so a pond can survive only
    while it stays within max_above_m of that level (it is not a guarantee
    that every survivor is wet). On the live file the first, per-step
    version of this filter removed 85% of the stuck cells and 4% of the
    truly tidal ones. Non-finite values are never valid and never enter a
    percentile.

    Per-step stagnation rule, on top of the above: a dry cell that reports
    its bed level once the tide has fallen past it still counts as "tidal"
    over the run (its range is > min_tidal_range_m) and sits within
    max_above_m of a falling reference only for a while. At step t such a
    cell is dropped when it moved less than stagnant_m to each neighbouring
    step that exists and is valid (|eta_t - eta_t-1| and |eta_t+1 - eta_t|)
    while the tile's reference moves more than ref_rate_m per hour at that
    step (mean |change| over the available sides). Real water does not sit
    still while the water around it moves 10 cm/h; at slack water the
    reference is still too, so nothing is dropped. Known limit: cells
    draining slowly (2-7 cm/h, e.g. the Saeftinghe marsh) are not caught;
    that is left to validation against gauges (#28).
    """
    eta3d = np.asarray(eta3d, dtype=float)
    ok = np.asarray(valid3d, dtype=bool) & np.isfinite(eta3d)
    out = np.zeros_like(ok)
    always = ok.all(axis=0)
    rng = np.where(ok, eta3d, -np.inf).max(axis=0) - np.where(ok, eta3d, np.inf).min(axis=0)
    tidal = always & (rng > min_tidal_range_m)  # rng is only meaningful where always
    dropped = 0
    _, nr, nc = ok.shape
    for r0 in range(0, nr, block):
        for c0 in range(0, nc, block):
            sl = (slice(None), slice(r0, r0 + block), slice(c0, c0 + block))
            t_tidal = tidal[sl[1:]]
            if t_tidal.sum() < min_block_cells:
                dropped += int(ok[sl].any())
                continue
            t_eta = eta3d[sl]
            t_ok = ok[sl]
            ref = np.array([np.percentile(t_eta[t][t_tidal], quantile) for t in range(len(t_eta))])
            keep = t_ok & (t_eta <= ref[:, None, None] + max_above_m)

            # Stagnation: only the neighbouring steps that exist and are valid count.
            d = np.abs(np.diff(t_eta, axis=0))
            d_ok = t_ok[1:] & t_ok[:-1]
            still_prev = np.ones_like(t_ok)
            still_next = np.ones_like(t_ok)
            has_prev = np.zeros_like(t_ok)
            has_next = np.zeros_like(t_ok)
            still_prev[1:] = ~d_ok | (d < stagnant_m)
            has_prev[1:] = d_ok
            still_next[:-1] = ~d_ok | (d < stagnant_m)
            has_next[:-1] = d_ok
            stagnant = (has_prev | has_next) & still_prev & still_next
            dref = np.abs(np.diff(ref))
            rate = np.zeros(len(ref))
            n = np.zeros(len(ref))
            rate[1:] += dref
            n[1:] += 1
            rate[:-1] += dref
            n[:-1] += 1
            rate /= np.maximum(n, 1)
            keep &= ~(stagnant & (rate > ref_rate_m)[:, None, None])
            out[sl] = keep
    return out, dropped


def mask_above_local(field, valid, window=11, max_above_m=0.5, min_neighbours=10, max_passes=1):
    """Local spike filter for one regridded water-level step.
    Returns (valid_out, removed).

    A valid cell becomes missing when it stands more than max_above_m above
    the median of the OTHER valid cells in its window x window neighbourhood
    (the cell itself is left out, so a spike cannot pull its own reference
    up). With fewer than min_neighbours valid neighbours there is no evidence
    and the cell is kept. Invalid and non-finite cells never enter a median
    and are never made valid. Within one pass each cell is judged against the
    mask the pass started with. A raised patch wider than about half the
    window keeps its own median up, so only its rim goes in the first pass;
    with max_passes > 1 the pass repeats on the thinned mask (it stops early
    when nothing more is removed), which peels such patches from the edge in.
    Only high outliers are removed: a cell below its surroundings (a channel)
    is kept.

    The defaults (min_neighbours=10, max_passes=1) are conservative. The DCSM
    config uses stronger values, min_neighbours=3 and max_passes=10: on live
    DCSM runs a single pass left raised patches wider than ~5 cells standing
    (only their rim goes per pass), and the sparse remnants of the Saeftinghe
    marsh have only 3-9 valid neighbours, so min_neighbours=10 kept cells up
    to 2.7 m above the water.

    Why: DCSM keeps dry flats and marsh (Saeftinghe, Wadden flats) at a level
    1-2.4 m above the water around them, which survives the source-grid pond
    filter and the regridding. numpy only (sliding windows, in row chunks).
    """
    field = np.asarray(field, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(field)
    if window % 2 != 1 or window < 3:
        raise ValueError("window must be odd and >= 3")
    if max_passes < 1:
        raise ValueError("max_passes must be >= 1")
    start = valid
    h = window // 2
    rows_todo = None  # first pass: every row
    for _ in range(max_passes):
        new, n = _above_local_pass(field, valid, window, max_above_m, min_neighbours, rows_todo)
        if n == 0:
            break
        # Only cells within h rows of a removed cell see a changed window.
        lost = np.flatnonzero((valid & ~new).any(axis=1))
        rows_todo = np.zeros(field.shape[0], dtype=bool)
        for r in lost:
            rows_todo[max(r - h, 0):r + h + 1] = True
        valid = new
    return valid, int(start.sum() - valid.sum())


def _above_local_pass(field, valid, window, max_above_m, min_neighbours, rows_todo=None):
    h = window // 2
    nr, nc = field.shape
    vals = np.where(valid, field, np.nan)
    padded = np.full((nr + 2 * h, nc + 2 * h), np.nan)
    padded[h:h + nr, h:h + nc] = vals
    win = np.lib.stride_tricks.sliding_window_view(padded, (window, window))
    out = valid.copy()
    has_cells = valid.any(axis=1)
    if rows_todo is not None:
        has_cells &= rows_todo
    rows_with_cells = np.flatnonzero(has_cells)
    chunk = 32
    for start in range(0, len(rows_with_cells), chunk):
        rows = rows_with_cells[start:start + chunk]
        w = win[rows].reshape(len(rows), nc, window * window).copy()
        w[:, :, (window * window) // 2] = np.nan  # leave the cell itself out
        n = np.isfinite(w).sum(axis=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
            med = np.nanmedian(w, axis=2)
        bad = valid[rows] & (n >= min_neighbours) & (vals[rows] - med > max_above_m)
        out[rows] &= ~bad
    return out, int(valid.sum() - out.sum())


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
