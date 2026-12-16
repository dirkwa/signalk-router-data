# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Tests for waterlevel.py: file naming, grid comparison, the pre-write
checks and the wet-aware regridding."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import waterlevel as wl

NJ, NI = 4, 5


def test_wl_filename():
    assert wl.wl_filename("ibi_biscay", "model_native") == "ibi_biscay_wl_native.grb2"
    assert wl.wl_filename("x", "chs_cd") == "x_wl_cd.grb2"
    with pytest.raises(ValueError, match="unknown vertical datum"):
        wl.wl_filename("x", "bogus")


T = 6


def _stack(n=32):
    """Water on a gentle slope (0.01 m per column) with a +-0.5 m tide."""
    tide = 0.5 * np.sin(np.arange(T))[:, None, None]
    return tide + np.tile(0.01 * np.arange(n), (n, 1))[None], np.ones((T, n, n), dtype=bool)


def test_mask_ponded_removes_dry_cells_above_water():
    eta, valid = _stack()
    eta[:, 5, 5] = eta[:, 6, 5] = 1.3  # dry cells pinned above the water, unmasked and finite
    out, dropped = wl.mask_ponded(eta, valid)
    assert not out[:, 5, 5].any() and not out[:, 6, 5].any()
    # Water on the slope stays (the slope spans 0.15 m per 16-cell tile).
    assert out.sum() == valid.sum() - 2 * T
    assert dropped == 0


def test_mask_ponded_pond_dominated_tile_is_dropped():
    # Left tile: tidal. Right tile: 240 of 256 cells are ponds pinned above the
    # water (a q20 over all its cells would be a pond level); too few tidal
    # cells remain, so the whole tile goes.
    eta, valid = _stack(16)
    eta = np.concatenate([eta, eta.copy()], axis=2)
    valid = np.concatenate([valid, valid.copy()], axis=2)
    pond = np.zeros((16, 16), dtype=bool)
    pond.flat[:240] = True  # 16 tidal cells left, < min_block_cells
    pond_idx = np.nonzero(np.concatenate([np.zeros((16, 16), bool), pond], axis=1))
    eta[(slice(None),) + pond_idx] = 1.2
    out, dropped = wl.mask_ponded(eta, valid)
    assert not out[:, :, 16:].any()
    assert out[:, :, :16].all()
    assert dropped == 1


def test_mask_ponded_ponds_dominate_a_kept_tile():
    # 40 tidal cells keep the tile (>= min_block_cells), but 216 of the 256
    # valid cells (84%) are unmasked ponds pinned above the water. A reference
    # taken from all valid cells would itself be a pond level and keep them.
    eta, valid = _stack(16)
    flat = np.zeros(256, dtype=bool)
    flat[40:] = True
    pond = flat.reshape(16, 16)
    eta[:, pond] = 1.2
    out, dropped = wl.mask_ponded(eta, valid)
    assert not (out & pond).any()
    assert out[:, ~pond].all()
    assert dropped == 0


def _falling(n_steps, slack_from=None):
    """16x16 tidal tile whose level falls 0.2 m/h (and stands still from
    slack_from on), as a (time, 16, 16) stack."""
    steps = np.arange(n_steps) if slack_from is None else np.minimum(np.arange(n_steps), slack_from)
    level = 1.0 - 0.2 * steps
    return np.tile(level[:, None, None], (1, 16, 16))


def test_mask_ponded_drops_stuck_cell_while_tide_moves():
    eta = _falling(8)
    eta[3:, 5, 5] = eta[3, 5, 5]  # follows the tide, then sticks at its bed level
    valid = np.ones(eta.shape, dtype=bool)
    # max_above_m is huge so only the stagnation rule can act here.
    out, _ = wl.mask_ponded(eta, valid, max_above_m=5.0)
    assert out[:4, 5, 5].all()        # still following the tide (t=3 moved 0.2 m in)
    assert not out[4:, 5, 5].any()    # stuck while the reference falls 0.2 m/h
    assert out.sum() == valid.sum() - 4


def test_mask_ponded_keeps_cells_at_slack_water():
    eta = _falling(9, slack_from=4)   # falls for 4 h, then the tide stands still
    valid = np.ones(eta.shape, dtype=bool)
    out, _ = wl.mask_ponded(eta, valid, max_above_m=5.0)
    assert out[5:7].all()             # nothing moves, reference nearly still: kept


def test_mask_ponded_sparse_tile_is_invalid():
    eta, valid = _stack()
    valid[:, :16, :16] = False
    valid[:, :3, :3] = True  # 9 cells < min_block_cells: mostly land
    out, dropped = wl.mask_ponded(eta, valid)
    assert not out[:, :16, :16].any()
    assert out[:, 16:, 16:].all()
    assert dropped == 1


def test_mask_ponded_nan_never_spreads():
    eta, valid = _stack()
    eta[2, 3, 3] = np.nan  # NaN under a still-True valid flag
    out, _ = wl.mask_ponded(eta, valid)
    assert not out[2, 3, 3]
    # The cell is not valid at every step, so it only loses itself at that step.
    assert out.sum() == valid.sum() - 1


def _good(n=8):
    """A tide of +-1 m on a grid whose currents mask equals the water-level mask."""
    hours = list(range(n))
    valid = np.ones((NJ, NI), dtype=bool)
    valid[0, 0] = False
    fields = [np.full((NJ, NI), np.sin(h)) for h in hours]
    return fields, [valid.copy() for _ in hours], hours, [valid.copy() for _ in hours]


def _check(fields, valids, hours, cvalid, chours=None, cfg=None):
    return wl.check_waterlevel(fields, valids, hours, currents_valid=cvalid,
                               currents_hours=hours if chours is None else chours, cfg=cfg or {})


def test_check_passes():
    f, v, h, cv = _good()
    assert _check(f, v, h, cv) == []


def test_check_non_finite():
    f, v, h, cv = _good()
    f[2][1, 1] = np.nan
    assert any("non-finite" in p for p in _check(f, v, h, cv))


def test_check_range():
    f, v, h, cv = _good()
    f[2][1, 1] = 20.0
    assert any("exceeds" in p for p in _check(f, v, h, cv))
    assert _check(f, v, h, cv, cfg={"max_abs_wl_m": 25.0}) == []


def test_check_outside_currents_mask():
    f, v, h, cv = _good()
    cv[3] = cv[3].copy()
    cv[3][1, 1] = False
    assert any("outside the currents mask" in p for p in _check(f, v, h, cv))


def test_check_wet_fraction():
    f, v, h, cv = _good()
    v[4] = v[4].copy()
    v[4][:2] = False  # half the cells dry at one step
    assert any("have a water level" in p for p in _check(f, v, h, cv))
    assert _check(f, v, h, cv, cfg={"min_wet_fraction": 0.3}) == []


def test_check_no_tide():
    f, v, h, cv = _good()
    f = [np.zeros((NJ, NI)) for _ in h]
    assert any("no tidal signal" in p for p in _check(f, v, h, cv))
    # Too few steps for the tidal check.
    assert _check(f[:5], v[:5], h[:5], cv[:5]) == []


def test_check_no_always_valid_cell():
    f, v, h, cv = _good()
    v = [np.full((NJ, NI), bool(i % 2)) for i in range(len(h))]  # every cell dry at some step
    cv = [np.ones((NJ, NI), dtype=bool) for _ in h]
    assert any("every step" in p for p in _check(f, v, h, cv, cfg={"min_wet_fraction": 0.0}))


def test_check_hours():
    f, v, h, cv = _good()
    assert any("strictly increasing" in p for p in _check(f, v, [0, 1, 1, 3, 4, 5, 6, 7], cv,
                                                          chours=[0, 1, 1, 3, 4, 5, 6, 7]))
    assert any("without currents" in p for p in _check(f, v, h, cv, chours=h[:-1]))
    assert _check([], [], [], [], chours=[]) == ["no water-level steps"]


def _mat():
    # 3 targets from 3 sources: t0 = (s0 + s1) / 2, t1 = s2 alone (nearest
    # fallback, weight 1), t2 = 0.4 s0 + 0.6 s1 + explicit zero weight on s2.
    return csr_matrix(np.array([[0.5, 0.5, 0.0],
                                [0.0, 0.0, 1.0],
                                [0.4, 0.6, 0.0]]))


def test_regrid_all_wet_equals_matmul():
    mat, vals = _mat(), np.array([1.0, 2.0, 3.0])
    out, ok = wl.regrid_wet(mat, np.ones(3, bool), vals, np.ones(3, bool))
    assert ok.all()
    np.testing.assert_allclose(out, mat @ vals)


def test_regrid_one_wet_low_weight_is_missing():
    mat, vals = _mat(), np.array([1.0, 2.0, 3.0])
    wet = np.array([True, False, True])
    out, ok = wl.regrid_wet(mat, np.ones(3, bool), vals, wet)
    assert ok.tolist() == [True, True, False]  # t0 has weight 0.5, t2 only 0.4
    assert out[0] == pytest.approx(1.0)  # mean of the wet contributor only
    assert np.isnan(out[2])


def test_regrid_nan_in_dry_cell_does_not_spread():
    mat = _mat()
    vals = np.array([1.0, np.nan, 3.0])
    wet = np.array([True, False, True])
    out, ok = wl.regrid_wet(mat, np.ones(3, bool), vals, wet)
    assert np.isfinite(out[ok]).all()
    # t1 reaches only s2, and t2's explicit zero weight on s2 must not matter.
    assert out[1] == 3.0


def test_regrid_nearest_fallback_dry_is_missing():
    out, ok = wl.regrid_wet(_mat(), np.ones(3, bool), np.array([1.0, 2.0, np.nan]),
                            np.array([True, True, False]))
    assert not ok[1] and np.isnan(out[1])


def test_regrid_target_invalid_is_missing():
    out, ok = wl.regrid_wet(_mat(), np.array([True, False, True]), np.array([1.0, 2.0, 3.0]),
                            np.ones(3, bool))
    assert ok.tolist() == [True, False, True]
    assert np.isnan(out[1])


# ---- mask_above_local ----

def _flat(n=30, level=0.0):
    z = np.full((n, n), level)
    return z, np.ones((n, n), dtype=bool)


def test_above_local_removes_raised_block():
    z, ok = _flat()
    z[10:13, 10:13] = 1.0  # 3x3 block, 1 m up
    out, removed = wl.mask_above_local(z, ok)
    assert removed == 9 and not out[10:13, 10:13].any()
    assert out.sum() == ok.sum() - 9


def test_above_local_keeps_sloping_tide():
    jj, ii = np.meshgrid(np.arange(30), np.arange(30), indexing="ij")
    z = 0.02 * ii + 0.01 * jj  # 2 cm per cell: the median of a window stays within ~0.15 m
    ok = np.ones_like(z, dtype=bool)
    out, removed = wl.mask_above_local(z, ok)
    assert removed == 0 and out.all()


def test_above_local_keeps_channels_below_surroundings():
    z, ok = _flat()
    z[10:13, :] = -2.0  # deep channel: low outliers are not spikes
    out, removed = wl.mask_above_local(z, ok)
    assert removed == 0 and out.all()


def test_above_local_nan_and_invalid_never_enter_or_become_valid():
    z, ok = _flat()
    z[5:9, 5:9] = np.nan
    ok[5:9, 5:9] = False
    z[20, 20] = 5.0
    ok[20, 21] = False
    z[20, 21] = 50.0  # invalid but finite: must not pull the median up
    z[0, 0] = 99.0
    ok[0, 0] = False  # invalid spike stays invalid
    out, removed = wl.mask_above_local(z, ok)
    assert not out[5:9, 5:9].any() and not out[20, 21] and not out[0, 0]
    assert not out[20, 20] and removed == 1
    assert not (out & ~ok).any()
    # inputs untouched
    assert ok.sum() == 900 - 16 - 2


def test_above_local_median_ignores_the_cell_itself():
    # With the cell included a 2-cell neighbourhood would be dragged up.
    z = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    out, removed = wl.mask_above_local(z, np.ones((3, 3), bool), window=3, min_neighbours=3)
    assert removed == 1 and not out[1, 1]


def test_above_local_too_few_neighbours_is_kept():
    z, ok = _flat()
    ok[:] = False
    ok[10, 10] = ok[10, 11] = True  # an isolated pair
    z[10, 11] = 3.0
    out, removed = wl.mask_above_local(z, ok)
    assert removed == 0 and out[10, 10] and out[10, 11]
    # but with enough neighbours the same height is removed
    out2, removed2 = wl.mask_above_local(z, ok, min_neighbours=1)
    assert removed2 == 1 and not out2[10, 11]


def test_above_local_flat_next_to_channel():
    # Real shape: a narrow flat 1 m above the water of the channels on both sides.
    z = np.zeros((30, 30))
    z[:, 12:16] = 1.0
    ok = np.ones_like(z, dtype=bool)
    out, removed = wl.mask_above_local(z, ok)
    assert not out[15, 12:16].any() and removed == 30 * 4
    assert out[:, :12].all() and out[:, 16:].all()


def test_above_local_window_validated():
    z, ok = _flat(5)
    with pytest.raises(ValueError):
        wl.mask_above_local(z, ok, window=4)


def test_above_local_wide_patch_needs_repeated_passes():
    z, ok = _flat(40)
    z[10:18, 10:18] = 1.0  # 8x8 raised plateau: its own cells hold the median up
    one, n1 = wl.mask_above_local(z, ok)
    assert 0 < n1 < 64 and one[13, 13]
    many, n = wl.mask_above_local(z, ok, max_passes=20)
    assert n == 64 and many.sum() == ok.sum() - 64
    # a plateau far wider than the window is the local level: no evidence
    z[:, :] = 0.0
    z[5:35, 5:35] = 1.0
    assert wl.mask_above_local(z, ok, max_passes=20)[1] < 30 * 30
    # a level field stops after the first pass without change
    assert wl.mask_above_local(*_flat(), max_passes=5)[1] == 0


def test_above_local_max_passes_validated():
    z, ok = _flat(5)
    with pytest.raises(ValueError):
        wl.mask_above_local(z, ok, max_passes=0)


def test_above_local_self_exclusion_window3():
    z = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])  # centre 1, 4 nbrs 0, 4 nbrs 1
    out, n = wl.mask_above_local(z, np.ones((3, 3), bool), window=3, max_above_m=0.4, min_neighbours=8)
    # median of the 8 neighbours is 0.5; the centre (1.0) is 0.5 above: removed.
    # With the centre included the median would be 1.0 (kept).
    assert not out[1, 1]
    # no other cell is high enough above its (edge) neighbourhood
    assert out.sum() == 8 and n == 1


def _brute(field, valid, window, max_above, min_nb, passes):
    h = window // 2
    valid = valid & np.isfinite(field)
    for _ in range(passes):
        new = valid.copy()
        for r in range(field.shape[0]):
            for c in range(field.shape[1]):
                if not valid[r, c]:
                    continue
                vals = [field[rr, cc] for rr in range(max(r - h, 0), min(r + h + 1, field.shape[0]))
                        for cc in range(max(c - h, 0), min(c + h + 1, field.shape[1]))
                        if (rr, cc) != (r, c) and valid[rr, cc]]
                if len(vals) >= min_nb and field[r, c] - np.median(vals) > max_above:
                    new[r, c] = False
        if (new == valid).all():
            break
        valid = new
    return valid


@pytest.mark.parametrize("passes", [1, 4])
def test_above_local_matches_brute_force_across_chunks(passes):
    rng = np.random.default_rng(3)
    z = rng.normal(0, 0.3, (100, 20)) + 0.01 * np.arange(20)
    z[rng.random(z.shape) < 0.04] += 1.5  # spikes, incl. near the 32-row chunk edges
    z[31:34, 5:9] += 1.2
    z[63:65, 10:14] += 1.2
    ok = rng.random(z.shape) > 0.1
    z[~ok] = np.where(rng.random((~ok).sum()) < 0.5, np.nan, 9.0)  # NaN and invalid-but-finite
    got, n = wl.mask_above_local(z, ok, window=7, max_above_m=0.5, min_neighbours=4, max_passes=passes)
    exp = _brute(z, ok, 7, 0.5, 4, passes)
    np.testing.assert_array_equal(got, exp)
    assert n == int((ok & np.isfinite(z)).sum() - exp.sum()) and n > 0


def test_above_local_threshold_is_strict():
    z = np.zeros((7, 7))
    z[3, 3] = 0.5
    ok = np.ones((7, 7), bool)
    assert wl.mask_above_local(z, ok, max_above_m=0.5, min_neighbours=1)[1] == 0
    z[3, 3] = 0.5001
    assert wl.mask_above_local(z, ok, max_above_m=0.5, min_neighbours=1)[1] == 1
