# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""The refactored encode_grib2 must be byte-identical to the frozen
pre-refactor reference, whatever the installed eccodes version."""

import numpy as np
import pytest

import _reference_grib2_writer as ref
import grib2_writer as new

NI, NJ, HOURS = 7, 5, [0, 1, 2, 3]


def _inputs(dtype, full_masked_hour, differing_valids):
    rng = np.random.default_rng(99)
    shape = (len(HOURS), NJ, NI)
    u = rng.normal(0.0, 0.6, shape).astype(dtype)
    v = rng.normal(0.0, 0.6, shape).astype(dtype)
    vu = np.ones(shape, dtype=bool)
    vv = np.ones(shape, dtype=bool)
    vu[:, 0, :2] = False
    vv[:, 0, :2] = False
    if differing_valids:
        vv[1, 2, 5] = False
        vu[2, 3, 3] = False
    if full_masked_hour:
        vu[2] = False
        vv[2] = False
    return u, v, vu, vv


@pytest.mark.parametrize("bits", [None, 12])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("full_masked_hour", [False, True])
@pytest.mark.parametrize("differing_valids", [False, True])
def test_matches_reference(tmp_path, bits, dtype, full_masked_hour, differing_valids):
    u, v, vu, vv = _inputs(dtype, full_masked_hour, differing_valids)
    args = (50.0, 2.0, 0.25, 0.5, NI, NJ, u, v, vu, vv, HOURS, 20260101, 600)
    a, b = str(tmp_path / "ref.grb2"), str(tmp_path / "new.grb2")
    ref.encode_grib2(*args, a, bits_per_value=bits)
    new.encode_grib2(*args, b, bits_per_value=bits)
    assert open(a, "rb").read() == open(b, "rb").read()
