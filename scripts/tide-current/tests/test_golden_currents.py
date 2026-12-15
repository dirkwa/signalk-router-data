# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Golden test: the u/v currents GRIB2 bytes produced by encode_grib2 must not
change when grib2_writer is refactored."""

import hashlib

import eccodes
import numpy as np
import pytest

from grib2_writer import encode_grib2

# sha256 recorded from the writer before the scalar refactor, with eccodeslib
# 2.47.3.x. Packed bytes can differ between eccodes versions, so these only run
# on 2.47.*; test_reference_equivalence.py covers other versions.
GOLDEN_DEFAULT = "442b09bfefef139f47e343728d43a3bade2ca85f46ac4d0f8e9766184dc1a9a4"
GOLDEN_12BIT = "997181d18cb91e717ac28284a5f0bd668d91f7cbb8a4e495df7ef4de7569379c"

NI, NJ, HOURS = 7, 5, [0, 1, 2, 3]


def _synthetic():
    rng = np.random.default_rng(12345)
    shape = (len(HOURS), NJ, NI)
    u = rng.normal(0.0, 0.6, shape)
    v = rng.normal(0.0, 0.6, shape)
    valid_u = np.ones(shape, dtype=bool)
    valid_v = np.ones(shape, dtype=bool)
    valid_u[:, 0, :2] = False  # land corner
    valid_v[:, 0, :2] = False
    valid_u[2, 3, 3] = False  # one hour-specific hole
    valid_v[1, 2, 5] = False
    return u, v, valid_u, valid_v


def _encode(tmp_path, bits):
    u, v, vu, vv = _synthetic()
    path = str(tmp_path / "golden.grb2")
    encode_grib2(50.0, 2.0, 0.25, 0.5, NI, NJ, u, v, vu, vv, HOURS, 20260101, 600, path,
                 bits_per_value=bits)
    with open(path, "rb") as f:
        return f.read()


needs_247 = pytest.mark.skipif(
    not eccodes.codes_get_api_version().startswith("2.47."),
    reason="golden sha256 hashes were recorded with eccodes 2.47.x; packed bytes may differ in other versions",
)


@needs_247
def test_golden_default_bits(tmp_path):
    assert hashlib.sha256(_encode(tmp_path, None)).hexdigest() == GOLDEN_DEFAULT


@needs_247
def test_golden_12_bits(tmp_path):
    assert hashlib.sha256(_encode(tmp_path, 12)).hexdigest() == GOLDEN_12BIT


def test_output_is_byte_stable(tmp_path):
    assert _encode(tmp_path, None) == _encode(tmp_path, None)
