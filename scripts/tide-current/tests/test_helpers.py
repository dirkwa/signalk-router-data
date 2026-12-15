# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Tests for the pure helpers in grib2_writer."""

import numpy as np
import pytest

from grib2_writer import check_uniform, pool_weighted


def test_check_uniform_accepts_uniform_axis():
    check_uniform(np.arange(10) * 0.25 + 3.0, 0.25, "lon", "test")


def test_check_uniform_accepts_tiny_jitter():
    axis = np.arange(10) * 0.25
    axis[4] += 0.001  # well within 3 % of the increment
    check_uniform(axis, 0.25, "lon", "test")


def test_check_uniform_rejects_non_uniform_axis():
    axis = np.array([0.0, 0.25, 0.5, 0.9, 1.15])
    with pytest.raises(ValueError, match="not uniform"):
        check_uniform(axis, 0.25, "lat", "region-x")


def test_check_uniform_short_axis_is_noop():
    check_uniform(np.array([1.0]), 0.25, "lat", "test")


def test_pool_weighted_wet_aware_mean():
    arr = np.array([[1.0, 3.0, 10.0, 10.0],
                    [5.0, 100.0, 10.0, 10.0]])
    valid = np.array([[True, True, True, True],
                      [True, False, True, True]])
    mean, count = pool_weighted(arr, valid, 2)
    assert mean.shape == count.shape == (1, 2)
    assert count.tolist() == [[3, 4]]
    assert mean[0, 0] == pytest.approx(3.0)  # (1+3+5)/3, dry 100 ignored
    assert mean[0, 1] == pytest.approx(10.0)


def test_pool_weighted_nan_when_no_wet():
    arr = np.full((2, 4), 7.0)
    valid = np.zeros((2, 4), dtype=bool)
    valid[:, 2:] = True
    mean, count = pool_weighted(arr, valid, 2)
    assert count.tolist() == [[0, 4]]
    assert np.isnan(mean[0, 0])
    assert mean[0, 1] == pytest.approx(7.0)


def test_pool_weighted_truncates_to_whole_blocks():
    arr = np.ones((5, 5))
    mean, count = pool_weighted(arr, np.ones((5, 5), dtype=bool), 2)
    assert mean.shape == (2, 2)
