# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Offline tests for cmems_common: attach_waterlevel on synthetic datasets and
the run_regions exit codes."""

import types

import numpy as np
import pytest
import xarray as xr

import cmems_common as cc

NJ, NI = 4, 5
T0 = np.datetime64("2026-12-15T06:00", "ns")


def _times(n, start=0):
    return T0 + (start + np.arange(n)) * np.timedelta64(1, "h")


def _cur(nt=8, desc_lat=False, desc_lon=False, lat_offset=0.0):
    lat = 43.0 + 0.1 * np.arange(NJ) + lat_offset
    lon = -9.0 + 0.1 * np.arange(NI)
    if desc_lat:
        lat = lat[::-1]
    if desc_lon:
        lon = lon[::-1]
    shape = (nt, NJ, NI)
    rng = np.random.default_rng(1)
    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {"uo": (dims, rng.normal(size=shape)), "vo": (dims, rng.normal(size=shape))},
        coords={"time": _times(nt), "latitude": lat, "longitude": lon})


def _wl(start=0, nt=8, desc_lat=False, desc_lon=False, lat_offset=0.0, var="zos"):
    """A water-level dataset on the same grid; value = lead hour from T0 + 100 * row index."""
    ds = _cur(nt, desc_lat, desc_lon, lat_offset)
    ds = ds.drop_vars(["uo", "vo"]).assign_coords(time=_times(nt, start))
    row = np.argsort(np.argsort(ds["latitude"].values))  # ascending rank of each file row
    z = (start + np.arange(nt))[:, None, None] + 100.0 * row[None, :, None] + np.zeros((nt, NJ, NI))
    ds[var] = (("time", "latitude", "longitude"), z)
    return ds


def _arrays(**kw):
    return cc.arrays_from_dataset(_cur(**kw), "t")


def test_arrays_return_axes_and_times():
    arr = _arrays(desc_lat=True)
    np.testing.assert_allclose(arr["lat"], 43.0 + 0.1 * np.arange(NJ))
    assert arr["times"][0] == T0 and len(arr["times"]) == 8
    assert arr["wl"] is None  # wl_var None: no water level from this dataset


def test_same_grid_same_steps():
    arr = _arrays()
    cc.attach_waterlevel(arr, _wl(), "t", "zos")
    assert arr["wl_hours"] == list(range(8))
    assert len(arr["wl"]) == 8 and all(m.all() for m in arr["wl_valid"])


@pytest.mark.parametrize("start,nt,hours", [
    (1, 12, list(range(1, 12))),   # starts one step late
    (-1, 12, list(range(0, 11))),  # starts one step early: hour -1 has no currents
    (0, 11, list(range(0, 11))),   # ends one step early
    (0, 13, list(range(12))),      # ends one step late
])
def test_one_step_lag_intersects_steps(start, nt, hours):
    arr = _arrays(nt=12)
    cc.attach_waterlevel(arr, _wl(start=start, nt=nt), "t", "zos")
    assert arr["wl_hours"] == hours
    # The value encodes the lead hour, so each field sits at its own hour.
    assert [int(w[0, 0]) for w in arr["wl"]] == hours


def test_hours_from_currents_reference_time():
    """A water-level dataset starting later does not shift the base time."""
    arr = _arrays(nt=12)
    cc.attach_waterlevel(arr, _wl(start=1, nt=12), "t", "zos")
    assert arr["wl_hours"][0] == 1 and (arr["bd"], arr["bt"]) == (20261215, 600)


def test_grid_offset_drops_waterlevel(capsys):
    arr = _arrays()
    cc.attach_waterlevel(arr, _wl(lat_offset=1e-3), "t", "zos")
    assert arr["wl"] is None and arr["wl_valid"] is None and arr["wl_hours"] is None
    assert "grid" in capsys.readouterr().err
    assert len(arr["u"]) == 8


def test_different_shape_drops_waterlevel():
    arr = _arrays()
    cc.attach_waterlevel(arr, _wl().isel(latitude=slice(0, 3)), "t", "zos")
    assert arr["wl"] is None


def test_descending_axes_in_both_flipped_consistently():
    arr = _arrays(desc_lat=True, desc_lon=True)
    cc.attach_waterlevel(arr, _wl(desc_lat=True, desc_lon=True), "t", "zos")
    assert arr["wl_hours"] == list(range(8))
    # Row index 0 is the southernmost row after flipping: value 100 * 0.
    assert arr["wl"][3][0, 0] == 3 and arr["wl"][3][NJ - 1, 0] == 3 + 100 * (NJ - 1)


def test_descending_only_in_waterlevel_dataset():
    arr = _arrays()
    cc.attach_waterlevel(arr, _wl(desc_lat=True), "t", "zos")
    assert arr["wl"][0][NJ - 1, 0] == 100 * (NJ - 1)


def test_too_few_common_steps(capsys):
    arr = _arrays(nt=10)
    cc.attach_waterlevel(arr, _wl(nt=8), "t", "zos")  # 8 of 10 = 80% < 90%
    assert arr["wl"] is None
    assert "8 of 10" in capsys.readouterr().err


def test_step_fraction_is_configurable():
    arr = _arrays(nt=10)
    cc.attach_waterlevel(arr, _wl(nt=8), "t", "zos", cfg={"min_wl_step_fraction": 0.8})
    assert len(arr["wl"]) == 8


def test_no_common_steps():
    arr = _arrays(nt=12)
    cc.attach_waterlevel(arr, _wl(start=100), "t", "zos")
    assert arr["wl"] is None


def test_missing_variable():
    arr = _arrays()
    cc.attach_waterlevel(arr, _wl(var="other"), "t", "zos")
    assert arr["wl"] is None


def test_unreadable_variable_keeps_currents(capsys):
    arr = _arrays(desc_lat=True)
    before = [u.copy() for u in arr["u"]]
    ds = _wl(desc_lat=True)
    ds["zos"] = (("time",), np.zeros(8))  # wrong shape: flipping a step fails
    cc.attach_waterlevel(arr, ds, "t", "zos")
    assert arr["wl"] is None and arr["wl_valid"] is None and arr["wl_hours"] is None
    assert "unreadable" in capsys.readouterr().err
    assert len(arr["u"]) == 8
    for a, b in zip(arr["u"], before):
        np.testing.assert_array_equal(a, b)


def test_float32_vs_float64_coordinates_same_grid():
    """Identical grid stored as float32 in one dataset: still the same grid."""
    def cur(dtype):
        ds = _cur()
        return ds.assign_coords(latitude=(55.0 + 0.0137 * np.arange(NJ)).astype(dtype),
                                longitude=(-9.3 + 0.0303 * np.arange(NI)).astype(dtype))
    ref = cur(np.float64)
    wl = cur(np.float32)
    wl = wl.drop_vars(["uo", "vo"])
    wl["zos"] = (("time", "latitude", "longitude"), np.ones((8, NJ, NI)))
    # The test is only meaningful if float32 rounding exceeds the old 1e-6 tolerance.
    assert np.abs(wl["latitude"].values.astype(np.float64) - ref["latitude"].values).max() > 1e-6
    arr = cc.arrays_from_dataset(ref, "t")
    cc.attach_waterlevel(arr, wl, "t", "zos")
    assert arr["wl"] is not None and len(arr["wl"]) == 8


def test_grid_mismatch_message_has_offsets(capsys):
    arr = _arrays()
    cc.attach_waterlevel(arr, _wl(lat_offset=1e-3), "t", "zos")
    assert "dlat" in capsys.readouterr().err


def test_duplicate_waterlevel_times_do_not_inflate_fraction():
    arr = _arrays(nt=10)
    ds = _wl(nt=10)
    # 5 distinct steps, each listed twice (10 entries): only 5 of 10 are real.
    ds = ds.isel(time=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    cc.attach_waterlevel(arr, ds, "t", "zos")
    assert arr["wl"] is None
    # Duplicates of a complete series do not repeat hours either.
    arr = _arrays(nt=10)
    ds = _wl(nt=10)
    ds = ds.isel(time=[0, 0] + list(range(1, 10)))
    cc.attach_waterlevel(arr, ds, "t", "zos")
    assert arr["wl_hours"] == list(range(10))


def test_transposed_variable_is_not_written_transposed():
    """On a square grid a (lon, lat) variable has the right shape; it must be
    read in (lat, lon) order."""
    n = 4
    lat = 43.0 + 0.1 * np.arange(n)
    lon = -9.0 + 0.1 * np.arange(n)
    times = _times(3)
    z = np.arange(n * n, dtype=float).reshape(n, n)  # value = 4 * lat_idx + lon_idx
    dims = ("time", "latitude", "longitude")
    cur = xr.Dataset({k: (dims, np.ones((3, n, n))) for k in ("uo", "vo")},
                     coords={"time": times, "latitude": lat, "longitude": lon})
    wl = xr.Dataset({"zos": (("time", "longitude", "latitude"), np.stack([z.T] * 3))},
                    coords={"time": times, "latitude": lat, "longitude": lon})
    arr = cc.arrays_from_dataset(cur, "t")
    cc.attach_waterlevel(arr, wl, "t", "zos")
    np.testing.assert_array_equal(arr["wl"][0], z)


def test_run_regions_prints_both_summaries(tmp_path, capsys):
    assert _run(tmp_path, {"a": (True, False), "b": (False, True), "c": (True, True)}) == 2
    err = capsys.readouterr().err
    assert "failed to generate: b" in err and "Water level failed for 1 region(s): a" in err


def _args(tmp_path, regions=None):
    return types.SimpleNamespace(output_dir=str(tmp_path), regions=regions,
                                 forecast_hours=None, no_waterlevel=False)


def _run(tmp_path, outcomes, regions=None, **kw):
    """outcomes: {rid: (writes currents file?, wl_ok) or Exception}."""
    reg = {rid: {"name": rid} for rid in outcomes}

    def process_region(rid, r, out_dir, forecast_hours, waterlevel=True):
        o = outcomes[rid]
        if isinstance(o, Exception):
            raise o
        writes, wl_ok = o
        if not writes:
            return None, True
        p = tmp_path / f"{rid}_currents.grb2"
        p.write_bytes(b"x")
        return str(p), wl_ok

    try:
        cc.run_regions(reg, process_region, _args(tmp_path, regions), **kw)
    except SystemExit as e:
        return e.code
    return 0


def test_run_regions_all_ok(tmp_path):
    assert _run(tmp_path, {"a": (True, True), "b": (True, True)}) == 0


def test_run_regions_nothing_written(tmp_path):
    assert _run(tmp_path, {"a": (False, True), "b": RuntimeError("boom")}) == 1


def test_run_regions_currents_failure(tmp_path):
    assert _run(tmp_path, {"a": (True, True), "b": RuntimeError("boom")}) == 2
    assert _run(tmp_path, {"a": (True, True), "b": (False, True)}) == 2


def test_run_regions_waterlevel_only(tmp_path):
    assert _run(tmp_path, {"a": (True, True), "b": (True, False)}) == 2


def test_run_regions_unknown_region(tmp_path):
    outcomes = {"a": (True, True)}
    assert _run(tmp_path, outcomes, regions="a,zzz") == 0
    assert _run(tmp_path, outcomes, regions="a,zzz", unknown_is_failure=True) == 2


def test_nan_coordinate_drops_waterlevel(capsys):
    """A NaN coordinate makes the difference NaN; it must fail the grid check."""
    arr = _arrays()
    ds = _wl()
    lat = ds["latitude"].values.copy()
    lat[0] = np.nan
    ds = ds.assign_coords(latitude=lat)
    cc.attach_waterlevel(arr, ds, "t", "zos")
    assert arr["wl"] is None
    assert "grid differs" in capsys.readouterr().err


def _wl_arrays(n_outside):
    """Currents and water level on the same grid; water level also valid on
    the first n_outside currents-land cells (row 0)."""
    arr = _arrays()
    for v in arr["valid"]:
        v[0, :] = False  # row 0 is land for the currents
    rng = np.random.default_rng(2)
    arr["wl"] = [np.sin(h / 2.0) + 0.01 * rng.normal(size=(NJ, NI)) for h in arr["hours"]]
    wl_valid = []
    for v in arr["valid"]:
        w = v.copy()
        w[0, :n_outside] = True
        wl_valid.append(w)
    arr["wl_valid"] = wl_valid
    return arr


def test_clip_to_currents_writes_clipped_mask(tmp_path, capsys):
    import eccodes
    arr = _wl_arrays(n_outside=1)  # 1 of 16 cells: 6%
    r = {"vertical_datum": "model_native", "clip_wl_to_currents": True}
    path = cc.write_waterlevel("t", r, arr, str(tmp_path))
    assert path is not None
    assert "clipped to the currents mask (up to 1 cells" in capsys.readouterr().err
    with open(path, "rb") as f:
        h = eccodes.codes_grib_new_from_file(f)
        vals = eccodes.codes_get_values(h).reshape(NJ, NI)
        miss = eccodes.codes_get(h, "missingValue")
        eccodes.codes_release(h)
    assert (vals[0] == miss).all() and (vals[1:] != miss).all()


def test_clip_refuses_large_mismatch(tmp_path, capsys):
    arr = _wl_arrays(n_outside=3)  # 3 of 18 cells: 17%
    r = {"vertical_datum": "model_native", "clip_wl_to_currents": True}
    assert cc.write_waterlevel("t", r, arr, str(tmp_path)) is None
    assert "outside the currents mask (more than 10%)" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_without_clip_outside_cells_fail(tmp_path, capsys):
    arr = _wl_arrays(n_outside=1)
    assert cc.write_waterlevel("t", {"vertical_datum": "model_native"}, arr, str(tmp_path)) is None
    assert "outside the currents mask" in capsys.readouterr().err
