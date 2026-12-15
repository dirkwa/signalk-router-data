# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Offline tests for generate_ibi_gribs.arrays_from_dataset on a synthetic
dataset shaped like the CMEMS IBI subset (descending latitude, NaN land)."""

import numpy as np
import pytest
import xarray as xr

import generate_ibi_gribs as gen

NT, NJ, NI = 3, 4, 5


def _dataset(with_zos=True, desc_lat=True, nt=NT, desc_lon=False):
    lat = np.array([43.0, 43.1, 43.2, 43.3])
    lon = np.array([-9.0, -8.9, -8.8, -8.7, -8.6])
    if desc_lat:
        lat = lat[::-1]
    if desc_lon:
        lon = lon[::-1]
    times = np.datetime64("2026-12-15T06:00", "ns") + np.arange(nt) * np.timedelta64(1, "h")
    rng = np.random.default_rng(3)
    shape = (nt, NJ, NI)
    u = rng.normal(size=shape)
    v = rng.normal(size=shape)
    z = rng.uniform(-1.5, 1.5, shape)
    land = np.zeros((NJ, NI), dtype=bool)
    land[0, 1] = land[2, 3] = True  # in file order (descending latitude)
    for a in (u, v, z):
        a[:, land] = np.nan
    data = {"uo": (("time", "latitude", "longitude"), u), "vo": (("time", "latitude", "longitude"), v)}
    if with_zos:
        data["zos"] = (("time", "latitude", "longitude"), z)
    ds = xr.Dataset(data, coords={"time": times, "latitude": lat, "longitude": lon})
    return ds, land, z


def test_flips_and_metadata():
    ds, land, z = _dataset()
    arr = gen.arrays_from_dataset(ds, "t")
    assert arr["lat0"] == pytest.approx(43.0) and arr["inc_lat"] == pytest.approx(0.1)
    assert arr["lon0"] == pytest.approx(-9.0) and arr["inc_lon"] == pytest.approx(0.1)
    assert (arr["ni"], arr["nj"]) == (NI, NJ)
    assert arr["hours"] == [0, 1, 2]
    assert (arr["bd"], arr["bt"]) == (20261215, 600)
    # Latitude was descending, so every field is flipped to south -> north.
    np.testing.assert_array_equal(arr["u"][1], ds["uo"].values[1][::-1])
    np.testing.assert_array_equal(arr["wl"][1], z[1][::-1])
    np.testing.assert_array_equal(arr["valid"][0], ~land[::-1])


def test_wl_valid_is_land_mask():
    ds, land, _ = _dataset()
    arr = gen.arrays_from_dataset(ds, "t")
    for m in arr["wl_valid"]:
        np.testing.assert_array_equal(m, ~land[::-1])
    assert all(np.isfinite(w[m]).all() for w, m in zip(arr["wl"], arr["wl_valid"]))


def test_no_zos():
    ds, _, _ = _dataset(with_zos=False)
    arr = gen.arrays_from_dataset(ds, "t")
    assert arr["wl"] is None and arr["wl_valid"] is None
    assert len(arr["u"]) == NT


def test_already_ascending_not_flipped():
    ds, land, _ = _dataset(desc_lat=False)
    arr = gen.arrays_from_dataset(ds, "t")
    np.testing.assert_array_equal(arr["valid"][0], ~land)


def test_flip_lon():
    ds, land, z = _dataset(desc_lat=False, desc_lon=True)
    arr = gen.arrays_from_dataset(ds, "t")
    assert arr["lon0"] == pytest.approx(-9.0) and arr["inc_lon"] == pytest.approx(0.1)
    np.testing.assert_array_equal(arr["wl"][1], z[1][:, ::-1])
    np.testing.assert_array_equal(arr["u"][2], ds["uo"].values[2][:, ::-1])
    np.testing.assert_array_equal(arr["wl_valid"][0], ~land[:, ::-1])


def test_empty_time_axis():
    ds, _, _ = _dataset()
    assert gen.arrays_from_dataset(ds.isel(time=slice(0, 0)), "t") is None


def _fake_download(zos_fn):
    """A download() stand-in that writes a synthetic 8-hour subset."""
    def download(rid, r, out_dir, forecast_hours, waterlevel=True):
        ds, _, _ = _dataset(nt=8)
        ds["zos"] = ds["zos"] * 0 + xr.DataArray(zos_fn(8), dims="time")
        path = f"{out_dir}/_{rid}_raw.nc"
        ds.to_netcdf(path)
        return path
    return download


def _run(monkeypatch, tmp_path, zos_fn):
    region = {"name": "t", "forecast_hours": 8, "vertical_datum": "model_native"}
    monkeypatch.setattr(gen, "REGIONS", {"t": region})
    monkeypatch.setattr(gen, "download", _fake_download(zos_fn))
    monkeypatch.setattr("sys.argv", ["g", "--output-dir", str(tmp_path)])
    try:
        gen.main()
    except SystemExit as e:
        return e.code
    return 0


def test_main_writes_both_files(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, lambda n: np.sin(np.arange(n))) == 0
    assert (tmp_path / "t_currents.grb2").exists()
    assert (tmp_path / "t_wl_native.grb2").exists()


def test_main_failed_waterlevel_keeps_currents_and_exits_2(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, lambda n: np.zeros(n)) == 2  # no tidal signal
    assert (tmp_path / "t_currents.grb2").exists()
    assert not (tmp_path / "t_wl_native.grb2").exists()


def test_unreadable_zos_keeps_currents():
    """A zos that cannot be read (here: wrong shape) only drops water level."""
    ds, _, _ = _dataset()
    ds["zos"] = (("time",), np.zeros(NT))
    arr = gen.arrays_from_dataset(ds, "t")
    assert arr["wl"] is None and arr["wl_valid"] is None
    assert len(arr["u"]) == NT and len(arr["hours"]) == NT


def test_zos_request_failure_falls_back_to_currents(monkeypatch, tmp_path):
    """If the uo,vo,zos request fails, the region retries with uo,vo only:
    currents are written, water level fails (exit 2)."""
    import sys
    import types

    import grib2_writer

    calls = []

    def subset(variables, output_filename, output_directory, **_):
        calls.append(list(variables))
        if "zos" in variables:
            raise RuntimeError("variable zos not available")
        ds, _, _ = _dataset(with_zos=False, nt=8)
        ds.to_netcdf(f"{output_directory}/{output_filename}")

    monkeypatch.setitem(sys.modules, "copernicusmarine", types.SimpleNamespace(subset=subset))
    monkeypatch.setattr(grib2_writer.time, "sleep", lambda s: None)
    region = {"name": "t", "forecast_hours": 8, "vertical_datum": "model_native",
              "bounds": {"min_lat": 43.0, "max_lat": 43.3, "min_lon": -9.0, "max_lon": -8.6}}
    monkeypatch.setattr(gen, "REGIONS", {"t": region})
    monkeypatch.setattr("sys.argv", ["g", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert calls[-1] == ["uo", "vo"] and all("zos" in c for c in calls[:-1])
    assert (tmp_path / "t_currents.grb2").exists()
    assert not (tmp_path / "t_wl_native.grb2").exists()
