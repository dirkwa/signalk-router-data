# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Offline tests for the water level of the NWS, MED and BAL generators:
cmems_common.subset is replaced by a stand-in that writes synthetic NetCDF
files shaped like the CMEMS subsets (no network, no copernicusmarine)."""

import os
import numpy as np
import pytest
import xarray as xr

import cmems_common
import generate_bal_gribs
import generate_med_gribs
import generate_nws_gribs
from waterlevel import DATUM_TAGS, wl_filename

NT, NJ, NI = 12, 4, 5
GENS = {"nws": (generate_nws_gribs, "zos"), "med": (generate_med_gribs, "zos"),
        "bal": (generate_bal_gribs, "sla")}
gens = pytest.mark.parametrize("key", list(GENS))


def _region(gen):
    first = next(iter(gen.REGIONS.values()))
    region = {"name": "t", "forecast_hours": NT - 1, "vertical_datum": "model_native",
              "bounds": {"min_lat": 43.0, "max_lat": 43.3, "min_lon": -9.0, "max_lon": -8.6}}
    if "min_tidal_std_m" in first:  # the real region's threshold, as configured
        region["min_tidal_std_m"] = first["min_tidal_std_m"]
    if "clip_wl_to_currents" in first:
        region["clip_wl_to_currents"] = first["clip_wl_to_currents"]
    return region


def _dataset(variables, depth=None, desc_lat=True, tide=True, amp=0.5):
    lat = 43.0 + 0.1 * np.arange(NJ)
    lon = -9.0 + 0.1 * np.arange(NI)
    if desc_lat:
        lat = lat[::-1]
    times = np.datetime64("2026-12-15T06:00", "ns") + np.arange(NT) * np.timedelta64(1, "h")
    rng = np.random.default_rng(3)
    land = np.zeros((NJ, NI), dtype=bool)
    land[0, 1] = land[2, 3] = True
    dims = ["time", "latitude", "longitude"]
    shape = [NT, NJ, NI]
    if depth is not None:
        dims.insert(1, "depth")
        shape.insert(1, depth)
    data = {}
    lead = np.arange(NT).reshape([NT] + [1] * (len(shape) - 1))
    for name in variables:
        a = rng.normal(size=shape)
        if name in ("zos", "sla"):
            # A tide of ~0.5 m amplitude by default, so any threshold in the sources passes.
            a = amp * np.sin(lead / 2.0) * np.ones(shape) if tide else np.zeros(shape)
        a[..., land] = np.nan
        data[name] = (tuple(dims), a)
    coords = {"time": times, "latitude": lat, "longitude": lon}
    if depth is not None:
        coords["depth"] = 0.5 + np.arange(depth)
    return xr.Dataset(data, coords=coords)


class FakeSubset:
    """Writes a synthetic subset per request. Records the requests."""

    def __init__(self, wl_var, *, wl_fails=False, wl_depth=None, cur_depth=None, tide=True,
                 wl_skip_first=0, amp=0.5):
        self.wl_var, self.wl_fails, self.wl_depth, self.cur_depth, self.tide = (
            wl_var, wl_fails, wl_depth, cur_depth, tide)
        self.amp = amp
        self.wl_skip_first = wl_skip_first  # water-level dataset starts this many steps late
        self.calls = []

    def __call__(self, label, *, dataset_id, variables, bounds, start, end, nc_path, **extra):
        self.calls.append({"dataset_id": dataset_id, "variables": list(variables), **extra})
        if variables == [self.wl_var]:
            if self.wl_fails:
                raise RuntimeError("ssh dataset unavailable")
            ds = _dataset(variables, depth=self.wl_depth, tide=self.tide, amp=self.amp)
            ds = ds.isel(time=slice(self.wl_skip_first, None))
        else:
            ds = _dataset(variables, depth=self.cur_depth)
        ds.to_netcdf(nc_path)
        return nc_path


def _setup(monkeypatch, key, fake):
    gen, _ = GENS[key]
    monkeypatch.setattr(cmems_common, "subset", fake)
    region = _region(gen)
    monkeypatch.setattr(gen, "REGIONS", {"t": region})
    return gen, region


def _currents_depth(key):
    return 1 if key == "bal" else None


@gens
def test_writes_both_files(monkeypatch, tmp_path, key):
    gen, region = _setup(monkeypatch, key, FakeSubset(GENS[key][1], cur_depth=_currents_depth(key)))
    path, wl_ok = gen.process_region("t", region, str(tmp_path))
    assert wl_ok and path == str(tmp_path / "t_currents.grb2")
    assert (tmp_path / wl_filename("t", region["vertical_datum"])).exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t_currents.grb2", "t_wl_native.grb2"]


@gens
def test_late_waterlevel_keeps_currents_reference_time(monkeypatch, tmp_path, key):
    """A water-level dataset starting one step late (11 of 12 steps): hours
    stay counted from the currents' reference time, not the first wl step."""
    import eccodes

    def header(path):
        hours, dates = [], set()
        with open(path, "rb") as f:
            while (h := eccodes.codes_grib_new_from_file(f)) is not None:
                hours.append(eccodes.codes_get(h, "forecastTime"))
                dates.add((eccodes.codes_get(h, "dataDate"), eccodes.codes_get(h, "dataTime")))
                eccodes.codes_release(h)
        return hours, dates

    fake = FakeSubset(GENS[key][1], cur_depth=_currents_depth(key), wl_skip_first=1)
    gen, region = _setup(monkeypatch, key, fake)
    path, wl_ok = gen.process_region("t", region, str(tmp_path))
    assert wl_ok
    cur_hours, cur_dates = header(tmp_path / "t_currents.grb2")
    wl_hours, wl_dates = header(tmp_path / "t_wl_native.grb2")
    cur_hours = sorted(set(cur_hours))  # u and v share each hour
    assert cur_hours == list(range(12)) and wl_hours == list(range(1, 12))
    assert wl_dates == cur_dates


@gens
def test_waterlevel_request_failure_keeps_currents(monkeypatch, tmp_path, key):
    fake = FakeSubset(GENS[key][1], wl_fails=True, cur_depth=_currents_depth(key))
    gen, region = _setup(monkeypatch, key, fake)
    path, wl_ok = gen.process_region("t", region, str(tmp_path))
    assert path == str(tmp_path / "t_currents.grb2") and wl_ok is False
    assert not (tmp_path / "t_wl_native.grb2").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["t_currents.grb2"]  # temp files cleaned up


@gens
def test_currents_bytes_identical_with_and_without_waterlevel(monkeypatch, tmp_path, key):
    gen, region = _setup(monkeypatch, key, FakeSubset(GENS[key][1], cur_depth=_currents_depth(key)))
    a, b = tmp_path / "wl", tmp_path / "no_wl"
    a.mkdir(), b.mkdir()
    gen.process_region("t", region, str(a))
    path, wl_ok = gen.process_region("t", region, str(b), waterlevel=False)
    assert wl_ok is True
    assert (a / "t_currents.grb2").read_bytes() == (b / "t_currents.grb2").read_bytes()
    assert not (b / "t_wl_native.grb2").exists()


@gens
def test_no_waterlevel_does_not_request_it(monkeypatch, tmp_path, key):
    fake = FakeSubset(GENS[key][1], cur_depth=_currents_depth(key))
    gen, region = _setup(monkeypatch, key, fake)
    gen.process_region("t", region, str(tmp_path), waterlevel=False)
    assert [c["variables"] for c in fake.calls] == [["uo", "vo"]]


@gens
def test_main_exit_codes(monkeypatch, tmp_path, key):
    wl_var = GENS[key][1]
    for tide, fails, code in ((True, False, 0), (False, False, 2), (True, True, 2)):
        out = tmp_path / f"{tide}{fails}"
        gen, _ = _setup(monkeypatch, key, FakeSubset(wl_var, wl_fails=fails, tide=tide,
                                                     cur_depth=_currents_depth(key)))
        monkeypatch.setattr("sys.argv", ["g", "--output-dir", str(out)])
        try:
            gen.main()
            got = 0
        except SystemExit as e:
            got = e.code
        assert got == code
        assert (out / "t_currents.grb2").exists()  # currents written in every case


@gens
def test_main_no_waterlevel_flag(monkeypatch, tmp_path, key):
    fake = FakeSubset(GENS[key][1], tide=False, cur_depth=_currents_depth(key))
    gen, _ = _setup(monkeypatch, key, fake)
    monkeypatch.setattr("sys.argv", ["g", "--output-dir", str(tmp_path), "--no-waterlevel"])
    gen.main()  # no exit: a flat water level is never looked at
    assert len(fake.calls) == 1


@gens
def test_steps_and_grid_follow_currents(monkeypatch, tmp_path, key):
    """Descending latitude in the files: both outputs end up on the same
    ascending grid and hours."""
    import eccodes

    def grid(path):
        with open(path, "rb") as f:
            h = eccodes.codes_grib_new_from_file(f)
            try:
                return (eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj"),
                        eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees"))
            finally:
                eccodes.codes_release(h)

    gen, region = _setup(monkeypatch, key, FakeSubset(GENS[key][1], cur_depth=_currents_depth(key)))
    gen.process_region("t", region, str(tmp_path))
    assert grid(tmp_path / "t_currents.grb2") == grid(tmp_path / "t_wl_native.grb2") == (NI, NJ, 43.0)


def test_bal_requests(monkeypatch, tmp_path):
    """Currents with depth bounds; sla its own request without them, on the
    same dataset."""
    fake = FakeSubset("sla", cur_depth=1)
    gen, region = _setup(monkeypatch, "bal", fake)
    gen.process_region("t", region, str(tmp_path))
    cur, wl = fake.calls
    assert cur["variables"] == ["uo", "vo"] and cur["maximum_depth"] == 1.0
    assert wl["variables"] == ["sla"] and "minimum_depth" not in wl and "maximum_depth" not in wl
    assert cur["dataset_id"] == wl["dataset_id"] == generate_bal_gribs.DATASET_ID


@pytest.mark.parametrize("wl_depth,ok", [(None, True), (1, True), (2, False)])
def test_bal_sla_depth_dimension(monkeypatch, tmp_path, wl_depth, ok):
    gen, region = _setup(monkeypatch, "bal", FakeSubset("sla", cur_depth=1, wl_depth=wl_depth))
    path, wl_ok = gen.process_region("t", region, str(tmp_path))
    assert path and wl_ok is ok
    assert (tmp_path / "t_wl_native.grb2").exists() is ok


def test_nws_med_requests(monkeypatch, tmp_path):
    for key, mod in (("nws", generate_nws_gribs), ("med", generate_med_gribs)):
        fake = FakeSubset("zos")
        gen, region = _setup(monkeypatch, key, fake)
        gen.process_region("t", region, str(tmp_path))
        cur, wl = fake.calls
        assert cur["dataset_id"] == mod.DATASET_ID and wl["dataset_id"] == mod.WL_DATASET_ID
        assert wl["dataset_id"] != cur["dataset_id"] and "ssh" in wl["dataset_id"]
        assert wl["variables"] == ["zos"]


@pytest.mark.parametrize("gen", [generate_nws_gribs, generate_med_gribs, generate_bal_gribs])
def test_every_region_has_a_known_datum(gen):
    for rid, r in gen.REGIONS.items():
        assert r["vertical_datum"] in DATUM_TAGS
        assert wl_filename(rid, r["vertical_datum"]) == f"{rid}_wl_native.grb2"


def test_tidal_thresholds_are_lowered():
    assert all(r["min_tidal_std_m"] == 0.005 for r in generate_med_gribs.REGIONS.values())
    assert all(r["min_tidal_std_m"] == 0.001 for r in generate_bal_gribs.REGIONS.values())
    assert all("min_tidal_std_m" not in r for r in generate_nws_gribs.REGIONS.values())


def test_bal_unknown_region_fails_run(monkeypatch, tmp_path):
    """Unlike NWS/MED, an unknown --regions id fails a BAL run (exit 2)."""
    gen, _ = _setup(monkeypatch, "bal", FakeSubset("sla", cur_depth=1))
    monkeypatch.setattr("sys.argv", ["g", "--output-dir", str(tmp_path), "--regions", "t,bogus"])
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert (tmp_path / "t_currents.grb2").exists()


@gens
def test_waterlevel_request_uses_two_attempts(monkeypatch, tmp_path, key):
    attempts = []
    fake = FakeSubset(GENS[key][1], cur_depth=_currents_depth(key))

    def spy(label, **kw):
        attempts.append(kw.get("attempts", 3))
        return fake(label, **kw)

    gen, region = _setup(monkeypatch, key, fake)
    monkeypatch.setattr(cmems_common, "subset", spy)
    gen.process_region("t", region, str(tmp_path))
    assert attempts == [3, 2]  # currents unchanged, water level two attempts


@pytest.mark.parametrize("key", ["med", "bal"])
def test_small_signal_passes_real_thresholds(monkeypatch, tmp_path, key):
    """A ~2 cm signal (the size of a Baltic surge or a Mediterranean tide)
    passes the region's own min_tidal_std_m, and would fail the 0.05 default."""
    amp = 0.03
    fake = FakeSubset(GENS[key][1], cur_depth=_currents_depth(key), amp=amp)
    gen, region = _setup(monkeypatch, key, fake)
    z = _dataset([GENS[key][1]], amp=amp)[GENS[key][1]].values
    std = np.median(np.std(z, axis=0)[np.isfinite(z[0])])
    assert 0.01 < std < 0.05
    assert region["min_tidal_std_m"] < std
    path, wl_ok = gen.process_region("t", region, str(tmp_path))
    assert wl_ok and (tmp_path / "t_wl_native.grb2").exists()
    # The same data fails at the default threshold.
    region = {k: v for k, v in region.items() if k != "min_tidal_std_m"}
    (tmp_path / "default").mkdir()
    path, wl_ok = gen.process_region("t", region, str(tmp_path / "default"))
    assert wl_ok is False


@gens
def test_cleanup_error_keeps_waterlevel_result(monkeypatch, tmp_path, key):
    """A failing removal of the temporary NetCDF is logged; the region keeps
    its currents and its water-level result."""
    gen, region = _setup(monkeypatch, key, FakeSubset(GENS[key][1], cur_depth=_currents_depth(key)))
    real_remove = os.remove

    def remove(path):
        if os.path.basename(path).endswith("_wl_raw.nc"):
            raise OSError("busy")
        real_remove(path)

    monkeypatch.setattr(cmems_common.os, "remove", remove)
    path, wl_ok = gen.process_region("t", region, str(tmp_path))
    assert path == str(tmp_path / "t_currents.grb2") and wl_ok


def test_only_nws_clips_waterlevel_to_currents():
    assert all(r["clip_wl_to_currents"] for r in generate_nws_gribs.REGIONS.values())
    for gen in (generate_med_gribs, generate_bal_gribs):
        assert not any(r.get("clip_wl_to_currents") for r in gen.REGIONS.values())
