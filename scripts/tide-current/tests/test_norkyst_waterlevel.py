# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Offline tests for the NorKyst water-level path (zeta) on a small synthetic
polar-stereographic-like grid served by a fake dataset."""

import copy
import sys
import warnings
from datetime import datetime, timezone

import eccodes as ec
import numpy as np
import pytest

import generate_norkyst_gribs as gen
import grib2_writer as gw
import norkyst
import waterlevel as wl

NT, NY, NX = 20, 12, 16
RUN = datetime(2026, 12, 15, tzinfo=timezone.utc)
REF = (RUN - gen.EPOCH).total_seconds()
RID = "t"
REGION = {
    "name": "t", "bounds": {"min_lat": 60.02, "max_lat": 60.09, "min_lon": 5.02, "max_lon": 5.14},
    "target_res_lat_deg": 0.01, "target_res_lon_deg": 0.01, "bits_per_value": 12,
    "vertical_datum": "model_native", "min_tidal_std_m": 0.05,
    "forecast_hours": NT - 1,
}


class Var:
    def __init__(self, data, ds=None, name="", units=None):
        self.data, self.ds, self.name = data, ds, name
        if units:
            self.units = units

    def __getitem__(self, idx):
        if self.name == "zeta" and self.ds is not None:
            self.ds.zeta_reads += 1
            if self.ds.zeta_error:
                raise OSError("DAP server error")
        return self.data[idx]


class FakeDs:
    def __init__(self, zeta_fn=None, wet=None):
        rr, cc = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")
        self.lat = 60.0 + 0.01 * rr
        self.lon = 5.0 + 0.01 * cc
        land = np.zeros((NY, NX), dtype=bool)
        land[:, 0] = True
        land[0, :] = True
        if wet is not None:
            land = ~wet
        self.land = land
        self.zeta_reads, self.zeta_error = 0, False
        rng = np.random.default_rng(3)
        m4 = np.broadcast_to(land, (NT, 1, NY, NX)).copy()
        u = np.ma.array(rng.normal(size=(NT, 1, NY, NX)), mask=m4)
        v = np.ma.array(rng.normal(size=(NT, 1, NY, NX)), mask=m4.copy())
        t = np.arange(NT)[:, None, None]
        zeta = 0.5 * np.sin(t / 2.0) + 0.1 * (self.lon - 5.0) * 10 + np.zeros((NT, NY, NX))
        if zeta_fn:
            zeta = zeta_fn(zeta)
        zm = np.ma.array(zeta, mask=np.broadcast_to(land, (NT, NY, NX)).copy())
        sec = "seconds since 1970-01-01 00:00:00"
        self.v = {
            "u_eastward": Var(u), "v_northward": Var(v),
            "zeta": Var(zm, self, "zeta"),
            "lat": Var(np.ma.array(self.lat)), "lon": Var(np.ma.array(self.lon)),
            "time": Var(np.ma.array(REF + 3600.0 * np.arange(NT)), units=sec),
            "forecast_reference_time": Var(np.ma.array([REF]), units=sec),
        }

    def __getitem__(self, k):
        return self.v[k]

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    monkeypatch.setattr(gw.time, "sleep", lambda s: None)


def _args(ds):
    lat, lon = ds.lat, ds.lon
    slots = [(i, i) for i in range(NT)]
    return lat, lon, slots


def _run(tmp_path, ds, region=REGION, **kw):
    lat, lon, slots = _args(ds)
    return gen.process_region(RID, region, ds, lat, lon, RUN, slots, str(tmp_path), **kw)


def _decode(path):
    msgs = []
    with open(path, "rb") as f:
        while (gid := ec.codes_grib_new_from_file(f)) is not None:
            try:
                ec.codes_set(gid, "missingValue", gw.MISSING_VALUE)
                ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
                msgs.append({
                    "step": int(ec.codes_get(gid, "stepRange")),
                    "cat": ec.codes_get(gid, "parameterCategory"),
                    "par": ec.codes_get(gid, "parameterNumber"),
                    "bits": ec.codes_get(gid, "bitsPerValue"),
                    "grid": (ni, nj, ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees"),
                             ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees")),
                    "vals": ec.codes_get_values(gid).reshape(nj, ni),
                    "ok": ec.codes_get_array(gid, "bitmap").reshape(nj, ni).astype(bool),
                })
            finally:
                ec.codes_release(gid)
    return msgs


def test_waterlevel_written_and_subset(tmp_path):
    path, wl_ok = _run(tmp_path, FakeDs())
    assert wl_ok and path == str(tmp_path / "t_currents.grb2")
    cur = _decode(path)
    w = _decode(tmp_path / "t_wl_native.grb2")
    assert len(w) == NT and len(cur) == 2 * NT
    assert all((m["cat"], m["par"], m["bits"]) == (3, 1, 12) for m in w)
    assert [m["step"] for m in w] == list(range(NT))
    assert [m["step"] for m in cur[::2]] == list(range(NT))
    for wm, cm in zip(w, cur[::2]):
        assert wm["grid"] == cm["grid"]
        assert not (wm["ok"] & ~cm["ok"]).any()
        assert wm["ok"].sum() > 0
        assert np.abs(wm["vals"][wm["ok"]]).max() < 2


def test_offshore_cut_applied(tmp_path):
    region = dict(REGION, offshore_km=1.5)
    ds = FakeDs()
    _run(tmp_path, ds, region)
    full = tmp_path / "full"
    full.mkdir()
    _run(full, FakeDs())
    cut = _decode(tmp_path / "t_wl_native.grb2")[0]["ok"]
    nocut = _decode(full / "t_wl_native.grb2")[0]["ok"]
    cur = _decode(tmp_path / "t_currents.grb2")[0]["ok"]
    assert 0 < cut.sum() < nocut.sum()
    assert not (cut & ~cur).any()


def test_currents_identical_on_off_and_failing(tmp_path, monkeypatch):
    dirs = {n: tmp_path / n for n in ("on", "off", "fail", "err")}
    for d in dirs.values():
        d.mkdir()
    _run(dirs["on"], FakeDs())
    _run(dirs["off"], FakeDs(), waterlevel=False)
    ds = FakeDs()
    ds.zeta_error = True
    _, ok = _run(dirs["fail"], ds)
    assert not ok
    monkeypatch.setattr(gen, "read_zeta", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    _, ok = _run(dirs["err"], FakeDs())
    assert not ok
    ref = (dirs["off"] / "t_currents.grb2").read_bytes()
    for n in ("on", "fail", "err"):
        assert (dirs[n] / "t_currents.grb2").read_bytes() == ref
    assert (dirs["on"] / "t_wl_native.grb2").exists()
    for n in ("off", "fail", "err"):
        assert not (dirs[n] / "t_wl_native.grb2").exists()


def test_off_reads_no_zeta(tmp_path):
    ds = FakeDs()
    path, ok = _run(tmp_path, ds, waterlevel=False)
    assert ok and ds.zeta_reads == 0


def _patch_main(monkeypatch, tmp_path, ds, regions, extra=()):
    monkeypatch.setattr(gen, "_open", lambda: ds)
    monkeypatch.setattr(gen, "REGIONS", regions)
    monkeypatch.setattr(sys, "argv", ["g", "--output-dir", str(tmp_path),
                                      "--forecast-hours", str(NT - 1), *extra])


def _regions(n=3):
    return {f"r{i}": copy.deepcopy(REGION) for i in range(n)}


def test_main_zeta_read_error_exits_2(tmp_path, monkeypatch):
    ds = FakeDs()
    ds.zeta_error = True
    _patch_main(monkeypatch, tmp_path, ds, _regions(1))
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert (tmp_path / "r0_currents.grb2").exists()
    assert not list(tmp_path.glob("*_wl_*"))


def test_main_ok_exit_0_and_no_waterlevel_flag(tmp_path, monkeypatch):
    ds = FakeDs()
    _patch_main(monkeypatch, tmp_path, ds, _regions(2))
    gen.main()
    assert len(list(tmp_path.glob("*_wl_native.grb2"))) == 2
    d2 = tmp_path / "nowl"
    ds2 = FakeDs()
    _patch_main(monkeypatch, d2, ds2, _regions(2), ["--no-waterlevel"])
    gen.main()
    assert ds2.zeta_reads == 0
    assert len(list(d2.glob("*_currents.grb2"))) == 2 and not list(d2.glob("*_wl_*"))


def test_region_opt_out(tmp_path, monkeypatch):
    regions = _regions(2)
    regions["r1"]["waterlevel"] = False
    _patch_main(monkeypatch, tmp_path, FakeDs(), regions)
    gen.main()
    assert (tmp_path / "r0_wl_native.grb2").exists()
    assert not (tmp_path / "r1_wl_native.grb2").exists()


def test_stop_switch(tmp_path, monkeypatch, capsys):
    ds = FakeDs()
    ds.zeta_error = True
    _patch_main(monkeypatch, tmp_path, ds, _regions(3))
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert ds.zeta_reads == 2  # one chunk, two attempts; later regions read none
    assert len(list(tmp_path.glob("*_currents.grb2"))) == 3
    err = capsys.readouterr().err
    assert err.count("water level skipped: an earlier zeta read failure") == 2
    assert "Water level failed for 3 region(s)" in err


def test_failed_check_does_not_trip_switch(tmp_path, monkeypatch):
    calls = []
    real = gen.read_zeta

    def fn(ds, slots, rs, cs, deadline=None):
        z = real(ds, slots, rs, cs, deadline)
        calls.append(1)
        if len(calls) == 1:
            z[3:6] = np.nan  # 3 of 20 hours lost: enough_wl_steps fails
        return z

    monkeypatch.setattr(gen, "read_zeta", fn)
    _patch_main(monkeypatch, tmp_path, FakeDs(), _regions(3))
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert len(calls) == 3
    assert not (tmp_path / "r0_wl_native.grb2").exists()
    assert (tmp_path / "r1_wl_native.grb2").exists() and (tmp_path / "r2_wl_native.grb2").exists()


def test_one_missing_hour_dropped(tmp_path):
    def fn(z):
        z[7] = np.nan
        return z
    ds = FakeDs(zeta_fn=fn)
    ds.v["zeta"].data.mask[7] = True
    _, ok = _run(tmp_path, ds)
    assert ok
    w = _decode(tmp_path / "t_wl_native.grb2")
    assert [m["step"] for m in w] == [h for h in range(NT) if h != 7]


def test_three_missing_hours_fail(tmp_path, monkeypatch):
    def fn(z):
        z[[2, 9, 15]] = np.nan
        return z
    _patch_main(monkeypatch, tmp_path, FakeDs(zeta_fn=fn), _regions(1))
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert (tmp_path / "r0_currents.grb2").exists()
    assert not list(tmp_path.glob("*_wl_*"))


def test_stuck_cell_not_used(tmp_path):
    ds = FakeDs()
    z = ds.v["zeta"].data
    # a stuck cell with a value very different from its neighbours
    z.data[:, 6, 8] = 3.0
    _run(tmp_path, ds)
    w = _decode(tmp_path / "t_wl_native.grb2")
    for m in w:
        assert np.abs(m["vals"][m["ok"]]).max() < 2.0  # 3.0 never leaks in


def test_stuck_cell_kept_when_not_stuck(tmp_path):
    ds = FakeDs()
    ds.v["zeta"].data.data[:, 6, 8] += 2.0 * np.sin(np.arange(NT))  # tidal: kept
    _run(tmp_path, ds)
    w = _decode(tmp_path / "t_wl_native.grb2")
    assert max(np.abs(m["vals"][m["ok"]]).max() for m in w) > 1.0


def test_stuck_rule():
    wet = np.ones((3, 3), dtype=bool)
    z = np.tile(np.sin(np.arange(NT))[:, None, None], (1, 3, 3))
    z[:, 1, 1] = 0.7
    z[:, 2, 2] = 0.7 + 0.003 * (np.arange(NT) % 2)
    z[:, 0, 2] = 0.7 + 0.011 * (np.arange(NT) % 2)
    z[:, 0, 1] = 0.7 + 0.009 * (np.arange(NT) % 2)
    s = gen.stuck_cells(z, wet)
    assert s[1, 1] and s[2, 2] and s[0, 1] and not s[0, 2] and s.sum() == 3
    # fewer than 13 steps: nothing dropped
    assert not gen.stuck_cells(z[:12], wet).any()
    assert gen.stuck_cells(z[:13], wet).any()
    # a cell that is NaN in one hour is not stuck
    z2 = z.copy()
    z2[4, 1, 1] = np.nan
    assert not gen.stuck_cells(z2, wet)[1, 1]


def test_stuck_rule_no_warning_on_land():
    wet = np.zeros((4, 4), dtype=bool)
    wet[1:3, 1:3] = True
    z = np.full((NT, 4, 4), np.nan)
    z[:, 1:3, 1:3] = np.sin(np.arange(NT))[:, None, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = gen.stuck_cells(z, wet)
        assert not s.any()
        assert not gen.stuck_cells(np.full((NT, 4, 4), np.nan), wet).any()


def test_fill_values():
    # a -32.767 fill that came through unmasked is refused by the check
    f = np.full((4, 4), -32.767)
    ok = np.ones((4, 4), dtype=bool)
    probs = wl.check_waterlevel([f] * 7, [ok] * 7, list(range(7)), currents_valid=[ok] * 7,
                                currents_hours=list(range(7)), cfg={})
    assert any("exceeds" in p for p in probs)
    # a masked fill becomes NaN
    blk = np.ma.array(np.zeros((2, 3, 3)), mask=np.zeros((2, 3, 3), dtype=bool))
    blk.mask[:, 1, 1] = True
    ds = FakeDs()
    ds.v["zeta"] = Var(blk)
    z = gen.read_zeta(ds, [(0, 0), (1, 1)], slice(0, 3), slice(0, 3))
    assert z.shape == (2, 3, 3) and np.isnan(z[:, 1, 1]).all() and np.isfinite(z[:, 0, 0]).all()


def test_read_zeta_retries_twice():
    ds = FakeDs()
    ds.zeta_error = True
    with pytest.raises(OSError):
        gen.read_zeta(ds, [(i, i) for i in range(NT)], slice(0, 3), slice(0, 3))
    assert ds.zeta_reads == 2


def test_config():
    for rid, r in norkyst.REGIONS.items():
        assert r["vertical_datum"] == "model_native"
        assert wl.wl_filename(rid, r["vertical_datum"]) == f"{rid}_wl_native.grb2"
    assert norkyst.REGIONS["norkyst_south"]["min_tidal_std_m"] == 0.02
    assert all("min_tidal_std_m" not in r for k, r in norkyst.REGIONS.items()
               if k != "norkyst_south")


def test_stuck_quantised_1mm_range_3mm_over_73_steps():
    wet = np.ones((2, 2), dtype=bool)
    t = np.arange(73)
    z = np.tile(np.sin(t / 5.0)[:, None, None], (1, 2, 2))
    z[:, 0, 0] = np.round(-0.12 + 0.0022 * np.sin(t / 3.0), 3).astype(np.float32)
    assert np.ptp(z[:, 0, 0]) > 0.0025
    assert gen.stuck_cells(z, wet)[0, 0] and not gen.stuck_cells(z, wet)[1, 1]


def test_time_budget_stops_waterlevel(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    def mono():  # the budget is used up once region 0 has its water-level file
        return 1e9 if (tmp_path / "r0_wl_native.grb2").exists() else 0.0

    monkeypatch.setattr(gen, "time", SimpleNamespace(monotonic=mono))
    ds = FakeDs()
    _patch_main(monkeypatch, tmp_path, ds, _regions(3))
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert (tmp_path / "r0_wl_native.grb2").exists()
    assert not (tmp_path / "r1_wl_native.grb2").exists()
    assert not (tmp_path / "r2_wl_native.grb2").exists()
    assert len(list(tmp_path.glob("*_currents.grb2"))) == 3
    assert ds.zeta_reads == 2  # region 0 only (two 12-hour chunks of 20 steps)
    err = capsys.readouterr().err
    assert "r1: water level skipped: time budget used" in err
    assert "r2: water level skipped: the time budget was used" in err
    assert "read failure" not in err
    assert "Water level failed for 2 region(s): r1, r2" in err


def test_time_budget_runs_out_between_chunks(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    calls = []

    def mono():
        calls.append(1)
        # t0, region check, chunk 1 check, chunk 1 attempt check: ok; chunk 2 over
        return 0.0 if len(calls) <= 4 else 1e9

    monkeypatch.setattr(gen, "time", SimpleNamespace(monotonic=mono))
    ds = FakeDs()
    _patch_main(monkeypatch, tmp_path, ds, _regions(3))
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert not list(tmp_path.glob("*_wl_*"))
    assert len(list(tmp_path.glob("*_currents.grb2"))) == 3
    assert ds.zeta_reads == 1  # only chunk 1 of region 0
    err = capsys.readouterr().err
    assert "r1: water level skipped: the time budget was used" in err
    assert "r2: water level skipped: the time budget was used" in err
    assert "read failure" not in err


def test_time_budget_checked_before_retry(monkeypatch):
    """A first attempt that stalls until after the deadline and then fails is
    not retried: the second attempt raises WlBudgetExceeded without reading."""
    from types import SimpleNamespace
    clock = [0.0]
    monkeypatch.setattr(gen, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    ds = FakeDs()
    ds.zeta_error = True
    real = ds.v["zeta"].__getitem__

    class Stall(Var):
        def __getitem__(self, idx):
            clock[0] = 1e9  # the attempt hangs past the deadline, then fails
            return real(idx)

    ds.v["zeta"] = Stall(ds.v["zeta"].data, ds, "zeta")
    lat, lon, slots = _args(ds)
    with pytest.raises(gen.WlBudgetExceeded):
        gen.read_zeta(ds, slots, slice(None), slice(None), deadline=100.0)
    assert ds.zeta_reads == 1


def test_currents_on_disk_before_zeta_read(tmp_path, monkeypatch):
    seen = []
    real = gen.read_zeta

    def fn(ds, slots, rs, cs, deadline=None):
        seen.append((tmp_path / "t_currents.grb2").exists())
        return real(ds, slots, rs, cs, deadline)

    monkeypatch.setattr(gen, "read_zeta", fn)
    _run(tmp_path, FakeDs())
    assert seen == [True]
