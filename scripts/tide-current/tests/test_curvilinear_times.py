# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Curvilinear OFS output times (router-data #41): half-hour models (SJROFS) are
interpolated to whole hours, records on the hour (NYOFS) pass through unchanged, and
dry holes inside the wet hull get no water level."""

from datetime import date

import numpy as np
import pytest
import xarray as xr

import generate_ofs_gribs as ofs
from test_ofs_ciops_waterlevel import _check_pair, _decode

D = date(2026, 12, 15)
CYCLE = "06"
N = 20
REF = np.datetime64("2026-12-15T06:00:00", "ns")

SJ_NOW = [-4.496, -3.5, -2.504, -1.496, -0.494, 0.502]
SJ_FC = [0.502, 1.498, 2.5, 3.508, 4.5, 5.49, 6.5]
HOURS_ON = list(range(-5, 1)), list(range(1, 9))

MODEL = {
    "name": "t", "sigma_surface_index": 0, "target_res_deg": 0.01, "forecast_hours": 8,
    "bounds": {"min_lat": 40.0, "max_lat": 40.2, "min_lon": -74.0, "max_lon": -73.78},
    "vertical_datum": "model_native", "clip_wl_to_currents": True,
}


def _times(hours):
    return REF + np.round(np.array(hours) * 3.6e12).astype("timedelta64[ns]")


def _ds(hours, *, patch=False, no_depth=False, uv_hole=False):
    j, i = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    lon = -74.0 + 0.01 * i + 0.002 * j
    lat = 40.0 + 0.01 * j + 0.001 * i
    # fields from the time to 0.01 h, so 14 s of time jitter leaves the data alone
    h = (np.round(np.array(hours) * 100) / 100)[:, None, None]
    # linear in time, so interpolating to a whole hour is exact
    u = (0.1 * h + 0.02 * i[None])[:, None]
    v = (-0.05 * h + 0.01 * j[None])[:, None]
    z = 0.5 * np.sin(h / 2.0 + 0.3) * (1 + 0.01 * i[None])
    depth = np.full((N, N), 10.0)
    if patch:
        z = z.copy()
        z[:, 9:12, 9:12] = -10.0 + 0.05
    ds = xr.Dataset({
        "lon": (("ny", "nx"), lon), "lat": (("ny", "nx"), lat),
        "mask": (("ny", "nx"), np.ones((N, N), np.int8)),
        "u": (("time", "sigma", "ny", "nx"), u), "v": (("time", "sigma", "ny", "nx"), v),
        "zeta": (("time", "ny", "nx"), z), "depth": (("ny", "nx"), depth),
    }, coords={"time": _times(hours)})
    if uv_hole:  # no currents and zeta +3 m on a patch inside the wet hull
        for k in ("u", "v"):
            ds[k][:, :, 9:12, 9:12] = np.nan
        ds["zeta"][:, 9:12, 9:12] = 3.0
    if no_depth:
        ds = ds.drop_vars("depth")
    return ds


@pytest.fixture
def fake(monkeypatch):
    state = {"now": SJ_NOW, "fc": SJ_FC, "kw": {}}

    def _open(dods_url, s3_url, source):
        hrs = state["now"] if "nowcast" in dods_url else state["fc"]
        return _ds(hrs, **state["kw"])

    monkeypatch.setattr(ofs, "_open_dataset", _open)
    return state


def _run(tmp_path):
    return ofs.process_curvilinear_model("t", dict(MODEL), D, CYCLE, str(tmp_path))


def _rec(t, val=1.0, ok=True, z=None, kind="forecast"):
    a = np.full((2, 2), val)
    m = np.full((2, 2), ok)
    return dict(t=t, kind=kind, u=a, v=-a, vu=m, vv=m.copy(),
                z=None if z is None else np.full((2, 2), z),
                zok=None if z is None else m.copy())


def test_half_hour_times_become_whole_strictly_increasing_hours(tmp_path, fake):
    path, wl_ok = _run(tmp_path)
    assert path and wl_ok
    cur, wl = _check_pair(tmp_path, "t", list(range(-4, 7)))
    hours = [m["step"] for m in cur if m["par"] == 2]
    assert hours == sorted(set(hours))


def test_half_hour_values_are_the_time_weighted_mean(tmp_path, fake):
    _run(tmp_path)
    cur = {m["step"]: m for m in _decode(tmp_path / "t_currents.grb2") if m["par"] == 2}
    # u = 0.1 * t + spatial term: the hour-H field differs from the hour-0 field by 0.1 * H
    base = cur[0]
    for hr in (-4, 3, 6):
        both = cur[hr]["ok"] & base["ok"]
        assert both.any()
        d = (cur[hr]["vals"] - base["vals"])[both]
        assert np.allclose(d, 0.1 * hr, atol=0.01)


def test_interp_is_time_weighted_and_cell_invalid_at_one_neighbour_is_invalid():
    a, b = _rec(0.5, 1.0), _rec(1.5, 3.0)
    b["vu"][0, 0] = False
    b["vv"][0, 1] = False
    [(h, r)] = ofs._interp_whole_hours([a, b], "t")
    assert h == 1 and np.allclose(r["u"], 2.0)
    assert not r["vu"][0, 0] and r["vu"][0, 1] and not r["vv"][0, 1]
    a, b = _rec(0.75, 1.0), _rec(1.5, 3.0)  # hour 1 is 1/3 of the way
    [(h, r)] = ofs._interp_whole_hours([a, b], "t")
    assert np.allclose(r["u"], 1.0 + (0.25 / 0.75) * 2.0)


def test_interp_water_level_needs_both_neighbours():
    a, b = _rec(0.5, z=0.0), _rec(1.5, z=1.0)
    b["zok"][1, 1] = False
    [(h, r)] = ofs._interp_whole_hours([a, b], "t")
    assert np.allclose(r["z"], 0.5) and not r["zok"][1, 1] and r["zok"][0, 0]
    [(h, r)] = ofs._interp_whole_hours([a, _rec(1.5)], "t")
    assert r["z"] is None


def test_interp_never_extrapolates_and_skips_a_gap(capsys):
    recs = [_rec(0.5), _rec(1.5), _rec(3.6), _rec(4.6)]
    hours = [h for h, _ in ofs._interp_whole_hours(recs, "t")]
    # 0.5 .. 4.6: hours 1 and 4 only; 2 and 3 fall in the 2.1 h gap
    assert hours == [1, 4]
    assert "no output at +2h" in capsys.readouterr().err


def test_on_hour_times_with_jitter_pass_through_unchanged(tmp_path, fake):
    exact = tmp_path / "exact"
    jit = tmp_path / "jit"
    exact.mkdir()
    jit.mkdir()
    fake["now"], fake["fc"] = list(HOURS_ON[0]), list(HOURS_ON[1])
    _run(exact)
    fake["now"] = [h + 14 / 3600 * (-1) ** h for h in HOURS_ON[0]]
    fake["fc"] = [h - 14 / 3600 * (-1) ** h for h in HOURS_ON[1]]
    _run(jit)
    assert (exact / "t_currents.grb2").read_bytes() == (jit / "t_currents.grb2").read_bytes()
    _check_pair(jit, "t", list(range(-5, 9)))


def test_dry_hole_inside_wet_hull_gets_no_water_level(tmp_path, fake, capsys):
    fake["kw"] = {"patch": True}
    path, wl_ok = _run(tmp_path)
    assert path and wl_ok
    cur, wl = _check_pair(tmp_path, "t", list(range(-4, 7)))
    # native (j=10, i=10) is at lon -73.88, lat 40.11 = output column 12, row 11
    for m in wl:
        assert not m["ok"][11, 12] and m["ok"][5, 3] and m["ok"][16, 18]
    for m in cur:
        assert m["ok"][11, 12]
    assert "dry-hole rule removed" in capsys.readouterr().err


def test_duplicate_boundary_time_keeps_the_nowcast_record():
    now, fc = _rec(0.502, 1.0, kind="nowcast"), _rec(0.502 + 30 / 3600, 9.0)
    far = _rec(0.502 + 120 / 3600, 5.0)
    out = ofs._merge_nowcast_forecast([now, fc, far])

    assert len(out) == 2 and out[0]["u"][0, 0] == 1.0


def test_mixed_on_hour_and_half_hour_records():
    recs = [_rec(0.0, 1.0), _rec(1.0 + 20 / 3600, 2.0), _rec(1.5, 4.0), _rec(2.5, 6.0),
            _rec(3.0 - 50 / 3600, 8.0), _rec(4.0, 10.0)]
    out = ofs._interp_whole_hours(recs, "t")
    hours = [h for h, _ in out]
    assert hours == [0, 1, 2, 3, 4]
    by = dict(out)
    # on-hour records pass through untouched (same object, no interpolation)
    assert by[0] is recs[0] and by[1] is recs[1] and by[3] is recs[4] and by[4] is recs[5]
    # hour 2 lies between 1.5 and 2.5: mean of 4 and 6
    assert np.allclose(by[2]["u"], 5.0)


def test_hole_without_depth_or_currents_gets_no_water_level(tmp_path, fake):
    fake["kw"] = {"no_depth": True, "uv_hole": True}
    path, wl_ok = _run(tmp_path)
    assert path and wl_ok
    cur, wl = _check_pair(tmp_path, "t", list(range(-4, 7)))
    for m in wl:
        assert not m["ok"][11, 12] and m["ok"][5, 3]
        assert np.abs(m["vals"][m["ok"]]).max() < 1.0  # no +3 m filled in
    # the currents are written as before (the hole is filled by griddata there)
    ref = tmp_path / "ref"
    ref.mkdir()
    fake["kw"] = {"no_depth": True, "uv_hole": True}
    ofs.process_curvilinear_model("t", dict(MODEL), D, CYCLE, str(ref), waterlevel=False)
    assert (ref / "t_currents.grb2").read_bytes() == (tmp_path / "t_currents.grb2").read_bytes()


def test_water_level_error_never_loses_the_currents(tmp_path, fake, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("forced")
    monkeypatch.setattr(ofs, "_regrid_zeta", boom)
    path, wl_ok = _run(tmp_path)
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()
    err = capsys.readouterr().err
    assert err.count("water level failed") == 1
    cur = _decode(tmp_path / "t_currents.grb2")
    assert [m["step"] for m in cur if m["par"] == 2] == list(range(-4, 7))
