# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Offline tests for the water level of the NOAA OFS (regulargrid and
curvilinear) and ECCC CIOPS generators. The network layer (_open_dataset,
_fetch) is replaced by stand-ins serving small synthetic files shaped like the
live ones."""

import json
import os
import subprocess
import sys
import threading
from datetime import date

import eccodes as ec
import netCDF4
import numpy as np
import pytest
import xarray as xr

import generate_ciops_gribs as ciops
import generate_ofs_gribs as ofs
import grib2_writer as gw
import waterlevel_writer
from waterlevel import DATUM_TAGS

SCRIPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HERE = os.path.dirname(os.path.abspath(__file__))


def _decode(path):
    msgs = []
    with open(path, "rb") as f:
        while (gid := ec.codes_grib_new_from_file(f)) is not None:
            try:
                ec.codes_set(gid, "missingValue", gw.MISSING_VALUE)
                ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
                msgs.append({
                    "step": int(ec.codes_get(gid, "stepRange")),
                    "disc": ec.codes_get(gid, "discipline"),
                    "cat": ec.codes_get(gid, "parameterCategory"),
                    "par": ec.codes_get(gid, "parameterNumber"),
                    "bits": ec.codes_get(gid, "bitsPerValue"),
                    "date": (ec.codes_get(gid, "dataDate"), ec.codes_get(gid, "dataTime")),
                    "grid": tuple(ec.codes_get(gid, k) for k in (
                        "Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
                        "longitudeOfFirstGridPointInDegrees", "jDirectionIncrementInDegrees",
                        "iDirectionIncrementInDegrees")),
                    "vals": ec.codes_get_values(gid).reshape(nj, ni),
                    "ok": ec.codes_get_array(gid, "bitmap").reshape(nj, ni).astype(bool),
                })
            finally:
                ec.codes_release(gid)
    return msgs


def _check_pair(tmp_path, rid, hours):
    """Decode currents + water level and check what every generator promises:
    hours, grid and base time equal to the currents, GRIB 10/3/1, water-level
    mask a subset of the currents mask."""
    cur = _decode(tmp_path / f"{rid}_currents.grb2")
    wl = _decode(tmp_path / f"{rid}_wl_native.grb2")
    cur_u = [m for m in cur if (m["cat"], m["par"]) == (1, 2)]
    cur_v = [m for m in cur if (m["cat"], m["par"]) == (1, 3)]
    assert len(cur_u) == len(cur_v) == len(cur) // 2
    cur_hours = [m["step"] for m in cur_u]
    wl_hours = [m["step"] for m in wl]
    assert wl_hours == hours and set(wl_hours) <= set(cur_hours)
    assert {(m["disc"], m["cat"], m["par"], m["bits"]) for m in wl} == {(10, 3, 1, 12)}
    by_hour = {m["step"]: m for m in cur_u}
    v_by_hour = {m["step"]: m for m in cur_v}
    for m in wl:
        c = by_hour[m["step"]]
        assert m["grid"] == c["grid"] and m["date"] == c["date"]
        # water level only where both components are valid
        assert not (m["ok"] & ~(c["ok"] & v_by_hour[m["step"]]["ok"])).any()
        assert np.isfinite(m["vals"][m["ok"]]).all()
    return cur, wl


# ---------------------------------------------------------------- OFS regulargrid

NY, NX = 12, 12
SPACING = 0.01
D = date(2026, 12, 15)
CYCLE = "06"


def _model(**kw):
    m = {"name": "t", "forecast_hours": 10, "forecast_step_hours": 1, "first_forecast_hour": 1,
         "target_res_deg": 0.02, "vertical_datum": "model_native"}
    m.update(kw)
    return m


class _FailingVar:
    """Dataset stand-in whose `name` variable is present but cannot be read."""

    def __init__(self, ds, name):
        self.ds, self.name, self.encoding = ds, name, {}

    def __contains__(self, key):
        return key in self.ds

    def __getitem__(self, key):
        if key == self.name:
            raise OSError("transient read error")
        return self.ds[key]

    def close(self):
        self.ds.close()


def _hour_of(url):
    return int(url.split(".regulargrid.f")[1][:3])


def _regular_ds(h, *, zeta="tide", desc_lat=False, desc_lon=False, amp=0.5, nan_zeta_hours=(), dry_zeta=None,
                 shallow=False, no_h=False, v_nan_block=False):
    lat1 = 37.0 + SPACING * np.arange(NY)
    lon1 = -122.0 + SPACING * np.arange(NX)
    lat, lon = np.meshgrid(lat1, lon1, indexing="ij")
    mask = np.ones((NY, NX), dtype=bool)
    mask[0, :3] = False
    mask[5:8, 5:8] = False  # an island
    rng = np.random.default_rng(h)
    u = rng.normal(size=(NY, NX))
    v = rng.normal(size=(NY, NX))
    u[~mask] = np.nan
    v[~mask] = np.nan
    z = (amp * np.sin(h / 2.0) * (1 + 0.1 * lat1[:, None] % 1) * np.ones((NY, NX)))
    if zeta == "frozen":
        z = np.zeros((NY, NX))
    z[~mask] = np.nan
    if dry_zeta is not None:
        # ROMS wet/dry: cells the static mask calls wet but that are dry this
        # hour have no u/v while zeta stays finite. rows/cols 8-9 is a whole
        # 2x2 block (pool step 2), (2, 2) a single cell inside a wet block.
        for jj, ii in ((8, 8), (8, 9), (9, 8), (9, 9), (2, 2)):
            u[jj, ii] = v[jj, ii] = np.nan
            z[jj, ii] = dry_zeta
    # varies by row and column, so a wrongly flipped copy gives other values
    if v_nan_block:  # a whole pooled block where only v is missing
        v[10:12, 10:12] = np.nan
    bathy = 10.0 + 0.5 * np.arange(NY)[:, None] + 0.1 * np.arange(NX)[None, :]
    if shallow:
        # Finite u/v on cells that are dry in ROMS: zeta = bed level + 5 cm.
        # Rows/cols 10-11 are a whole 2x2 block, (2, 2) one cell of a block
        # whose other three cells are wet.
        for jj, ii in ((10, 10), (10, 11), (11, 10), (11, 11), (2, 2)):
            z[jj, ii] = -bathy[jj, ii] + 0.05
    if h in nan_zeta_hours:
        z[:] = np.nan
    data = {
        "Latitude": (("ny", "nx"), lat), "Longitude": (("ny", "nx"), lon),
        "mask": (("ny", "nx"), mask.astype(np.int8)),
        "u_eastward": (("time", "Depth", "ny", "nx"), u[None, None]),
        "v_northward": (("time", "Depth", "ny", "nx"), v[None, None]),
    }
    if zeta is not None:
        data["zeta"] = (("time", "ny", "nx"), z[None])
    if not no_h:
        data["h"] = (("ny", "nx"), bathy)
    ds = xr.Dataset(data)
    if desc_lat:
        ds = ds.isel(ny=slice(None, None, -1))
    if desc_lon:
        ds = ds.isel(nx=slice(None, None, -1))
    return ds


@pytest.fixture
def fake_regular(monkeypatch):
    state = {"kw": {}, "no_zeta_hours": (), "missing_hours": (), "opened": 0, "h_fail_hours": ()}

    def _open(dods_url, s3_url, source):
        h = _hour_of(dods_url)
        state["opened"] += 1
        if h in state["missing_hours"]:
            raise OSError("not published")
        kw = dict(state["kw"])
        if h in state["no_zeta_hours"]:
            kw["zeta"] = None
        ds = _regular_ds(h, **kw)
        return _FailingVar(ds, "h") if h in state["h_fail_hours"] else ds

    monkeypatch.setattr(ofs, "_open_dataset", _open)
    return state


def _run_regular(tmp_path, m=None, **kw):
    return ofs.process_model("t", m or _model(), D, CYCLE, str(tmp_path), **kw)


def test_regular_writes_both_files(tmp_path, fake_regular):
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok and path == str(tmp_path / "t_currents.grb2")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t_currents.grb2", "t_wl_native.grb2"]
    cur, wl = _check_pair(tmp_path, "t", list(range(1, 11)))
    assert wl[0]["grid"][:2] == (NX // 2, NY // 2)
    # the island is dry in the water level too
    assert not wl[0]["ok"].all() and wl[0]["ok"].any()


def test_regular_currents_identical_with_and_without_waterlevel(tmp_path, fake_regular):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _run_regular(a)
    path, wl_ok = _run_regular(b, waterlevel=False)
    assert wl_ok and not (b / "t_wl_native.grb2").exists()
    assert (a / "t_currents.grb2").read_bytes() == (b / "t_currents.grb2").read_bytes()


def test_regular_flipped_grid_gives_same_files(tmp_path, fake_regular, monkeypatch):
    # _native_spacing (unchanged here) rejects a descending axis before the
    # flip code runs, so it is stubbed to reach and exercise that code.
    monkeypatch.setattr(ofs, "_native_spacing", lambda lat, lon, mid: SPACING)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _run_regular(a)
    fake_regular["kw"] = {"desc_lat": True}
    path, wl_ok = _run_regular(b)
    assert wl_ok
    assert (a / "t_wl_native.grb2").read_bytes() == (b / "t_wl_native.grb2").read_bytes()
    assert (a / "t_currents.grb2").read_bytes() == (b / "t_currents.grb2").read_bytes()


def test_regular_one_hour_without_zeta_keeps_currents_hour(tmp_path, fake_regular):
    fake_regular["no_zeta_hours"] = (4,)  # 9 of 10 steps: exactly the 0.9 minimum
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok
    cur, wl = _check_pair(tmp_path, "t", [1, 2, 3, 5, 6, 7, 8, 9, 10])
    assert sorted({m["step"] for m in cur}) == list(range(1, 11))


def test_regular_two_hours_without_zeta_drops_waterlevel_only(tmp_path, fake_regular, capsys):
    fake_regular["no_zeta_hours"] = (4, 5)
    path, wl_ok = _run_regular(tmp_path)
    assert not wl_ok and path
    assert not (tmp_path / "t_wl_native.grb2").exists()
    assert "only 8 of 10" in capsys.readouterr().err
    assert len({m["step"] for m in _decode(tmp_path / "t_currents.grb2")}) == 10


def test_regular_no_zeta_variable_at_all(tmp_path, fake_regular, capsys):
    ref = tmp_path / "ref"
    ref.mkdir()
    _run_regular(ref, waterlevel=False)
    fake_regular["kw"] = {"zeta": None}
    path, wl_ok = _run_regular(tmp_path)
    assert not wl_ok
    assert not (tmp_path / "t_wl_native.grb2").exists()
    err = capsys.readouterr().err
    assert err.count("no zeta at") == 1  # printed once per model, not per hour
    assert (tmp_path / "t_currents.grb2").read_bytes() == (ref / "t_currents.grb2").read_bytes()


def test_regular_nan_zeta_hour_is_dropped_like_a_missing_hour(tmp_path, fake_regular, capsys):
    fake_regular["kw"] = {"nan_zeta_hours": (3,)}
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok and path
    cur, _ = _check_pair(tmp_path, "t", [1, 2, 4, 5, 6, 7, 8, 9, 10])
    assert sorted({m["step"] for m in cur}) == list(range(1, 11))
    assert "dropped 1 hour(s)" in capsys.readouterr().err


def test_regular_too_many_nan_hours_fail_the_fraction_not_the_currents(tmp_path, fake_regular, capsys):
    fake_regular["kw"] = {"nan_zeta_hours": (3, 4)}
    path, wl_ok = _run_regular(tmp_path)
    assert path and not wl_ok
    assert not (tmp_path / "t_wl_native.grb2").exists()
    assert "only 8 of 10" in capsys.readouterr().err
    assert len({m["step"] for m in _decode(tmp_path / "t_currents.grb2")}) == 10


def test_regular_zeta_on_cells_without_currents_does_not_leak(tmp_path, fake_regular):
    fake_regular["kw"] = {"dry_zeta": 9.0}
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok
    cur, wl = _check_pair(tmp_path, "t", list(range(1, 11)))
    for m, c in zip(wl, [c for c in cur if c["par"] == 2]):
        assert np.abs(m["vals"][m["ok"]]).max() < 1.0  # 9 m never enters a pooled mean
        assert not m["ok"][4, 4] and not c["ok"][4, 4]  # the fully dry block: no WL, no currents
        assert m["ok"][1, 1]  # the block around the single dry cell keeps its (wet-only) mean


def test_regular_missing_currents_hour_is_not_a_waterlevel_hour(tmp_path, fake_regular):
    fake_regular["missing_hours"] = (6,)
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok
    _check_pair(tmp_path, "t", [1, 2, 3, 4, 5, 7, 8, 9, 10])


def test_regular_dry_cells_with_finite_currents_are_not_water(tmp_path, fake_regular):
    fake_regular["kw"] = {"shallow": True}
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok
    cur, wl = _check_pair(tmp_path, "t", list(range(1, 11)))
    for m, c in zip(wl, [c for c in cur if c["par"] == 2]):
        assert c["ok"][5, 5] and not m["ok"][5, 5]  # whole block of dry cells: currents only
        base = _regular_ds(m["step"])["zeta"].values[0]
        expect = base[[2, 3, 3], [3, 2, 3]].mean()  # the wet cells of the mixed block
        assert m["ok"][1, 1] and abs(m["vals"][1, 1] - expect) < 0.01
        assert m["vals"][m["ok"]].min() > -1.0


@pytest.mark.parametrize("flip", [{"desc_lat": True}, {"desc_lon": True},
                                  {"desc_lat": True, "desc_lon": True}])
def test_regular_flipped_grid_with_dry_cells_matches_ascending(tmp_path, fake_regular, monkeypatch, flip):
    # The bathymetry must be flipped like the mask and zeta: with a wrongly
    # flipped h the dry cells would be found in the wrong places.
    monkeypatch.setattr(ofs, "_native_spacing", lambda lat, lon, mid: SPACING)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    fake_regular["kw"] = {"shallow": True}
    _run_regular(a)
    fake_regular["kw"] = {"shallow": True, **flip}
    _, wl_ok = _run_regular(b)
    assert wl_ok
    assert (a / "t_wl_native.grb2").read_bytes() == (b / "t_wl_native.grb2").read_bytes()
    assert (a / "t_currents.grb2").read_bytes() == (b / "t_currents.grb2").read_bytes()


def test_regular_transient_h_failure_drops_the_hour_and_keeps_screening(tmp_path, fake_regular, capsys):
    fake_regular["kw"] = {"shallow": True}
    fake_regular["h_fail_hours"] = (1,)
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok
    cur, wl = _check_pair(tmp_path, "t", list(range(2, 11)))  # hour 1: no water level
    assert sorted({m["step"] for m in cur}) == list(range(1, 11))
    cu = [c for c in cur if c["par"] == 2]
    assert all(c["ok"][5, 5] and not m["ok"][5, 5] for m, c in zip(wl, cu[1:]))  # dry block still out
    assert "unreadable" in capsys.readouterr().err


def test_regular_h_never_readable_gives_no_waterlevel_not_a_fallback(tmp_path, fake_regular):
    fake_regular["h_fail_hours"] = tuple(range(1, 11))
    path, wl_ok = _run_regular(tmp_path)
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()


def test_regular_cell_with_only_v_missing_is_not_in_waterlevel(tmp_path, fake_regular):
    fake_regular["kw"] = {"v_nan_block": True}
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok
    cur, wl = _check_pair(tmp_path, "t", list(range(1, 11)))
    u0 = next(c for c in cur if c["par"] == 2)
    v0 = next(c for c in cur if c["par"] == 3)
    assert u0["ok"][5, 5] and not v0["ok"][5, 5]
    assert not wl[0]["ok"][5, 5] and wl[0]["ok"][5, 4] and wl[0]["ok"][4, 5]


def test_regular_without_h_falls_back_to_finite_currents(tmp_path, fake_regular, capsys):
    fake_regular["kw"] = {"no_h": True}
    path, wl_ok = _run_regular(tmp_path)
    assert wl_ok
    _check_pair(tmp_path, "t", list(range(1, 11)))
    assert capsys.readouterr().err.count("no h variable") == 1


def test_regular_waterlevel_is_stored_as_float32(tmp_path, fake_regular, monkeypatch):
    seen = _spy_write(monkeypatch)
    _run_regular(tmp_path)
    assert seen and all(f.dtype == np.float32 for f in seen[0]["wl"])


def _spy_write(monkeypatch):
    seen = []

    def spy(rid, r, arr, out_dir):
        seen.append(arr)
        return "unused"

    monkeypatch.setattr(waterlevel_writer, "write_waterlevel", spy)
    return seen


def test_great_lakes_floor_passes_a_seiche_and_default_does_not(tmp_path, fake_regular):
    fake_regular["kw"] = {"amp": 0.005}  # a 5 mm seiche
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _, ok_default = _run_regular(a)
    assert not ok_default
    _, ok_lake = _run_regular(b, _model(min_tidal_std_m=0.001))
    assert ok_lake and (b / "t_wl_native.grb2").exists()


def test_great_lakes_floor_still_fails_a_frozen_field(tmp_path, fake_regular, capsys):
    fake_regular["kw"] = {"zeta": "frozen"}
    _, wl_ok = _run_regular(tmp_path, _model(min_tidal_std_m=0.001))
    assert not wl_ok
    assert "no tidal signal" in capsys.readouterr().err


def test_regular_waterlevel_float32_storage_still_decodes_within_packing(tmp_path, fake_regular):
    _run_regular(tmp_path)
    wl = _decode(tmp_path / "t_wl_native.grb2")
    ds = _regular_ds(3)
    assert abs(float(np.nanmax(wl[2]["vals"][wl[2]["ok"]])) - float(np.nanmax(ds["zeta"].values))) < 0.1


# ----------------------------------------------------------- OFS curvilinear

CNY, CNX = 20, 20


def _curv_ds(kind, *, with_zeta=True, drop_u_corners=False, zeta_extra=False,
             shallow=False, no_depth=False):
    j, i = np.meshgrid(np.arange(CNY), np.arange(CNX), indexing="ij")
    lon = -74.0 + 0.01 * i + 0.002 * j
    lat = 40.0 + 0.01 * j + 0.001 * i
    wet = np.ones((CNY, CNX), dtype=bool)
    wet[:, 5:15] = False  # land between two wet arms
    ref = np.datetime64("2026-12-15T06:00")
    hours = np.arange(-5, 1) if kind == "nowcast" else np.arange(1, 9)
    times = ref + hours * np.timedelta64(1, "h")
    nt = len(times)
    rng = np.random.default_rng(len(times))
    u = rng.normal(size=(nt, 1, CNY, CNX))
    v = rng.normal(size=(nt, 1, CNY, CNX))
    u[:, :, ~wet] = np.nan
    v[:, :, ~wet] = np.nan
    if drop_u_corners:
        for jj, ii in ((0, 0), (0, 19), (19, 0), (19, 19)):
            u[:, :, jj, ii] = np.nan
    z = 0.5 * np.sin(hours[:, None, None] / 2.0 + 0.3) * (1 + 0.01 * i)[None]
    z[:, ~wet] = np.nan
    depth = np.full((CNY, CNX), 10.0)
    if shallow:  # finite u/v, zeta at the bed level + 5 cm (dry)
        z[:, 10, 2] = z[:, 11, 2] = z[:, 10, 3] = -10.0 + 0.05
    if drop_u_corners:
        z[:, [0, 0, 19, 19], [0, 19, 0, 19]] = 9.0  # finite zeta where there are no currents
    data = {
        "lon": (("ny", "nx"), lon), "lat": (("ny", "nx"), lat),
        "mask": (("ny", "nx"), wet.astype(np.int8)),
        "u": (("time", "sigma", "ny", "nx"), u), "v": (("time", "sigma", "ny", "nx"), v),
    }
    if with_zeta:
        data["zeta"] = (("time", "ny", "nx"), z)
    if not no_depth:
        data["depth"] = (("ny", "nx"), depth)
    return xr.Dataset(data, coords={"time": times})


CURV_MODEL = {
    "name": "t", "sigma_surface_index": 0, "target_res_deg": 0.01, "forecast_hours": 8,
    "bounds": {"min_lat": 40.0, "max_lat": 40.2, "min_lon": -74.0, "max_lon": -73.78},
    "vertical_datum": "model_native", "clip_wl_to_currents": True,
}


@pytest.fixture
def fake_curv(monkeypatch):
    state = {"kw": {}, "missing_kinds": (), "depth_fails": False}

    def _open(dods_url, s3_url, source):
        kind = "nowcast" if "nowcast" in dods_url else "forecast"
        if kind in state["missing_kinds"]:
            raise OSError("missing")
        ds = _curv_ds(kind, **state["kw"])
        return _FailingVar(ds, "depth") if state["depth_fails"] else ds

    monkeypatch.setattr(ofs, "_open_dataset", _open)
    return state


def _run_curv(tmp_path, m=None, **kw):
    return ofs.process_curvilinear_model("t", m or dict(CURV_MODEL), D, CYCLE, str(tmp_path), **kw)


def test_curvilinear_writes_both_files_and_never_over_land_bridge(tmp_path, fake_curv):
    path, wl_ok = _run_curv(tmp_path)
    assert wl_ok and path
    cur, wl = _check_pair(tmp_path, "t", list(range(-5, 9)))
    # The middle of the land strip (output row 10, columns 10-13; the grid is
    # skewed, so only this row is checked) is over land at every step: no water
    # level there, while both arms have it.
    for m in wl:
        assert not m["ok"][10, 10:14].any()
        assert m["ok"][10, :4].any() and m["ok"][10, -6:].any()


def test_curvilinear_zeta_on_cells_without_currents_does_not_leak(tmp_path, fake_curv, capsys):
    fake_curv["kw"] = {"drop_u_corners": True}
    path, wl_ok = _run_curv(tmp_path)
    assert wl_ok
    # zeta is regridded from cells with currents only, so the hull is the
    # currents' hull: nothing to clip, and the 9 m corners never show up.
    assert "clipped" not in capsys.readouterr().err
    _, wl = _check_pair(tmp_path, "t", list(range(-5, 9)))
    assert all(np.abs(m["vals"][m["ok"]]).max() < 1.0 for m in wl)


def test_curvilinear_dry_cells_with_finite_currents_are_not_water(tmp_path, fake_curv):
    fake_curv["kw"] = {"shallow": True}
    path, wl_ok = _run_curv(tmp_path)
    assert wl_ok
    _, wl = _check_pair(tmp_path, "t", list(range(-5, 9)))
    # interpolating towards -9.95 m would show up near the dry cells
    assert all(m["vals"][m["ok"]].min() > -1.0 for m in wl)


def test_curvilinear_unreadable_depth_gives_no_waterlevel_not_a_fallback(tmp_path, fake_curv, capsys):
    fake_curv["depth_fails"] = True
    fake_curv["kw"] = {"shallow": True}
    path, wl_ok = _run_curv(tmp_path)
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()
    assert "depth unreadable" in capsys.readouterr().err


def test_curvilinear_without_depth_falls_back(tmp_path, fake_curv, capsys):
    fake_curv["kw"] = {"no_depth": True}
    path, wl_ok = _run_curv(tmp_path)
    assert wl_ok
    _check_pair(tmp_path, "t", list(range(-5, 9)))
    assert "no depth variable" in capsys.readouterr().err


def test_curvilinear_waterlevel_is_stored_as_float32(tmp_path, fake_curv, monkeypatch):
    seen = _spy_write(monkeypatch)
    _run_curv(tmp_path)
    assert seen and all(f.dtype == np.float32 for f in seen[0]["wl"])


def test_curvilinear_no_zeta_keeps_currents(tmp_path, fake_curv, capsys):
    ref = tmp_path / "ref"
    ref.mkdir()
    _run_curv(ref, waterlevel=False)
    assert not (ref / "t_wl_native.grb2").exists()
    fake_curv["kw"] = {"with_zeta": False}
    path, wl_ok = _run_curv(tmp_path)
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()
    assert "no usable zeta" in capsys.readouterr().err
    assert (tmp_path / "t_currents.grb2").read_bytes() == (ref / "t_currents.grb2").read_bytes()


def test_curvilinear_nowcast_missing_fails_fraction_rule_only_when_short(tmp_path, fake_curv):
    # nowcast file missing entirely: currents and water level both lose the
    # same 6 steps, so the fraction rule still holds.
    fake_curv["missing_kinds"] = ("nowcast",)
    path, wl_ok = _run_curv(tmp_path)
    assert path and wl_ok
    _check_pair(tmp_path, "t", list(range(1, 9)))


# ---------------------------------------------------------------- OFS main()


def _fake_main(monkeypatch, tmp_path, results, argv=()):
    models = {k: {"name": k, "cycles": ["06"]} for k in results}
    monkeypatch.setattr(ofs, "MODELS", models)
    monkeypatch.setattr(ofs, "CURVILINEAR_MODELS", {})
    monkeypatch.setattr(ofs, "_find_latest_cycle", lambda *a, **k: ("06", "s3"))
    seen = []

    def fake_process(mid, m, d, ch, out_dir, max_hour, source, waterlevel=True):
        seen.append((mid, waterlevel))
        res = results[mid]
        if res is None:
            return None, True
        p = os.path.join(out_dir, f"{mid}_currents.grb2")
        open(p, "wb").write(b"x")
        return p, res or not waterlevel  # as the real one: ok when not requested

    monkeypatch.setattr(ofs, "process_model", fake_process)
    monkeypatch.setattr(sys, "argv", ["generate_ofs_gribs.py", "--output-dir", str(tmp_path), *argv])
    return seen


def test_ofs_main_exit_codes(monkeypatch, tmp_path, capsys):
    seen = _fake_main(monkeypatch, tmp_path, {"a": True, "b": True})
    ofs.main()  # no exit: everything fine
    assert seen == [("a", True), ("b", True)]

    _fake_main(monkeypatch, tmp_path, {"a": True, "b": False})
    with pytest.raises(SystemExit) as e:
        ofs.main()
    assert e.value.code == 2
    assert "Water level failed for 1 model(s): b" in capsys.readouterr().err

    _fake_main(monkeypatch, tmp_path, {"a": None, "b": False})
    with pytest.raises(SystemExit) as e:
        ofs.main()
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "had data but failed to generate: a" in err and "Water level failed for 1" in err

    _fake_main(monkeypatch, tmp_path, {"a": None})
    with pytest.raises(SystemExit) as e:
        ofs.main()
    assert e.value.code == 1


def test_ofs_main_no_waterlevel_flag(monkeypatch, tmp_path):
    seen = _fake_main(monkeypatch, tmp_path, {"a": False}, argv=["--no-waterlevel"])
    ofs.main()  # wl_ok False would exit 2, but the flag is passed through
    assert seen == [("a", False)]


def test_ofs_main_model_can_opt_out_of_waterlevel(monkeypatch, tmp_path):
    seen = _fake_main(monkeypatch, tmp_path, {"a": False, "b": True})
    ofs.MODELS["a"]["waterlevel"] = False
    ofs.main()  # "a" would fail water level, but it is not requested for "a"
    assert seen == [("a", False), ("b", True)]


def test_only_models_that_opt_out_have_no_waterlevel():
    import nos_ofs
    assert all(m.get("waterlevel", True)
               for m in {**nos_ofs.MODELS, **nos_ofs.CURVILINEAR_MODELS}.values())


# ---------------------------------------------------------------------- CIOPS

CLAT, CLON = 14, 16
RUN_DATE, RUN_HOUR = "20261215", "06"


# netCDF-C is not thread-safe and process_domain downloads from a thread pool.
_NC_LOCK = threading.Lock()


def _nc_bytes(var, field, **kw):
    with _NC_LOCK:
        return _nc_bytes_unlocked(var, field, **kw)


def _nc_bytes_unlocked(var, field, *, lat=None, lon=None, fill=True, fill_value=1e20,
                       lat_valid=None):
    lat = 44.0 + 0.02 * np.arange(field.shape[0]) if lat is None else lat
    lon = -67.0 + 0.03 * np.arange(field.shape[1]) if lon is None else lon
    nc = netCDF4.Dataset("mem.nc", mode="w", memory=1 << 16)
    nc.createDimension("time", 1)
    nc.createDimension("latitude", len(lat))
    nc.createDimension("longitude", len(lon))
    latv = nc.createVariable("latitude", "f8", ("latitude",))
    if lat_valid:
        latv.valid_min, latv.valid_max = lat_valid
    latv[:] = lat
    nc.createVariable("longitude", "f8", ("longitude",))[:] = lon
    kw = {"fill_value": fill_value} if fill else {}
    v = nc.createVariable(var, "f4", ("time", "latitude", "longitude"), **kw)
    v.set_auto_mask(False)
    v[0] = np.where(np.isfinite(field), field, fill_value)
    mem = nc.close()
    return bytes(mem)


def _hour_from_url(url):
    return int(url.rsplit("_PT", 1)[1][:3])


CREGION = {
    "domain": "east", "name": "t", "bounds": {"min_lat": 43.9, "max_lat": 45.0,
                                               "min_lon": -67.1, "max_lon": -66.0},
    "pool_step": 1, "forecast_hours": 10, "vertical_datum": "model_native",
}


class FakeDatamart:
    def __init__(self, **kw):
        self.kw = kw
        self.gate = None
        self.missing = set()      # hours without an SSH file
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        h = _hour_from_url(url)
        wet = np.ones((CLAT, CLON), dtype=bool)
        wet[0, :2] = False
        wet[6:9, 6:9] = False
        rng = np.random.default_rng(h)
        if "SeaSfcHeight" in url:
            if h in self.missing:
                raise urllib_error(url)
            z = (self.kw.get("amp", 0.5) * np.sin(h / 2.0)
                 * (1 + 0.02 * np.arange(CLON))[None, :] * np.ones((CLAT, CLON)))
            z[~wet] = np.nan
            if self.kw.get("outlier") and h == 3:
                z[10, 10] = 50.0
            lat = lon = None
            if self.kw.get("dry_ssh"):
                z[~wet] = 9.0  # finite sea surface height where there are no currents
            if h in self.kw.get("nan_hours", ()):
                z[:] = np.nan
            if self.kw.get("shifted_lat"):
                lat = 44.0 + 0.02 * (1 + np.arange(CLAT))
            if self.kw.get("wrong_grid"):
                z = np.pad(z, ((0, 0), (0, 1)), constant_values=np.nan)
            if self.kw.get("unmasked_fill"):
                return _nc_bytes("sossheig", z, fill=False)
            if h == 3 and self.gate is not None:
                self.gate.wait(10)  # the domain's water level is given up meanwhile
            return _nc_bytes("sossheig", z, lat=lat, lon=lon,
                             lat_valid=self.kw.get("ssh_lat_valid"))
        u = rng.normal(size=(CLAT, CLON))
        u[~wet] = np.nan
        var = "vozocrtx" if "VelocityX" in url else "vomecrty"
        return _nc_bytes(var, u)


def urllib_error(url):
    import urllib.error
    return urllib.error.HTTPError(url, 404, "Not Found", {}, None)


def _locked(fn):
    def wrapper(*a, **k):
        with _NC_LOCK:
            return fn(*a, **k)
    return wrapper


@pytest.fixture
def datamart(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    fake = FakeDatamart()

    def install(**kw):
        fake.kw = kw
        return fake

    monkeypatch.setattr(ciops, "_fetch", fake)
    # The fake builds files in the download threads while the main thread
    # reads them; netCDF-C must not run in two threads at once.
    for name in ("_read_component", "_read_ssh"):
        monkeypatch.setattr(ciops, name, _locked(getattr(ciops, name)))
    monkeypatch.setattr(ciops, "REGIONS", {"t": dict(CREGION)})
    fake.install = install
    return fake


def _run_ciops(tmp_path, hours=None, **kw):
    hours = hours or list(range(1, 11))
    return ciops.process_domain("east", ["t"], RUN_DATE, RUN_HOUR, hours, str(tmp_path), **kw)


def test_ciops_writes_both_files(tmp_path, datamart):
    res = _run_ciops(tmp_path)
    path, wl_ok = res["t"]
    assert wl_ok and path == str(tmp_path / "t_currents.grb2")
    _check_pair(tmp_path, "t", list(range(1, 11)))
    assert any("SeaSfcHeight_Sfc" in u for u in datamart.urls)


def test_ciops_no_waterlevel_does_not_fetch_ssh_and_currents_identical(tmp_path, datamart):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _run_ciops(a)
    datamart.urls.clear()
    path, wl_ok = _run_ciops(b, waterlevel=False)["t"]
    assert wl_ok and not (b / "t_wl_native.grb2").exists()
    assert not any("SeaSfcHeight" in u for u in datamart.urls)
    assert (a / "t_currents.grb2").read_bytes() == (b / "t_currents.grb2").read_bytes()


def test_ciops_one_hour_without_ssh_passes_fraction_rule(tmp_path, datamart):
    datamart.missing = {4}
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert wl_ok
    cur, wl = _check_pair(tmp_path, "t", [1, 2, 3, 5, 6, 7, 8, 9, 10])
    assert sorted({m["step"] for m in cur}) == list(range(1, 11))


def test_ciops_all_ssh_missing_keeps_currents(tmp_path, datamart, capsys):
    ref = tmp_path / "ref"
    ref.mkdir()
    _run_ciops(ref, waterlevel=False)
    datamart.missing = set(range(1, 11))
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()
    assert (tmp_path / "t_currents.grb2").read_bytes() == (ref / "t_currents.grb2").read_bytes()
    assert "no water level for this domain" in capsys.readouterr().err


def test_ciops_grid_length_mismatch_drops_waterlevel_not_currents(tmp_path, datamart, capsys):
    ref = tmp_path / "ref"
    ref.mkdir()
    _run_ciops(ref, waterlevel=False)
    datamart.install(wrong_grid=True)
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()
    assert "differs from the velocity grid" in capsys.readouterr().err
    assert (tmp_path / "t_currents.grb2").read_bytes() == (ref / "t_currents.grb2").read_bytes()


def test_ciops_unmasked_1e20_fill_is_guarded(tmp_path, datamart):
    datamart.install(unmasked_fill=True)
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert wl_ok
    _, wl = _check_pair(tmp_path, "t", list(range(1, 11)))
    assert all(np.abs(m["vals"][m["ok"]]).max() < 1.0 for m in wl)


def test_ciops_real_outlier_is_left_to_the_12m_check(tmp_path, datamart, capsys):
    datamart.install(outlier=True)  # 50 m is below the 100 m fill guard
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()
    assert "exceeds 12.0 m" in capsys.readouterr().err


def test_ciops_pooled_region(tmp_path, datamart, monkeypatch):
    region = dict(CREGION, pool_step=2)
    monkeypatch.setattr(ciops, "REGIONS", {"t": region})
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert wl_ok
    _check_pair(tmp_path, "t", list(range(1, 11)))


def test_read_ssh_masks_fill_and_guard(tmp_path):
    z = np.array([[0.5, np.nan], [-1.0, 7.0]])
    lat, lon, arr = ciops._read_ssh(_nc_bytes("sossheig", z), "t")
    assert np.allclose(arr[np.isfinite(arr)], [0.5, -1.0, 7.0])
    big = np.array([[0.5, 1e20], [200.0, -150.0]])
    _, _, arr = ciops._read_ssh(_nc_bytes("sossheig", big, fill=False), "t")
    assert np.isfinite(arr).sum() == 1 and arr[0, 0] == pytest.approx(0.5)


def _fake_ciops_main(monkeypatch, tmp_path, wl_ok, argv=()):
    monkeypatch.setattr(ciops, "REGIONS", {"t": dict(CREGION)})
    monkeypatch.setattr(ciops, "find_latest_run", lambda *a, **k: (RUN_DATE, RUN_HOUR))
    seen = {}

    def fake_domain(domain, rids, rd, rh, hours, out_dir, waterlevel=True):
        seen["wl"] = waterlevel
        p = os.path.join(out_dir, "t_currents.grb2")
        open(p, "wb").write(b"x")
        return {"t": (p, wl_ok)}

    monkeypatch.setattr(ciops, "process_domain", fake_domain)
    monkeypatch.setattr(sys, "argv", ["g", "--output-dir", str(tmp_path), *argv])
    return seen


def test_ciops_main_exit_codes(monkeypatch, tmp_path, capsys):
    _fake_ciops_main(monkeypatch, tmp_path, True)
    ciops.main()
    _fake_ciops_main(monkeypatch, tmp_path, False)
    with pytest.raises(SystemExit) as e:
        ciops.main()
    assert e.value.code == 2
    assert "Water level failed for 1 region(s): t" in capsys.readouterr().err
    seen = _fake_ciops_main(monkeypatch, tmp_path, True, argv=["--no-waterlevel"])
    ciops.main()
    assert seen["wl"] is False


# ----------------------------------------------------------- shared pieces


def test_waterlevel_writer_needs_no_xarray():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import waterlevel_writer; "
            "assert 'xarray' not in sys.modules and 'copernicusmarine' not in sys.modules")
    subprocess.run([sys.executable, "-I", "-c", code, SCRIPT_DIR], check=True)


def test_cmems_common_reexports_the_writer():
    import cmems_common
    assert cmems_common.write_waterlevel is waterlevel_writer.write_waterlevel
    assert cmems_common._clip_to_currents is waterlevel_writer._clip_to_currents


def test_enough_wl_steps(capsys):
    assert waterlevel_writer.enough_wl_steps("t", {}, 9, 10)
    assert not waterlevel_writer.enough_wl_steps("t", {}, 8, 10)
    assert waterlevel_writer.enough_wl_steps("t", {"min_wl_step_fraction": 0.8}, 8, 10)
    assert not waterlevel_writer.enough_wl_steps("t", {}, 0, 10)
    assert "only 8 of 10" in capsys.readouterr().err


def test_wl_hour_usable():
    ok = np.ones((2, 2), bool)
    assert waterlevel_writer.wl_hour_usable({}, ok, ok)
    assert not waterlevel_writer.wl_hour_usable({}, ~ok, ok)  # nothing wet
    assert not waterlevel_writer.wl_hour_usable({}, ok, ~ok)  # no currents cell at all
    half = np.array([[True, False], [False, False]])
    assert waterlevel_writer.wl_hour_usable({"min_wet_fraction": 0.25}, half, ok)
    assert not waterlevel_writer.wl_hour_usable({}, half, ok)


def test_try_write_waterlevel_never_raises(tmp_path, capsys):
    arr = {"wl": [np.zeros((2, 2))], "wl_valid": [np.ones((2, 2), bool)], "hours": [0],
           "valid": [np.ones((2, 2), bool)]}
    assert waterlevel_writer.try_write_waterlevel("t", {"vertical_datum": "bogus"}, arr,
                                                  str(tmp_path)) is False
    assert "water level ERROR" in capsys.readouterr().err


# ------------------------------------------------------------ source configs


def test_ofs_configs():
    import nos_ofs
    allm = {**nos_ofs.MODELS, **nos_ofs.CURVILINEAR_MODELS}
    assert all(m["vertical_datum"] in DATUM_TAGS and m["vertical_datum"] == "model_native"
               for m in allm.values())
    lakes = {"leofs", "lmhofs", "loofs", "lsofs"}
    for mid, m in allm.items():
        assert (m.get("min_tidal_std_m") == 0.001) == (mid in lakes)
        assert (m.get("min_tidal_std_m") == 0.01) == (mid == "ngofs2")
        assert bool(m.get("clip_wl_to_currents")) == (mid in nos_ofs.CURVILINEAR_MODELS)


def test_ofs_catalog_does_not_leak_waterlevel_keys(capsys):
    import nos_ofs
    nos_ofs.main()
    # The collector prints [currents source, water-level source]; the currents
    # source must not carry any water-level key.
    currents = json.loads(capsys.readouterr().out)[0]
    out = json.dumps(currents)
    for key in ("vertical_datum", "min_tidal_std_m", "clip_wl_to_currents"):
        assert key not in out
    assert currents["id"] == "nos_ofs"


def test_ciops_configs_and_urls(capsys):
    import eccc_ciops
    assert all(r["vertical_datum"] == "model_native" for r in eccc_ciops.REGIONS.values())
    # velocity URLs are unchanged
    assert eccc_ciops.file_url("east", "20261215", "06", "X", 1) == (
        "https://dd.weather.gc.ca/20261215/WXO-DD/model_ciops/east/2km/06/001/"
        "20261215T06Z_MSC_CIOPS-East_SeaWaterVelocityX_DBS-0.5m_LatLon0.03x0.02_PT001H.nc")
    assert eccc_ciops.wl_file_url("salish-sea", "20261215", "06", 12) == (
        "https://dd.weather.gc.ca/20261215/WXO-DD/model_ciops/salish-sea/500m/06/012/"
        "20261215T06Z_MSC_CIOPS-SalishSea_SeaSfcHeight_Sfc_LatLon0.008x0.005_PT012H.nc")
    eccc_ciops.main()
    # [currents source, water-level source]: only the currents source is checked
    assert "vertical_datum" not in json.dumps(json.loads(capsys.readouterr().out)[0])


def test_ciops_ssh_on_cells_without_currents_does_not_leak(tmp_path, datamart):
    datamart.install(dry_ssh=True)
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert wl_ok
    _, wl = _check_pair(tmp_path, "t", list(range(1, 11)))
    assert all(np.abs(m["vals"][m["ok"]]).max() < 1.0 for m in wl)


def test_ciops_nan_ssh_hour_is_dropped_but_too_many_fail(tmp_path, datamart, capsys):
    datamart.install(nan_hours=(3,))
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert wl_ok
    _check_pair(tmp_path, "t", [1, 2, 4, 5, 6, 7, 8, 9, 10])
    assert "dropped 1 hour(s)" in capsys.readouterr().err
    other = tmp_path / "many"
    other.mkdir()
    datamart.install(nan_hours=(3, 4))
    path, wl_ok = _run_ciops(other)["t"]
    assert path and not wl_ok and not (other / "t_wl_native.grb2").exists()
    assert (other / "t_currents.grb2").read_bytes() == (tmp_path / "t_currents.grb2").read_bytes()


def test_ciops_shifted_ssh_axis_drops_waterlevel_not_currents(tmp_path, datamart, capsys):
    datamart.install(shifted_lat=True)
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()
    assert "differs from the velocity grid" in capsys.readouterr().err


def test_ciops_waterlevel_is_stored_as_float32(tmp_path, datamart, monkeypatch):
    seen = _spy_write(monkeypatch)
    _run_ciops(tmp_path)
    assert seen and all(f.dtype == np.float32 for f in seen[0]["wl"])


def test_ciops_different_masking_of_the_same_axis_is_not_a_mismatch(tmp_path, datamart):
    # The SSH latitude has a valid range that masks its end entries, the
    # velocity files do not: same coordinates, different mask.
    datamart.install(ssh_lat_valid=(44.05, 44.2))
    path, wl_ok = _run_ciops(tmp_path)["t"]
    assert wl_ok
    _check_pair(tmp_path, "t", list(range(1, 11)))


def test_ciops_stops_fetching_ssh_once_waterlevel_is_given_up(tmp_path, datamart, monkeypatch):
    import types
    gate = threading.Event()
    datamart.install(shifted_lat=True)
    datamart.gate = gate
    # One download worker, and the fetch of hour 3 waits until the main thread
    # has given up water level (it sets the domain's event): hours 1-3 can fetch
    # SSH, no later hour may.
    monkeypatch.setattr(ciops, "DOWNLOAD_WORKERS", 1)
    # Only Event is replaced; everything else of threading is forwarded.
    monkeypatch.setattr(ciops, "threading", types.SimpleNamespace(
        **{**vars(threading), "Event": lambda: gate}))
    path, wl_ok = _run_ciops(tmp_path, hours=list(range(1, 21)))["t"]
    assert path and not wl_ok
    ssh_hours = sorted(_hour_from_url(u) for u in datamart.urls if "SeaSfcHeight" in u)
    assert ssh_hours and max(ssh_hours) <= 3  # 3 only if the worker got there first


def test_ciops_breaker_limit():
    r = {}
    assert ciops.max_failed_ssh_hours([r], 48) == 5
    assert ciops.max_failed_ssh_hours([r], 10) == 2
    assert ciops.max_failed_ssh_hours([r, {"min_wl_step_fraction": 1.0}], 48) == 1
    assert ciops.max_failed_ssh_hours([{"min_wl_step_fraction": 0.5}], 10) == 6


def test_ciops_circuit_breaker_bounds_ssh_attempts_but_keeps_currents(tmp_path, datamart, monkeypatch, capsys):
    monkeypatch.setattr(ciops, "DOWNLOAD_WORKERS", 1)
    datamart.missing = set(range(1, 21))
    limit = ciops.max_failed_ssh_hours([CREGION], 20)
    assert limit == 3
    path, wl_ok = _run_ciops(tmp_path, hours=list(range(1, 21)))["t"]
    assert path and not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()
    ssh = [u for u in datamart.urls if "SeaSfcHeight" in u]
    assert len(ssh) == 2 * limit  # two attempts for each of the first `limit` hours
    assert f"failed for {limit} hours" in capsys.readouterr().err
    assert len({m["step"] for m in _decode(tmp_path / "t_currents.grb2")}) == 20


def test_ciops_scattered_ssh_failures_within_tolerance_still_write(tmp_path, datamart, monkeypatch):
    monkeypatch.setattr(ciops, "DOWNLOAD_WORKERS", 1)
    datamart.missing = {3, 11}  # 18 of 20 = 0.9, limit 3
    path, wl_ok = _run_ciops(tmp_path, hours=list(range(1, 21)))["t"]
    assert wl_ok
    _check_pair(tmp_path, "t", [h for h in range(1, 21) if h not in (3, 11)])


def test_ciops_checks_waterlevel_off_before_the_retry(tmp_path, monkeypatch):
    # wl_off set while an attempt is failing: the retry after the backoff must
    # not start another request.
    import types
    calls = []
    gate = threading.Event()

    def fake_fetch(url):
        calls.append(url)
        if "SeaSfcHeight" in url:
            gate.set()  # the domain gives up water level during this attempt
            raise OSError("down")
        return b""

    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(ciops, "REGIONS", {"t": dict(CREGION)})
    monkeypatch.setattr(ciops, "_fetch", fake_fetch)
    monkeypatch.setattr(ciops, "threading", types.SimpleNamespace(
        **{**vars(threading), "Event": lambda: gate}))
    monkeypatch.setattr(ciops, "_read_component", lambda *a: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError, match="stop"):
        ciops.process_domain("east", ["t"], RUN_DATE, RUN_HOUR, [1], str(tmp_path))
    assert len([u for u in calls if "SeaSfcHeight" in u]) == 1
