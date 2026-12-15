# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Offline tests for the DCSM water-level path on a small synthetic
curvilinear grid: static land mask in velu, hourly-changing dry mask in sep."""

from datetime import datetime, timezone

import eccodes as ec
import numpy as np
import pytest

import generate_dcsm_gribs as gen
import grib2_writer as gw

ANALYSIS = datetime(2026, 12, 15, 6, tzinfo=timezone.utc)
NT, NR, NC = 8, 10, 12
RID = "t"
REGION = {
    "name": "t", "bounds": {"min_lat": 53.0, "max_lat": 53.09, "min_lon": 5.0, "max_lon": 5.11},
    "target_res_lat_deg": 0.005, "target_res_lon_deg": 0.005, "bits_per_value": 12,
    "vertical_datum": "model_native", "min_wet_fraction": 0.5,
    "forecast_hours": NT - 1,
}
SLOTS = [(i, i) for i in range(NT)]


def _eta(lon, lat, t):
    """Planar in lon/lat, so linear interpolation reproduces it exactly."""
    return np.sin(t) + 0.5 * (lon - 5.0) + 0.3 * (lat - 53.0)


def _src(with_sep=True, sep_fn=_eta):
    rr, cc = np.meshgrid(np.arange(NR), np.arange(NC), indexing="ij")
    lat = 53.0 + 0.01 * rr + 0.001 * cc  # slightly sheared, still a regular mesh
    lon = 5.0 + 0.01 * cc - 0.001 * rr
    land = np.zeros((NR, NC), dtype=bool)
    land[:, 0] = True  # static land column
    rng = np.random.default_rng(5)
    u = np.ma.array(rng.normal(size=(NT, NR, NC)), mask=np.broadcast_to(land, (NT, NR, NC)).copy())
    v = np.ma.array(rng.normal(size=(NT, NR, NC)), mask=u.mask.copy())
    u[:, 4:6, 6:8] = 0.0  # dry cells keep velocity exactly 0
    v[:, 4:6, 6:8] = 0.0
    src = {"lat": lat, "lon": lon, "analysis": (ANALYSIS - gen.EPOCH).total_seconds() / 60.0,
           "time": (ANALYSIS - gen.EPOCH).total_seconds() / 60.0 + 60.0 * np.arange(NT),
           "velu": u, "velv": v, "sep": None}
    if with_sep:
        sep = np.stack([sep_fn(lon, lat, t) for t in range(NT)])
        mask = u.mask.copy()
        mask[2:, 4:6, 6:8] = True  # a 2x2 flat dries from +2 h on
        src["sep"] = np.ma.array(sep, mask=mask)
    return src


def _decode(path):
    msgs = []
    with open(path, "rb") as f:
        while (gid := ec.codes_grib_new_from_file(f)) is not None:
            try:
                ec.codes_set(gid, "missingValue", gw.MISSING_VALUE)
                ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
                msgs.append({
                    "step": ec.codes_get(gid, "stepRange"),
                    "cat": ec.codes_get(gid, "parameterCategory"),
                    "par": ec.codes_get(gid, "parameterNumber"),
                    "bits": ec.codes_get(gid, "bitsPerValue"),
                    "vals": ec.codes_get_values(gid).reshape(nj, ni),
                    "ok": ec.codes_get_array(gid, "bitmap").reshape(nj, ni).astype(bool),
                })
            finally:
                ec.codes_release(gid)
    return msgs


def _run(tmp_path, src, **kw):
    return gen.process_region(RID, REGION, src, ANALYSIS, SLOTS, str(tmp_path), **kw)


def test_writes_both_files_and_currents_unchanged(tmp_path):
    with_dir, without_dir, nosep_dir = (tmp_path / n for n in ("a", "b", "c"))
    for d in (with_dir, without_dir, nosep_dir):
        d.mkdir()
    path, wl_ok = _run(with_dir, _src())
    assert wl_ok and path == str(with_dir / "t_currents.grb2")
    assert (with_dir / "t_wl_native.grb2").exists()
    _run(without_dir, _src(), waterlevel=False)
    assert not (without_dir / "t_wl_native.grb2").exists()
    _, wl_ok = _run(nosep_dir, _src(with_sep=False))
    assert not wl_ok and not (nosep_dir / "t_wl_native.grb2").exists()
    ref = (without_dir / "t_currents.grb2").read_bytes()
    assert (with_dir / "t_currents.grb2").read_bytes() == ref
    assert (nosep_dir / "t_currents.grb2").read_bytes() == ref


def test_waterlevel_messages_and_values(tmp_path):
    _run(tmp_path, _src())
    cur = _decode(tmp_path / "t_currents.grb2")
    wl = _decode(tmp_path / "t_wl_native.grb2")
    assert len(wl) == NT and len(cur) == 2 * NT
    assert all((m["cat"], m["par"], m["bits"]) == (3, 1, 12) for m in wl)
    assert [int(m["step"]) for m in wl] == list(range(NT))

    lats, lons = gen.target_axes(REGION["bounds"], 0.005, 0.005)
    lon_g, lat_g = np.meshgrid(lons, lats)
    # Hour 0 has no dry cell: water level is defined exactly where currents
    # are, with the planar value (4 mm packing step).
    cur_ok = cur[0]["ok"]
    np.testing.assert_array_equal(wl[0]["ok"], cur_ok)
    np.testing.assert_allclose(wl[0]["vals"][cur_ok], _eta(lon_g, lat_g, 0)[cur_ok], atol=0.005)

    # From +2 h a 2x2 flat is dry: water level is missing there although the
    # currents (dry velocity 0) are still defined, and never extends beyond
    # the currents mask. Where it is defined it is still the planar value.
    for m in wl[2:]:
        assert (cur_ok & ~m["ok"]).any()
        assert not (m["ok"] & ~cur_ok).any()
        assert np.isfinite(m["vals"][m["ok"]]).all()
    src = _src()
    clat, clon = src["lat"][4:6, 6:8].mean(), src["lon"][4:6, 6:8].mean()
    d = np.hypot(lat_g - clat, lon_g - clon)
    j, i = np.unravel_index(d.argmin(), d.shape)
    assert cur_ok[j, i] and not wl[3]["ok"][j, i]
    # Away from the flat the value is still the planar one.
    far = wl[3]["ok"] & (d > 0.03)
    assert far.any()
    np.testing.assert_allclose(wl[3]["vals"][far], _eta(lon_g, lat_g, 3)[far], atol=0.005)


def test_failed_check_keeps_currents(tmp_path):
    flat = _src(sep_fn=lambda lon, lat, t: np.zeros_like(lon))  # no tidal signal
    path, wl_ok = _run(tmp_path, flat)
    assert not wl_ok
    assert (tmp_path / "t_currents.grb2").exists() and not (tmp_path / "t_wl_native.grb2").exists()


def test_sep_mask_must_cover_land(tmp_path):
    src = _src()
    src["sep"].mask[:, 3, 0] = False  # sep claims a wet value on a velu land cell
    _, wl_ok = _run(tmp_path, src)
    assert not wl_ok and not (tmp_path / "t_wl_native.grb2").exists()


def test_main_exit_2_when_waterlevel_fails(tmp_path, monkeypatch):
    srcs = {"flat": _src(sep_fn=lambda lon, lat, t: np.zeros_like(lon)), "ok": _src()}
    monkeypatch.setattr(gen, "REGIONS", {"t": REGION})
    monkeypatch.setattr(gen, "pick_run", lambda cycles, wanted=None: ANALYSIS)
    monkeypatch.setattr(gen, "download_region", lambda *a, **k: srcs["flat"])
    monkeypatch.setattr("sys.argv", ["g", "--output-dir", str(tmp_path / "x"), "--forecast-hours", str(NT - 1)])
    with pytest.raises(SystemExit) as e:
        gen.main()
    assert e.value.code == 2
    assert (tmp_path / "x" / "t_currents.grb2").exists()
    assert not (tmp_path / "x" / "t_wl_native.grb2").exists()

    monkeypatch.setattr(gen, "download_region", lambda *a, **k: srcs["ok"])
    monkeypatch.setattr("sys.argv", ["g", "--output-dir", str(tmp_path / "y"), "--forecast-hours", str(NT - 1)])
    gen.main()  # no SystemExit
    assert (tmp_path / "y" / "t_wl_native.grb2").exists()
