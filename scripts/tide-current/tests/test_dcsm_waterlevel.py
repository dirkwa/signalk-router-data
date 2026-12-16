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
    "ponded_filter": {"block": 16, "quantile": 20, "max_above_m": 0.3, "min_block_cells": 20,
                     "min_tidal_range_m": 0.3},
    "above_local_filter": {"window": 11, "max_above_m": 0.5, "min_neighbours": 3, "max_passes": 10},
    "min_wl_steps": NT,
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
        # Matroos does not mask dry cells in sep until they stand well above
        # the tide; until then they keep a stagnant level. Here a 2x2 flat is
        # pinned at 3 m, unmasked and finite, from +2 h on ...
        sep[2:, 7:9, 3:5] = 3.0
        mask = u.mask.copy()
        # ... and a second 2x2 flat is masked (fill value underneath).
        mask[2:, 4:6, 6:8] = True
        sep[mask] = -9999.0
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

    # From +2 h two 2x2 flats are dry, one masked in sep and one pinned at
    # 3 m (unmasked): water level is missing there although the currents (dry
    # velocity 0) are still defined, and never extends beyond the currents
    # mask. Everywhere it is defined it is the planar value: a pond leaking
    # into its neighbours would be off by far more than the tolerance.
    for m in wl[2:]:
        assert (cur_ok & ~m["ok"]).any()
        assert not (m["ok"] & ~cur_ok).any()
        assert np.isfinite(m["vals"][m["ok"]]).all()
    src = _src()
    for (r0, c0) in ((4, 6), (7, 3)):
        clat, clon = src["lat"][r0:r0 + 2, c0:c0 + 2].mean(), src["lon"][r0:r0 + 2, c0:c0 + 2].mean()
        d = np.hypot(lat_g - clat, lon_g - clon)
        j, i = np.unravel_index(d.argmin(), d.shape)
        assert cur_ok[j, i] and not wl[3]["ok"][j, i]
    for m, t in zip(wl[2:], range(2, NT)):
        np.testing.assert_allclose(m["vals"][m["ok"]], _eta(lon_g, lat_g, t)[m["ok"]], atol=0.05)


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


def test_refused_sep_field_falls_back_to_currents_only(tmp_path, monkeypatch):
    """A non-NetCDF answer to the 3-field request retries the chunk once with
    velu,velv, immediately (no normal retry budget, no sleep), and drops sep."""
    calls = []

    def fake_fetch(analysis, bounds, t0, t1, dest, timeout_s, fields="velu,velv,sep"):
        calls.append(fields)
        if "sep" in fields:
            raise gen.NotNetCDF("not a NetCDF file: 'unknown field sep'")
        open(dest, "wb").write(b"x")

    monkeypatch.setattr(gen, "_fetch_chunk", fake_fetch)
    monkeypatch.setattr(gen.time, "sleep", lambda s: pytest.fail("must not wait"))
    src = _src(with_sep=False)

    class FakeDs:
        analysis_time = ANALYSIS.strftime("%Y-%m-%d %H:%M:%S GMT")

        def __init__(self, *_):
            self.variables = {"velu", "velv", "x", "y", "time"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def set_auto_mask(self, _):
            pass

        def __contains__(self, k):
            return k in self.variables

        def __getitem__(self, k):
            if k == "y":
                return src["lat"]
            if k == "x":
                return src["lon"]
            if k == "time":
                class T:
                    units = "minutes since 1970-01-01 00:00:00"

                    def __getitem__(self, _):
                        return src["time"]
                return T()
            return {"velu": src["velu"], "velv": src["velv"]}[k]

    monkeypatch.setattr(gen.netCDF4, "Dataset", FakeDs)
    out = gen.download_region(RID, ANALYSIS, REGION["bounds"], 3, str(tmp_path),
                              gen.time.monotonic() + 600)
    assert calls == ["velu,velv,sep", "velu,velv"]
    assert out["sep"] is None and out["velu"].shape[0] == NT


def test_too_few_steps_skips_waterlevel(tmp_path):
    path, wl_ok = gen.process_region(RID, REGION, _src(), ANALYSIS, SLOTS[:NT - 1], str(tmp_path))
    assert not wl_ok
    assert (tmp_path / "t_currents.grb2").exists() and not (tmp_path / "t_wl_native.grb2").exists()


def test_unreadable_sep_in_later_chunk_keeps_currents(tmp_path, monkeypatch):
    """sep that fails to read in the second chunk drops water level only;
    velu/velv of every chunk are still loaded."""
    monkeypatch.setattr(gen, "CHUNK_HOURS", 2)
    monkeypatch.setattr(gen, "_fetch_chunk",
                        lambda analysis, bounds, t0, t1, dest, timeout_s, fields="": open(dest, "wb").write(b"x"))
    src = _src()
    opened = []

    class FakeDs:
        analysis_time = ANALYSIS.strftime("%Y-%m-%d %H:%M:%S GMT")
        variables = {"velu", "velv", "sep", "x", "y", "time"}

        def __init__(self, *_):
            opened.append(1)
            self.n = len(opened)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def set_auto_mask(self, _):
            pass

        def __contains__(self, k):
            return k in self.variables

        def __getitem__(self, k):
            if k == "y":
                return src["lat"]
            if k == "x":
                return src["lon"]
            if k == "time":
                class T:
                    units = "minutes since 1970-01-01 00:00:00"

                    def __getitem__(self, _):
                        return src["time"]
                return T()
            if k == "sep":
                if self.n == 2:
                    class Bad:
                        def __getitem__(self, _):
                            raise RuntimeError("NetCDF: HDF error")
                    return Bad()
                return src["sep"]
            return {"velu": src["velu"], "velv": src["velv"]}[k]

    monkeypatch.setattr(gen.netCDF4, "Dataset", FakeDs)
    out = gen.download_region(RID, ANALYSIS, REGION["bounds"], 3, str(tmp_path),
                              gen.time.monotonic() + 600)
    assert len(opened) == 2
    assert out["sep"] is None
    assert out["velu"].shape[0] == 2 * src["velu"].shape[0]


def test_above_local_filter_applied_per_step_before_check(tmp_path, monkeypatch):
    calls = []
    real = gen.mask_above_local

    def spy(field, valid, **cfg):
        out, n = real(field, valid, **cfg)
        calls.append((cfg, n))
        return out, n

    monkeypatch.setattr(gen, "mask_above_local", spy)
    _run(tmp_path, _src())
    assert len(calls) == NT
    assert all(c == REGION["above_local_filter"] for c, _ in calls)


def test_above_local_filter_removes_spike_cells(tmp_path):
    # A patch 0.8 m above its surroundings that moves with the tide: the pond
    # filter (loosened here so it cannot act) and the stagnation rule keep it;
    # only the above-local filter can drop it.
    def spiked(lon, lat, t):
        sep = _eta(lon, lat, t)
        sep[7:9, 3:5] += 0.8
        return sep

    loose = dict(REGION["ponded_filter"], max_above_m=50.0)
    cfg_off = dict(REGION["above_local_filter"], max_above_m=100.0)
    on, off = tmp_path / "on", tmp_path / "off"
    on.mkdir(), off.mkdir()
    base = dict(REGION, ponded_filter=loose)
    gen.process_region(RID, dict(base, above_local_filter=cfg_off), _src(sep_fn=spiked), ANALYSIS, SLOTS, str(off))
    gen.process_region(RID, base, _src(sep_fn=spiked), ANALYSIS, SLOTS, str(on))
    a = _decode(on / "t_wl_native.grb2")
    b = _decode(off / "t_wl_native.grb2")
    assert all((x["ok"] <= y["ok"]).all() for x, y in zip(a, b))  # never makes a cell valid
    assert any(x["ok"].sum() < y["ok"].sum() for x, y in zip(a, b))
    lats, lons = gen.target_axes(REGION["bounds"], 0.005, 0.005)
    lon_g, lat_g = np.meshgrid(lons, lats)
    # the dropped cells are missing in the file, were valid and ~0.5 m+ high without the filter
    for x, y, t in zip(a, b, range(NT)):
        gone = y["ok"] & ~x["ok"]
        if gone.any():
            assert not x["ok"][gone].any()
            assert (y["vals"][gone] - _eta(lon_g, lat_g, t)[gone] > 0.4).all()
    # cells away from the patch are untouched
    far = (np.hypot(lat_g - 53.075, lon_g - 5.035) > 0.04)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x["ok"][far], y["ok"][far])


def test_dcsm_waterlevel_description():
    import rws_dcsm
    wl = rws_dcsm.build_source  # currents source; the water-level one comes from emit
    from catalog_waterlevel import emit
    out = emit(wl(), rws_dcsm.REGIONS, rws_dcsm.GITHUB_RELEASE_BASE, True, rws_dcsm.WATERLEVEL_ATTRIBUTION)
    desc = next(s for s in out if s["type"] == "grib2-waterlevel")["description"]
    assert "Not for official navigation" in desc and "CC0" in desc
