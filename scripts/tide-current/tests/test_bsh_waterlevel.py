# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Offline tests for generate_bsh_waterlevel.py: synthetic HBM NetCDF chunks
and synthetic BSH currents GRIBs served by a fake FTP."""

import os
import shutil
from datetime import datetime, timedelta, timezone

import eccodes as ec
import netCDF4
import numpy as np
import pytest

import datum_vocab
import generate_bsh_waterlevel as gen
import grib2_writer as gw
import bsh_currents

RUN = datetime(2026, 12, 16, 6, tzinfo=timezone.utc)
STAMP = "2026121606"
EPOCH = datetime(1900, 1, 1)

# HBM grid: ascending 54.00 + 0.01 k, 8.00 + 0.02 i (stored lat-descending, as BSH does)
NLAT, NLON = 20, 25
HBM_LAT = 54.0 + 0.01 * np.arange(NLAT)
HBM_LON = 8.0 + 0.02 * np.arange(NLON)
# Currents window (south-west corner at HBM cell j=5, i=5)
WIN = {"lat0": 54.05, "lon0": 8.10, "inc_lat": 0.01, "inc_lon": 0.02, "nj": 8, "ni": 10}


def tide(t_hours, amp=1.0):
    return amp * np.sin(2 * np.pi * t_hours / 12.42)


def hbm_field(t_hours, amp=1.0, dry=None):
    """(NLAT, NLON) ascending lat; NaN on land (columns 0-5, the window's
    column 0 is land as in the currents) and on `dry` cells."""
    jj, ii = np.meshgrid(np.arange(NLAT), np.arange(NLON), indexing="ij")
    f = tide(t_hours, amp) + 0.01 * jj - 0.005 * ii
    f[:, :6] = np.nan
    if dry is not None:
        f[dry] = np.nan
    return f


def write_chunk(path, h0, *, amp=1.0, units="m", gap=False, lat=None):
    lat = HBM_LAT if lat is None else lat
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", NLON)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 1900-01-01 00:00:00 UTC"
        la = ds.createVariable("lat", "f8", ("lat",))
        lo = ds.createVariable("lon", "f8", ("lon",))
        la[:] = lat[::-1]
        lo[:] = HBM_LON
        e = ds.createVariable("elev", "i2", ("time", "lat", "lon"), fill_value=-9999)
        e.scale_factor = 0.001
        e.add_offset = 0.0
        e.units = units
        steps = []
        for i in range(gen.STEPS_PER_CHUNK):
            minutes = 60 * h0 + 15 * (i + 1) + (15 if gap and i == 10 else 0)
            th = minutes / 60
            vt = RUN.replace(tzinfo=None) + timedelta(minutes=minutes)
            steps.append((vt - EPOCH).total_seconds() / 86400)
            f = hbm_field(th, amp)
            f = f[::-1]
            e[i] = np.ma.array(np.nan_to_num(f), mask=np.isnan(f))
        t[:] = steps


def write_currents(path, win=WIN, *, mask_change=False, extra_land=()):
    nj, ni = win["nj"], win["ni"]
    valid = np.ones((nj, ni), dtype=bool)
    valid[:, 0] = False  # land, as in the HBM field
    for j, i in extra_land:  # land in the currents only: water level there is clipped
        valid[j, i] = False
    hours = [0, 1, 2]
    u = [np.full((nj, ni), 0.3) for _ in hours]
    vu = [valid.copy() for _ in hours]
    if mask_change:
        vu[2][3, 3] = False
    gw.encode_grib2(win["lat0"], win["lon0"], win["inc_lat"], win["inc_lon"], ni, nj,
                    u, u, vu, vu, hours, 20261216, 0, path, bits_per_value=12)


class FakeFtp:
    """Directories are local folders: elev_<grid>/ and the basin folder Nordsee/."""

    def __init__(self, root):
        self.root = root
        self.list_calls = 0
        self.after_fetch = None

    def _dir(self, url):
        return os.path.join(self.root, url.rstrip("/").rsplit("/", 1)[-1])

    def list(self, url):
        self.list_calls += 1
        d = self._dir(url)
        return {n: os.path.getsize(os.path.join(d, n)) for n in sorted(os.listdir(d))}

    def fetch(self, url, dest):
        d, name = url.rsplit("/", 1)
        shutil.copy(os.path.join(self._dir(d), name), dest)
        if self.after_fetch:
            self.after_fetch(name)


def make_server(root, *, hours=12, grids=("ku",), stamp=STAMP, **chunk_kw):
    for g in grids:
        d = os.path.join(root, f"elev_{g}")
        os.makedirs(d, exist_ok=True)
        for h0 in range(0, hours, gen.CHUNK_HOURS):
            write_chunk(os.path.join(d, gen.chunk_name(g, stamp, h0)), h0, **chunk_kw)
    os.makedirs(os.path.join(root, "Nordsee"), exist_ok=True)
    write_currents(os.path.join(root, "Nordsee", "Current_t1_2026121600_00.grb2"))
    return FakeFtp(root)


@pytest.fixture
def regions(monkeypatch):
    """Two synthetic regions on the ku grid plus an Elbe-like one without water level."""
    regs = [
        {"region_id": "r1", "bsh_code": "t1", "basin": "Nordsee"},
        {"region_id": "r2", "bsh_code": "t2", "basin": "Nordsee"},
        {"region_id": "elbe", "bsh_code": "El", "basin": "Elbe"},
    ]
    cfg = {"vertical_datum": "model_native", "clip_wl_to_currents": True, "hbm_grid": "ku"}
    monkeypatch.setattr(bsh_currents, "REGIONS", regs)
    monkeypatch.setattr(bsh_currents, "WATERLEVEL_REGIONS", {
        "r1": dict(cfg), "r2": dict(cfg), "elbe": {**cfg, "waterlevel": False}})
    monkeypatch.setattr(gen, "_utcnow", lambda: RUN + timedelta(hours=8))
    return regs


# --- listing / run selection ------------------------------------------------------

def test_parse_list():
    lines = [
        "-rw-r--r--   1 ftp ftp  1993464 Dec 16 11:52 BSHHBMNOKU_WATERLEVEL_ku_2026121606-000-006.nc",
        "drwxr-xr-x   2 ftp ftp     4096 Dec 16 11:52 sub",
        "-rw-r--r--   1 ftp ftp        0 Dec 16 12:47 x.nc",
        "garbage",
    ]
    assert gen.parse_list(lines) == {
        "BSHHBMNOKU_WATERLEVEL_ku_2026121606-000-006.nc": 1993464, "x.nc": 0}


def _listing(grid, stamp, hours, sizes=None):
    out = {gen.chunk_name(grid, stamp, h0): 100 for h0 in range(0, hours, 6)}
    out.update(sizes or {})
    return out


def test_select_run_complete():
    lst = {"ku": _listing("ku", STAMP, 12), "noku": _listing("noku", STAMP, 12)}
    stamp, names = gen.select_run(lst, ["ku", "noku"], 12)
    assert stamp == STAMP and names["ku"] == [gen.chunk_name("ku", STAMP, 0), gen.chunk_name("ku", STAMP, 6)]


def test_select_run_newest_stamp_only_and_leftovers_ignored():
    old = _listing("ku", "2026121600", 12)
    lst = {"ku": {**old, **_listing("ku", STAMP, 12)}}
    assert gen.select_run(lst, ["ku"], 12)[0] == STAMP
    # newest stamp is incomplete: refused, the older complete run is NOT used
    lst = {"ku": {**old, gen.chunk_name("ku", STAMP, 0): 100}}
    with pytest.raises(gen.RunNotReady, match="missing"):
        gen.select_run(lst, ["ku"], 12)


def test_select_run_empty_or_missing_chunk():
    with pytest.raises(gen.RunNotReady, match="empty"):
        gen.select_run({"ku": _listing("ku", STAMP, 12, {gen.chunk_name("ku", STAMP, 6): 0})}, ["ku"], 12)
    with pytest.raises(gen.RunNotReady, match="missing"):
        gen.select_run({"ku": _listing("ku", STAMP, 12), "noku": _listing("noku", STAMP, 6)},
                       ["ku", "noku"], 12)
    with pytest.raises(gen.RunNotReady, match="no water-level"):
        gen.select_run({"ku": {"other.txt": 3}}, ["ku"], 12)


def test_fetch_run_refuses_rewritten_run(tmp_path, regions):
    ftp = make_server(str(tmp_path / "srv"))
    target = os.path.join(str(tmp_path / "srv"), "elev_ku", gen.chunk_name("ku", STAMP, 0))

    def rewrite(name):
        if name.endswith("-006-012.nc"):  # after the last chunk: BSH starts rewriting chunk 0
            with open(target, "ab") as f:
                f.write(b"x")
    ftp.after_fetch = rewrite
    with pytest.raises(gen.RunNotReady, match="changed while downloading"):
        gen.fetch_run(ftp, ["ku"], 12, str(tmp_path / "work"))


def test_fetch_run_refuses_old_run(tmp_path, regions, monkeypatch):
    ftp = make_server(str(tmp_path / "srv"))
    monkeypatch.setattr(gen, "_utcnow", lambda: RUN + timedelta(hours=gen.MAX_RUN_AGE_H + 1))
    with pytest.raises(gen.RunNotReady, match="old"):
        gen.fetch_run(ftp, ["ku"], 12, str(tmp_path / "work"))


def test_fetch_retries_once_after_delay(tmp_path, regions):
    root = str(tmp_path / "srv")
    ftp = make_server(root, hours=6)  # second chunk not there yet
    slept = []

    def sleep(s):
        slept.append(s)
        write_chunk(os.path.join(root, "elev_ku", gen.chunk_name("ku", STAMP, 6)), 6)
    stamp, paths = gen.fetch_run_with_retry(ftp, ["ku"], 12, str(tmp_path / "w"), 5, sleep=sleep)
    assert slept == [5] and stamp == STAMP and len(paths["ku"]) == 2


# --- reading HBM ---------------------------------------------------------------------

def test_read_hourly_full_hours_ascending(tmp_path):
    paths = []
    for h0 in (0, 6):
        p = str(tmp_path / f"c{h0}.nc")
        write_chunk(p, h0)
        paths.append(p)
    lat, lon, hours, stack = gen.read_hourly(paths, RUN)
    assert hours == list(range(1, 13))
    assert np.allclose(lat, HBM_LAT) and np.allclose(lon, HBM_LON)
    assert stack.shape == (12, NLAT, NLON)
    np.testing.assert_allclose(stack[2], hbm_field(3.0), atol=6e-4, equal_nan=True)
    assert np.isnan(stack[:, :, 0]).all()


@pytest.mark.parametrize("kw, match", [
    ({"gap": True}, "time axis"),
    ({"units": "cm"}, "units"),
])
def test_read_hourly_rejects_bad_chunk(tmp_path, kw, match):
    p = str(tmp_path / "c.nc")
    write_chunk(p, 0, **kw)
    with pytest.raises(ValueError, match=match):
        gen.read_hourly([p], RUN)


def test_read_hourly_rejects_changing_axes(tmp_path):
    a, b = str(tmp_path / "a.nc"), str(tmp_path / "b.nc")
    write_chunk(a, 0)
    write_chunk(b, 6, lat=HBM_LAT + 0.001)
    with pytest.raises(ValueError, match="differ"):
        gen.read_hourly([a, b], RUN)


# --- currents grid ---------------------------------------------------------------------

def test_newest_currents_file():
    lst = {"Current_db_2026121500_00.grb2": 5, "Current_db_2026121600_00.grb2": 5,
           "Current_db_2026121600_01.grb2": 5, "Current_idb_2026121700_00.grb2": 5,
           "Current_db_2026121700_00.grb2": 0, "Current_db_2026121600_00.grb2.bz2": 5}
    assert gen.newest_currents_file(lst, "db") == "Current_db_2026121600_00.grb2"
    assert gen.newest_currents_file(lst, "no") is None


def test_read_currents_grid(tmp_path):
    p = str(tmp_path / "c.grb2")
    write_currents(p)
    cg = gen.read_currents_grid(p)
    assert (cg["nj"], cg["ni"], cg["messages"]) == (8, 10, 6)
    assert cg["lat0"] == pytest.approx(54.05) and cg["inc_lon"] == pytest.approx(0.02)
    assert not cg["mask"][:, 0].any() and cg["mask"][:, 1:].all()


def test_read_currents_grid_refuses_changing_mask(tmp_path):
    p = str(tmp_path / "c.grb2")
    write_currents(p, mask_change=True)
    with pytest.raises(gen.GridMismatch, match="mask"):
        gen.read_currents_grid(p)


def _cg(**kw):
    return {**WIN, "mask": np.ones((WIN["nj"], WIN["ni"]), bool), **kw}


def test_crop_window_exact_and_rounded_increments():
    assert gen.crop_window(HBM_LAT, HBM_LON, _cg())[:2] == (5, 5)
    # BSH rounds increments to 1e-6 deg: a small drift along the row is accepted
    j0, i0, off = gen.crop_window(HBM_LAT, HBM_LON, _cg(inc_lat=0.010001, inc_lon=0.020002))
    assert (j0, i0) == (5, 5) and 0 < off < gen.GRID_TOL_CELLS


@pytest.mark.parametrize("kw", [
    {"lat0": 54.055},                 # half a cell off
    {"inc_lon": 0.021},               # a different grid spacing
    {"nj": NLAT},                     # does not fit
    {"lon0": 8.10 + 0.02 * 16},       # ni 10 from i0 16 runs past the edge
])
def test_crop_window_refuses_mismatch(kw):
    with pytest.raises(gen.GridMismatch):
        gen.crop_window(HBM_LAT, HBM_LON, _cg(**kw))


def test_crop_window_wraps_longitude():
    lon = -4.0 + 0.08 * np.arange(NLON)
    cg = _cg(lon0=360.0 - 4.0 + 0.08 * 3, inc_lon=0.08)
    assert gen.crop_window(HBM_LAT, lon, cg)[:2] == (5, 3)


# --- per region: checks and output ---------------------------------------------------

def _hbm(amp=1.0, n=12, dry_at=None):
    fields = []
    for h in range(1, n + 1):
        dry = None
        if dry_at and h in dry_at:
            dry = np.zeros((NLAT, NLON), bool)
            dry[5:9, 6:15] = True  # the southern half of the window's water
        fields.append(hbm_field(float(h), amp, dry))
    return HBM_LAT, HBM_LON, list(range(1, n + 1)), np.stack(fields).astype(np.float32)


def _cfg(**kw):
    return {"vertical_datum": "model_native", "clip_wl_to_currents": True, "hbm_grid": "ku", **kw}


def test_region_written_on_the_currents_grid(tmp_path):
    p = str(tmp_path / "c.grb2")
    write_currents(p)
    cg = gen.read_currents_grid(p)
    assert gen.region_waterlevel("r1", _cfg(), cg, _hbm(), RUN, str(tmp_path))
    out = tmp_path / datum_vocab.wl_filename("r1", "model_native")
    assert out.name == "r1_wl_native.grb2"
    with open(p, "rb") as f:
        h = ec.codes_grib_new_from_file(f)
        cur_keys = {k: ec.codes_get(h, k) for k in gen.GRID_KEYS}
        ec.codes_release(h)
    ref = _hbm()[3][:, 5:13, 5:15]
    steps = []
    with open(out, "rb") as f:
        while (h := ec.codes_grib_new_from_file(f)) is not None:
            assert (ec.codes_get(h, "discipline"), ec.codes_get(h, "parameterCategory"),
                    ec.codes_get(h, "parameterNumber"), ec.codes_get(h, "bitsPerValue")) == (10, 3, 1, 12)
            assert (ec.codes_get(h, "dataDate"), ec.codes_get(h, "dataTime")) == (20261216, 600)
            assert {k: ec.codes_get(h, k) for k in gen.GRID_KEYS} == cur_keys
            step = int(ec.codes_get(h, "endStep"))
            steps.append(step)
            bm = np.asarray(ec.codes_get_array(h, "bitmap"), bool).reshape(8, 10)
            vals = ec.codes_get_values(h).reshape(8, 10)
            assert not bm[:, 0].any()  # currents land stays missing
            np.testing.assert_allclose(vals[bm], ref[step - 1][bm], atol=0.004)
            ec.codes_release(h)
    assert steps == list(range(1, 13))


def test_dry_cells_stay_missing_and_wet_floor(tmp_path):
    p = str(tmp_path / "c.grb2")
    write_currents(p)
    cg = gen.read_currents_grid(p)
    hbm = _hbm(dry_at={4, 5})  # two hours with half of the window dry
    # default 0.9 floor: those two hours are dropped (10 of 12 < 90%) -> no file
    assert not gen.region_waterlevel("r1", _cfg(), cg, hbm, RUN, str(tmp_path))
    assert not (tmp_path / "r1_wl_native.grb2").exists()
    # a Wadden-style floor keeps them, dry cells missing
    assert gen.region_waterlevel("r1", _cfg(min_wet_fraction=0.05), cg, hbm, RUN, str(tmp_path))
    with open(tmp_path / "r1_wl_native.grb2", "rb") as f:
        for _ in range(4):
            h = ec.codes_grib_new_from_file(f)
            bm = np.asarray(ec.codes_get_array(h, "bitmap"), bool).reshape(8, 10)
            step = int(ec.codes_get(h, "endStep"))
            ec.codes_release(h)
    assert step == 4
    assert not bm[0:4].any() and bm[4:8, 1:10].all() and not bm[:, 0].any()


def test_cells_outside_currents_mask_are_clipped(tmp_path):
    p = str(tmp_path / "c.grb2")
    write_currents(p, extra_land=[(0, 1), (0, 2)])
    cg = gen.read_currents_grid(p)
    assert gen.region_waterlevel("r1", _cfg(), cg, _hbm(), RUN, str(tmp_path))
    with open(tmp_path / "r1_wl_native.grb2", "rb") as f:
        h = ec.codes_grib_new_from_file(f)
        bm = np.asarray(ec.codes_get_array(h, "bitmap"), bool).reshape(8, 10)
        ec.codes_release(h)
    assert not bm[0, 1] and not bm[0, 2] and bm[0, 3]


def test_baltic_floor(tmp_path):
    p = str(tmp_path / "c.grb2")
    write_currents(p)
    cg = gen.read_currents_grid(p)
    calm = _hbm(amp=0.02)
    assert not gen.region_waterlevel("b", _cfg(), cg, calm, RUN, str(tmp_path))
    assert gen.region_waterlevel("b", _cfg(min_tidal_std_m=bsh_currents.BALTIC_MIN_TIDAL_STD_M),
                                 cg, calm, RUN, str(tmp_path))
    frozen = _hbm(amp=0.0)
    frozen[3][:] = 0.25
    assert not gen.region_waterlevel("f", _cfg(min_tidal_std_m=bsh_currents.BALTIC_MIN_TIDAL_STD_M),
                                     cg, frozen, RUN, str(tmp_path))


# --- end to end ----------------------------------------------------------------------------

def test_main_writes_all_and_skips_elbe(tmp_path, regions):
    ftp = make_server(str(tmp_path / "srv"))
    shutil.copy(os.path.join(str(tmp_path / "srv"), "Nordsee", "Current_t1_2026121600_00.grb2"),
                os.path.join(str(tmp_path / "srv"), "Nordsee", "Current_t2_2026121500_00.grb2"))
    out = tmp_path / "out"
    gen.main(["--output-dir", str(out), "--forecast-hours", "12", "--work-dir", str(tmp_path / "w")],
             ftp=ftp, sleep=lambda s: None)
    assert sorted(os.listdir(out)) == ["r1_wl_native.grb2", "r2_wl_native.grb2"]


def test_main_exit_2_when_one_region_fails(tmp_path, regions):
    ftp = make_server(str(tmp_path / "srv"))  # no Current_t2 file listed
    with pytest.raises(SystemExit) as e:
        gen.main(["--output-dir", str(tmp_path / "out"), "--forecast-hours", "12"],
                 ftp=ftp, sleep=lambda s: None)
    assert e.value.code == 2
    assert os.listdir(tmp_path / "out") == ["r1_wl_native.grb2"]


def test_main_exit_2_on_grid_mismatch(tmp_path, regions):
    root = str(tmp_path / "srv")
    ftp = make_server(root)
    write_currents(os.path.join(root, "Nordsee", "Current_t2_2026121600_00.grb2"),
                   {**WIN, "lat0": 54.055})
    with pytest.raises(SystemExit) as e:
        gen.main(["--output-dir", str(tmp_path / "out"), "--forecast-hours", "12"],
                 ftp=ftp, sleep=lambda s: None)
    assert e.value.code == 2
    assert os.listdir(tmp_path / "out") == ["r1_wl_native.grb2"]


def test_main_exit_1_when_run_incomplete(tmp_path, regions):
    ftp = make_server(str(tmp_path / "srv"), hours=6)
    slept = []
    with pytest.raises(SystemExit) as e:
        gen.main(["--output-dir", str(tmp_path / "out"), "--forecast-hours", "12"],
                 ftp=ftp, sleep=slept.append)
    assert e.value.code == 1 and slept == [gen.DEFAULT_RETRY_DELAY_S]
    assert os.listdir(tmp_path / "out") == []


@pytest.mark.parametrize("argv", [["--forecast-hours", "10"], ["--regions", "nope"],
                                  ["--regions", "elbe"]])
def test_main_bad_arguments(tmp_path, regions, argv):
    with pytest.raises(SystemExit) as e:
        gen.main(argv + ["--output-dir", str(tmp_path / "o")], ftp=FakeFtp(str(tmp_path)))
    assert e.value.code not in (0, None)


# --- region config ----------------------------------------------------------------------------

def test_waterlevel_config_covers_every_region():
    ids = [r["region_id"] for r in bsh_currents.REGIONS]
    assert set(bsh_currents.WATERLEVEL_REGIONS) == set(ids)
    for r in bsh_currents.REGIONS:
        cfg = bsh_currents.WATERLEVEL_REGIONS[r["region_id"]]
        assert cfg["vertical_datum"] in datum_vocab.DATUM_TAGS
        if r["basin"] == bsh_currents.BASIN_ELBE:
            assert cfg["waterlevel"] is False
        else:
            assert cfg.get("waterlevel", True) is True
            assert cfg["hbm_grid"] == ("noku" if r["bsh_code"] in ("no", "ba") else "ku")
        if r["basin"] == bsh_currents.BASIN_OSTSEE:
            assert cfg["min_tidal_std_m"] == bsh_currents.BALTIC_MIN_TIDAL_STD_M
    assert len(gen.waterlevel_regions()) == 12


# --- release notes ------------------------------------------------------------------------------

def test_release_notes():
    import bsh_waterlevel_release_notes as notes
    out = notes.notes()
    rows = [l for l in out.splitlines() if l.startswith("| ")]
    assert len(rows) == 1 + len(bsh_currents.REGIONS)
    assert len({l.count("|") for l in rows}) == 1
    assert out.count("_wl_native.grb2](") == 12
    assert out.count("no HBM water-level grid for the Elbe") == 4
    assert f"{bsh_currents.WATERLEVEL_RELEASE_BASE}/north_sea_wl_native.grb2" in out
    assert "NOT chart datum" in out and "CC BY 4.0" in out and "not an official BSH" in out
    assert notes.FORECAST_HOURS == gen.DEFAULT_FORECAST_HOURS


def test_workflow_matches_generator():
    wf = open(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".github", "workflows",
                           "generate-bsh-waterlevel.yml"), encoding="utf-8").read()
    assert bsh_currents.WATERLEVEL_RELEASE_TAG in wf
    assert "generate_bsh_waterlevel.py" in wf and "bsh_waterlevel_release_notes.py" in wf


@pytest.mark.parametrize("ready", [True, False])
def test_main_removes_its_temp_dir_but_keeps_work_dir(tmp_path, regions, monkeypatch, ready):
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    os.makedirs(tmp_path / "tmp")
    ftp = make_server(str(tmp_path / "srv"), hours=12 if ready else 6)
    shutil.copy(os.path.join(str(tmp_path / "srv"), "Nordsee", "Current_t1_2026121600_00.grb2"),
                os.path.join(str(tmp_path / "srv"), "Nordsee", "Current_t2_2026121600_00.grb2"))
    args = ["--output-dir", str(tmp_path / "out"), "--forecast-hours", "12"]
    try:
        gen.main(args, ftp=ftp, sleep=lambda s: None)
    except SystemExit as e:
        assert not ready and e.code == 1
    assert os.listdir(tmp_path / "tmp") == []
    if ready:
        gen.main(args + ["--work-dir", str(tmp_path / "w")], ftp=ftp, sleep=lambda s: None)
        assert sorted(os.listdir(tmp_path / "w")) == [
            "Current_t1_2026121600_00.grb2", "Current_t2_2026121600_00.grb2", "ku"]
