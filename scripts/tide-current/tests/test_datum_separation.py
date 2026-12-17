# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""LAT separation grids: the committed list, the catalog source and the water-level
files' datum_conversions it gives, the MSL-LAT surface and the grid maths."""

import copy
import importlib
import json
import os
import re
import sys

import pytest

import datum_separation as ds
import generate_index as gi
from datum_vocab import DATUM_TAGS

HERE = os.path.dirname(os.path.abspath(__file__))
TC = os.path.abspath(os.path.join(HERE, ".."))
SOURCES_DIR = os.path.join(TC, "sources")
if SOURCES_DIR not in sys.path:
    sys.path.insert(0, SOURCES_DIR)

SURFACE = os.path.abspath(os.path.join(TC, "..", "..", "datums", "msl-lat.gz"))
# Collectors whose water levels have a separation grid for every region.
WITH_GRIDS = {"cmems_ibi": "model_native", "cmems_nws": "model_native",
              "cmems_med": "model_native", "noaa_stofs": "msl"}


def collector_output(name, capsys):
    importlib.import_module(name).main()
    return json.loads(capsys.readouterr().out)


def manifest():
    return ds.load()


# --- the committed list -----------------------------------------------------------

def test_committed_grids_are_well_formed():
    grids = manifest()["grids"]
    assert grids
    keys = [(g["currents_source_id"], g["region_id"], g["from_datum"]) for g in grids]
    assert len(keys) == len(set(keys))
    for g in grids:
        assert g["to_datum"] == "lat" and g["datum_method"] == "tide_model_grid"
        assert g["filename"] == (f"{g['region_id']}_sep_{DATUM_TAGS[g['from_datum']]}_lat_"
                                 f"{g['sha256'][:12]}.grb2")
        assert re.fullmatch(r"[0-9a-f]{64}", g["sha256"]) and g["size_bytes"] > 0
        b = g["bounds"]
        assert -90 <= b["min_lat"] < b["max_lat"] <= 90 and -180 <= b["min_lon"] < b["max_lon"] <= 180
        # a model level needs the model's MDT, a level about MSL does not
        assert (g["mdt"] is not None) == (g["from_datum"] == "model_native")


@pytest.mark.parametrize("name", sorted(WITH_GRIDS))
def test_every_waterlevel_file_points_at_its_grid(name, capsys):
    cur, wl = collector_output(name, capsys)
    grids = {(g["currents_source_id"], g["region_id"]): g for g in manifest()["grids"]}
    for f in wl["files"]:
        g = grids[(cur["id"], f["region_id"])]
        assert g["from_datum"] == WITH_GRIDS[name]
        assert f["datum_conversions"] == [
            {"to_datum": "lat", "source_id": ds.SOURCE_ID, "region_id": f["region_id"]}]
    assert gi.check_cross_source([cur, wl, ds.source()]) == ([cur, wl, ds.source()], [])


def test_no_grid_without_its_waterlevel_file(capsys):
    emitted = set()
    for name in WITH_GRIDS:
        cur, wl = collector_output(name, capsys)
        emitted |= {(cur["id"], f["region_id"], f["vertical_datum"]) for f in wl["files"]}
    for g in manifest()["grids"]:
        assert (g["currents_source_id"], g["region_id"], g["from_datum"]) in emitted


def test_other_waterlevel_files_have_no_conversions(capsys):
    _, wl = collector_output("cmems_bal", capsys)
    assert all("datum_conversions" not in f for f in wl["files"])


# --- conversions and the catalog source -------------------------------------------

def test_conversions_need_source_region_and_datum():
    m = {"grids": [{"currents_source_id": "s", "region_id": "r", "from_datum": "msl",
                    "to_datum": "lat"}]}
    assert ds.conversions_for("s", "r", "msl", m) == [
        {"to_datum": "lat", "source_id": ds.SOURCE_ID, "region_id": "r"}]
    assert ds.conversions_for("other", "r", "msl", m) == []
    assert ds.conversions_for("s", "r2", "msl", m) == []
    assert ds.conversions_for("s", "r", "model_native", m) == []


def test_source_validates_and_credits_its_inputs():
    src = ds.source()
    assert gi.validate_source(src, "lat_separation") == []
    assert src["type"] == gi.SEPARATION_TYPE and src["update_check"]["method"] == "sha256"
    assert len(src["files"]) == len(manifest()["grids"])
    for f in src["files"]:
        assert f["url"] == f"{ds.RELEASE_BASE}/{f['filename']}"
    assert manifest()["surface_attribution"] in src["description"]
    assert "Generated using E.U. Copernicus Marine Service Information" in src["description"]
    for doi in ds._CMEMS_DOI.values():
        assert doi in src["description"]


def test_cmems_credit_only_with_a_cmems_grid():
    m = copy.deepcopy(manifest())
    m["grids"] = [g for g in m["grids"] if g["currents_source_id"] == "noaa_stofs"]
    src = ds.source(m)
    assert "Copernicus" not in src["description"]
    assert gi.validate_source(src, "t") == []


def test_no_source_without_grids(tmp_path, capsys, monkeypatch):
    assert ds.load(str(tmp_path / "missing.json")) == {"grids": []}
    assert ds.source({"grids": []}) is None
    monkeypatch.setattr(ds, "MANIFEST", str(tmp_path / "missing.json"))
    assert collector_output("lat_separation", capsys) == []


def test_publish_off_drops_source_and_pointers_together(capsys, monkeypatch):
    monkeypatch.setattr(ds, "PUBLISH_TO_CATALOG", False)
    assert collector_output("lat_separation", capsys) == []
    cur, wl = collector_output("cmems_ibi", capsys)
    assert all("datum_conversions" not in f for f in wl["files"])
    assert gi.check_cross_source([cur, wl]) == ([cur, wl], [])


@pytest.mark.parametrize("released", [None, "0"])
def test_unreleased_drops_source_and_pointers_together(released, capsys, monkeypatch):
    if released is None:
        monkeypatch.delenv(ds.RELEASED_ENV, raising=False)
    else:
        monkeypatch.setenv(ds.RELEASED_ENV, released)
    assert collector_output("lat_separation", capsys) == []
    _, wl = collector_output("cmems_ibi", capsys)
    assert all("datum_conversions" not in f for f in wl["files"])


def test_missing_names_the_grids_not_released():
    names = [g["filename"] for g in manifest()["grids"]]
    assert ds.missing(names) == []
    assert ds.missing(names[1:] + ["other.grb2"]) == names[:1]
    assert ds.missing([]) == names


# --- the MSL-LAT surface -----------------------------------------------------------

@pytest.mark.parametrize("lat,lon,expected", [
    (-22.27, 166.44, 0.96),    # Noumea (Shom RAM)
    (48.38, -4.49, 4.10),      # Brest (Shom BathyElli)
    (43.37, -8.40, 1.82),      # A Coruna
])
def test_surface_values(lat, lon, expected):
    np = pytest.importorskip("numpy")
    import msl_lat_surface
    _, grids = msl_lat_surface.read(SURFACE)
    got = msl_lat_surface.separation(grids, np.array([lat]), np.array([lon]))[0]
    assert got == pytest.approx(expected, abs=0.05)


def test_fallback_takes_the_nearest_corner_of_the_whole_window():
    np = pytest.importorskip("numpy")
    import msl_lat_surface
    grid = {"lat0": 0.0, "lon0": 0.0, "di": 1.0, "dj": 1.0, "ni": 10, "nj": 10}
    values = np.full((10, 10), np.nan)
    # query at x=4.9, y=4.0, its corners empty: (3, 6) in the inner ring is
    # 2.76 cells away, (7, 4) in the outer ring only 2.1
    values[6, 3] = 1.0
    values[4, 7] = 2.0
    got = msl_lat_surface._sample_grid(grid, values, np.array([4.0]), np.array([4.9]))
    assert got[0] == 2.0


def test_surface_has_no_value_inland():
    np = pytest.importorskip("numpy")
    import msl_lat_surface
    _, grids = msl_lat_surface.read(SURFACE)
    assert np.isnan(msl_lat_surface.separation(grids, np.array([23.0]), np.array([10.0]))[0])


def test_surface_rejects_other_files(tmp_path):
    pytest.importorskip("numpy")
    import gzip

    import msl_lat_surface
    p = tmp_path / "x.gz"
    p.write_bytes(gzip.compress(b"NOTMSLLAT" + b"\0" * 64))
    with pytest.raises(ValueError):
        msl_lat_surface.read(str(p))


# --- the grids ---------------------------------------------------------------------

def test_separation_subtracts_the_mdt():
    np = pytest.importorskip("numpy")
    pytest.importorskip("eccodes")
    pytest.importorskip("xarray")
    import generate_datum_separation as gds
    import msl_lat_surface
    _, grids = msl_lat_surface.read(SURFACE)
    lats, lons = np.array([[48.38]]), np.array([[-4.49]])
    s = gds.separation_grid(lats, lons, grids)
    # level_lat = zos + (MSL-LAT - MDT): zos 0.3 on an MDT of -0.4 is 0.7 above MSL
    assert gds.separation_grid(lats, lons, grids, np.array([[-0.4]]))[0, 0] == \
        pytest.approx(s[0, 0] + 0.4)


def test_mdt_at_picks_the_cell_and_leaves_outside_out(tmp_path):
    np = pytest.importorskip("numpy")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("eccodes")
    import generate_datum_separation as gds
    # north-to-south rows, as some static files have them
    lat = np.array([45.0, 44.5, 44.0])
    lon = np.array([-5.0, -4.5, -4.0])
    mdt = np.arange(9, dtype=np.float32).reshape(3, 3)
    mdt[0, 0] = np.nan
    path = tmp_path / "mdt.nc"
    xr.Dataset({"mdt": (("latitude", "longitude"), mdt)},
               coords={"latitude": lat, "longitude": lon}).to_netcdf(path)
    got = gds.mdt_at(str(path), np.array([44.1, 44.9, 44.6, 40.0]),
                     np.array([-4.1, -4.9, -4.4, -4.5]))
    assert got[0] == 8 and np.isnan(got[1]) and got[2] == 4 and np.isnan(got[3])


def test_grid_round_trip_is_reproducible(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("eccodes")
    pytest.importorskip("xarray")
    import generate_datum_separation as gds
    grid = {"lat0": 40.0, "lon0": 350.5, "inc_lat": 0.5, "inc_lon": 0.25, "ni": 4, "nj": 3}
    sep = np.array([[1.0, 2.0, np.nan, 0.5], [1.5, -0.25, 3.0, 4.0], [2.25, 1.0, 1.0, np.nan]])
    a, b = tmp_path / "a.grb2", tmp_path / "b.grb2"
    gds.write_grid(str(a), grid, sep)
    gds.write_grid(str(b), grid, sep)
    assert a.read_bytes() == b.read_bytes()
    g2, lats, lons, valid = gds.read_grid(str(a))
    assert {k: g2[k] for k in ("ni", "nj")} == {"ni": 4, "nj": 3}
    assert lons[0, 0] == pytest.approx(-9.5) and lats[2, 0] == pytest.approx(41.0)
    assert (valid == np.isfinite(sep)).all()


def test_compare_names_every_difference(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("eccodes")
    pytest.importorskip("xarray")
    import generate_datum_separation as gds

    def grid(rid, sha):
        return {"region_id": rid, "from_datum": "msl", "filename": f"{rid}_{sha}", "sha256": sha}

    old = {"surface_attribution": "A", "grids": [grid("a", "1"), grid("b", "2")]}
    new = {"surface_attribution": "A", "grids": [grid("a", "9"), grid("c", "3")]}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(old))
    diffs = gds.compare(new, str(p))
    assert len(diffs) == 3 and {d.split(" ")[0] for d in diffs} == {"a", "b", "c"}
    assert gds.compare(old, str(p)) == []
    # a build of some regions is compared with their grids only
    assert gds.compare({"surface_attribution": "A", "grids": [grid("a", "1")]}, str(p), {"a"}) == []


def test_version_problems_need_the_same_version_everywhere():
    pytest.importorskip("numpy")
    pytest.importorskip("eccodes")
    pytest.importorskip("xarray")
    import generate_datum_separation as gds
    m = {"static": "x_static", "version": "202511", "water_level": "x-ssh_2D_PT1H-m"}

    def listing(*names):
        return [f"native/P/{n}/" for n in names]

    ok = listing("x_static_202311", "x_static_202511", "x-ssh_2D_PT1H-m_202511", "other_202611")
    assert gds.version_problems(m, ok) == []
    assert len(gds.version_problems(m, ok + listing("x_static_202611"))) == 1
    assert len(gds.version_problems(m, ok + listing("x-ssh_2D_PT1H-m_202611"))) == 1
    assert len(gds.version_problems(m, listing("x_static_202511"))) == 1
    assert all(gds.mdt_url(c).endswith(c["file"]) for c in gds.CMEMS_MDT.values())
