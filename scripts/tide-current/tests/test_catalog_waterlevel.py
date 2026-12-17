# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Water-level catalog entries: builder, collectors, and the other consumers of
the index (OpenCPN catalog, coverage maps). Stdlib code only: the collectors run
without numpy, no network."""

import copy
import importlib
import json
import os
import subprocess
import sys

import pytest

import catalog_waterlevel as cw
import datum_separation
import datum_vocab
import generate_index as gi
import source_type_labels as stl

HERE = os.path.dirname(os.path.abspath(__file__))
TC = os.path.abspath(os.path.join(HERE, ".."))
SOURCES_DIR = os.path.join(TC, "sources")
COMMITTED_INDEX = os.path.abspath(os.path.join(TC, "..", "..", "tide-current-index.json"))
if SOURCES_DIR not in sys.path:
    sys.path.insert(0, SOURCES_DIR)

WL_COLLECTORS = ["cmems_ibi", "cmems_nws", "cmems_med", "cmems_bal", "nos_ofs", "eccc_ciops", "norkyst",
                 "rws_dcsm"]
ALL_COLLECTORS = WL_COLLECTORS
# Collectors of water levels on another datum (STOFS: msl) and of the LAT
# separation grids, which the index needs for the water-level files'
# datum_conversions to resolve.
INDEX_COLLECTORS = ALL_COLLECTORS + ["noaa_stofs", "lat_separation"]
EXPECTED_WL_FILES = {"cmems_ibi": 4, "cmems_nws": 12, "cmems_med": 10, "cmems_bal": 10,
                     "nos_ofs": 15, "eccc_ciops": 9, "norkyst": 4, "rws_dcsm": 2}
VOLATILE = ("last_checked", "generated")


def strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [strip_volatile(i) for i in obj]
    return obj


def run_collector(name, capsys):
    mod = importlib.import_module(name)
    mod.main()
    return json.loads(capsys.readouterr().out)


def regions_of(mod):
    if hasattr(mod, "CURVILINEAR_MODELS"):
        return {**mod.MODELS, **mod.CURVILINEAR_MODELS}
    return mod.REGIONS


# --- datum vocabulary -----------------------------------------------------

def test_vocabulary_tables_are_consistent():
    assert set(datum_vocab.DATUM_TAGS) == set(datum_vocab.DATUM_S100) == set(datum_vocab.METHODS_FOR_DATUM)
    assert datum_vocab.DATUM_TAGS["model_native"] == "native"
    assert datum_vocab.DATUM_TAGS["chs_cd"] == "cd"
    for datum, methods in datum_vocab.METHODS_FOR_DATUM.items():
        assert methods and set(methods) <= set(datum_vocab.DATUM_METHODS)
    # raw is for model_native only, and model_native takes nothing else
    assert [d for d, m in datum_vocab.METHODS_FOR_DATUM.items() if "raw" in m] == ["model_native"]
    assert datum_vocab.METHODS_FOR_DATUM["model_native"] == ("raw",)
    assert len(set(datum_vocab.DATUM_TAGS.values())) == len(datum_vocab.DATUM_TAGS)


def test_waterlevel_reexports_vocabulary():
    pytest.importorskip("numpy")
    import waterlevel
    assert waterlevel.DATUM_TAGS is datum_vocab.DATUM_TAGS
    assert waterlevel.wl_filename is datum_vocab.wl_filename
    assert waterlevel.METHODS_FOR_DATUM is datum_vocab.METHODS_FOR_DATUM


# --- no numpy ----------------------------------------------------------------

def test_catalog_code_imports_and_runs_without_numpy():
    code = r'''
import io, json, runpy, sys, contextlib
sys.modules["numpy"] = None
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/sources")
import datum_vocab, catalog_waterlevel, generate_index, source_type_labels
import currents_release_notes, ofs_release_notes, generate_coverage_geojson
import bsh_waterlevel_release_notes
bsh_waterlevel_release_notes.notes()
sizes = {}
for name in sys.argv[2:]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runpy.run_path(sys.argv[1] + "/sources/" + name + ".py", run_name="__main__")
    sizes[name] = len(json.loads(buf.getvalue()))
print(json.dumps(sizes))
'''
    r = subprocess.run([sys.executable, "-c", code, TC, *INDEX_COLLECTORS],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    sizes = json.loads(r.stdout)
    assert sizes == {**{k: 2 for k in WL_COLLECTORS}, "noaa_stofs": 2, "lat_separation": 1}


# --- builder ------------------------------------------------------------------

ATTR = "Attribution text here."


def toy_currents():
    return {
        "id": "toy", "source": "src", "type": "grib2", "contributor": "C", "url": "https://u",
        "name": "Surface Current Forecasts — Toy Sea (Prov)",
        "description": "Gridded currents (https://github.com/marcelrv/signalk-router-data). "
                       "Currents-only sentence.",
        "tags": ["grib2", "ocean-currents", "daily"],
        "region": {"name": "Toy", "bounding_box": {}, "boundary_geometry": {}},
        "update_check": {"method": "expiry", "max_age_hours": 12, "last_checked": ""},
        "files": [
            {"region_id": "a", "name": "A", "description": "da", "type": "forecast",
             "boundary_geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
             "url_template": "https://r/a_currents.grb2", "forecast_hours": [0], "cycle_hours": ["03"]},
            {"region_id": "b", "name": "B", "description": "db", "type": "forecast",
             "boundary_geometry": {"type": "Polygon", "coordinates": [[[2, 2], [3, 2], [3, 3], [2, 3], [2, 2]]]},
             "url_template": "https://r/b_currents.grb2", "forecast_hours": [0], "cycle_hours": ["03"]},
        ],
    }


def test_builder_fields():
    cur = toy_currents()
    before = copy.deepcopy(cur)
    wl = cw.waterlevel_source(cur, {"a": {"vertical_datum": "model_native"},
                                    "b": {"vertical_datum": "model_native"}}, "https://r/", ATTR)
    assert cur == before                      # input untouched
    assert wl["id"] == "toy_waterlevel" and wl["type"] == "grib2-waterlevel"
    assert wl["quantity"] == "water_level" and wl["units"] == "m"
    assert wl["currents_source_id"] == "toy"
    assert wl["vertical_datum"] == "model_native" and wl["datum_method"] == "raw"
    assert wl["name"] == "Water Level Forecasts — Toy Sea (Prov)"
    assert "NOT chart datum" in wl["description"] and "charted depths" in wl["description"]
    assert ATTR in wl["description"] and "Currents-only sentence" not in wl["description"]
    assert all(cw._NOT_CHART_DATUM in f["description"] for f in wl["files"])
    assert {"water-level", "model-datum"} <= set(wl["tags"]) and "ocean-currents" not in wl["tags"]
    assert wl["update_check"] == cur["update_check"] and wl["update_check"] is not cur["update_check"]
    assert [f["region_id"] for f in wl["files"]] == ["a", "b"]
    f = wl["files"][0]
    assert f["url_template"] == "https://r/a_wl_native.grb2"
    assert f["currents_region_id"] == "a" and f["vertical_datum"] == "model_native"
    assert f["datum_method"] == "raw" and f["cycle_hours"] == ["03"] and f["forecast_hours"] == [0]
    assert wl["region"]["bounding_box"] == {"min_lat": 0, "min_lon": 0, "max_lat": 3, "max_lon": 3}
    assert gi.validate_source(wl, "t") == []
    kept, errs = gi.check_cross_source([cur, wl])
    assert errs == [] and len(kept) == 2


def test_builder_skips_waterlevel_false_and_unknown_regions():
    cur = toy_currents()
    wl = cw.waterlevel_source(cur, {"a": {"vertical_datum": "model_native", "waterlevel": False},
                                    "b": {"vertical_datum": "model_native"},
                                    "zzz": {"vertical_datum": "model_native"}}, "https://r", ATTR)
    assert [f["region_id"] for f in wl["files"]] == ["b"]
    assert wl["region"]["bounding_box"]["min_lat"] == 2
    assert cw.waterlevel_source(cur, {"a": {"vertical_datum": "model_native", "waterlevel": False}},
                                "https://r", ATTR) is None
    assert cw.waterlevel_source(cur, {}, "https://r", ATTR) is None


def test_builder_rejects_bad_datum_config():
    cur = toy_currents()
    with pytest.raises(ValueError):
        cw.waterlevel_source(cur, {"a": {"vertical_datum": "bogus"}}, "https://r", ATTR)
    with pytest.raises(ValueError):
        cw.waterlevel_source(cur, {"a": {"vertical_datum": "lat"}}, "https://r", ATTR)  # no method
    with pytest.raises(ValueError):
        cw.waterlevel_source(cur, {"a": {"vertical_datum": "model_native", "datum_method": "model_mdt"}},
                             "https://r", ATTR)


def test_builder_mixed_datums_per_file_no_source_default():
    cur = toy_currents()
    wl = cw.waterlevel_source(cur, {"a": {"vertical_datum": "model_native"},
                                    "b": {"vertical_datum": "lat", "datum_method": "official_grid"}},
                              "https://r", ATTR)
    assert "vertical_datum" not in wl and "datum_method" not in wl
    assert [f["url_template"] for f in wl["files"]] == ["https://r/a_wl_native.grb2", "https://r/b_wl_lat.grb2"]
    assert gi.validate_source(wl, "t") == []


# --- collectors ---------------------------------------------------------------

@pytest.mark.parametrize("name", WL_COLLECTORS)
def test_collector_emits_currents_and_waterlevel(name, capsys):
    out = run_collector(name, capsys)
    assert [s["type"] for s in out] == ["grib2", "grib2-waterlevel"]
    cur, wl = out
    assert wl["id"] == f"{cur['id']}_waterlevel" and wl["currents_source_id"] == cur["id"]
    assert len(wl["files"]) == EXPECTED_WL_FILES[name]
    cur_regions = {f["region_id"] for f in cur["files"]}
    for f in wl["files"]:
        assert f["url_template"].endswith("_wl_native.grb2")
        assert f["currents_region_id"] in cur_regions
        assert f["url_template"].rsplit("/", 1)[1] == f"{f['currents_region_id']}_wl_native.grb2"
    assert gi.validate_source(wl, name) == [] and gi.validate_source(cur, name) == []
    assert gi.check_cross_source(out + [datum_separation.source()])[1] == []


def test_dcsm_emits_waterlevel(capsys):
    import rws_dcsm
    assert rws_dcsm.PUBLISH_WATERLEVEL_TO_CATALOG is True
    out = run_collector("rws_dcsm", capsys)
    assert [s["type"] for s in out] == ["grib2", "grib2-waterlevel"]
    wl = out[1]
    assert wl["id"] == "rws_dcsm_waterlevel" and wl["currents_source_id"] == "rws_dcsm"
    assert [f["url_template"].rsplit("/", 1)[1] for f in wl["files"]] == [
        "dcsm_wadden_wl_native.grb2", "dcsm_delta_wl_native.grb2"]
    assert all(f["vertical_datum"] == "model_native" for f in wl["files"])
    assert "CC0" in wl["description"]


@pytest.mark.parametrize("name", WL_COLLECTORS)
def test_flag_off_emits_only_currents(name, monkeypatch, capsys):
    mod = importlib.import_module(name)
    monkeypatch.setattr(mod, "PUBLISH_WATERLEVEL_TO_CATALOG", False)
    out = run_collector(name, capsys)
    assert [s["type"] for s in out] == ["grib2"]


@pytest.mark.parametrize("name", WL_COLLECTORS)
def test_publish_off_emits_nothing(name, monkeypatch, capsys):
    mod = importlib.import_module(name)
    monkeypatch.setattr(mod, "PUBLISH_TO_CATALOG", False)
    assert run_collector(name, capsys) == []


def test_collector_flags():
    for name in WL_COLLECTORS:
        assert importlib.import_module(name).PUBLISH_WATERLEVEL_TO_CATALOG is True
    # BSH has no water level and no flag
    src = open(os.path.join(SOURCES_DIR, "bsh_currents.py"), encoding="utf-8").read()
    assert "PUBLISH_WATERLEVEL_TO_CATALOG" not in src


def test_region_with_waterlevel_false_is_omitted(monkeypatch, capsys):
    import norkyst
    regions = {rid: dict(r) for rid, r in norkyst.REGIONS.items()}
    skipped = next(iter(regions))
    regions[skipped]["waterlevel"] = False
    monkeypatch.setattr(norkyst, "REGIONS", regions)
    cur, wl = run_collector("norkyst", capsys)
    assert skipped in [f["region_id"] for f in cur["files"]]       # currents unchanged
    assert skipped not in [f["region_id"] for f in wl["files"]]
    assert len(wl["files"]) == len(regions) - 1


def test_region_with_waterlevel_false_everywhere_gives_no_source(monkeypatch, capsys):
    import norkyst
    monkeypatch.setattr(norkyst, "REGIONS",
                        {rid: {**r, "waterlevel": False} for rid, r in norkyst.REGIONS.items()})
    out = run_collector("norkyst", capsys)
    assert [s["type"] for s in out] == ["grib2"]


def test_waterlevel_filenames_match_region_config():
    """Every advertised file name is what the generator writes for that region's datum."""
    for name in WL_COLLECTORS:
        mod = importlib.import_module(name)
        for rid, r in regions_of(mod).items():
            assert datum_vocab.wl_filename(rid, r["vertical_datum"]) == f"{rid}_wl_native.grb2"


@pytest.mark.parametrize("name", ALL_COLLECTORS)
def test_emit_leaves_currents_source_unchanged(name, monkeypatch, capsys):
    """The printed currents source is the collector's own, untouched by the water-level code."""
    mod = importlib.import_module(name)
    seen = []
    real = cw.emit

    def spy(src, *a, **kw):
        before = copy.deepcopy(src)
        out = real(src, *a, **kw)
        assert out and out[0] is src and src == before
        seen.append(src)
        return out
    monkeypatch.setattr(mod, "emit", spy)
    out = run_collector(name, capsys)
    assert len(seen) == 1 and out[0] == seen[0]


@pytest.mark.parametrize("name", ALL_COLLECTORS)
def test_emit_not_reached_when_publish_off(name, monkeypatch, capsys):
    mod = importlib.import_module(name)
    monkeypatch.setattr(mod, "PUBLISH_TO_CATALOG", False)
    monkeypatch.setattr(mod, "emit", lambda *a, **k: pytest.fail("emit called"))
    assert run_collector(name, capsys) == []


@pytest.mark.parametrize("name", ALL_COLLECTORS)
def test_waterlevel_description_has_attribution(name, capsys, monkeypatch):
    mod = importlib.import_module(name)
    assert mod.WATERLEVEL_ATTRIBUTION
    monkeypatch.setattr(mod, "PUBLISH_WATERLEVEL_TO_CATALOG", True)
    cur, wl = run_collector(name, capsys)
    assert mod.WATERLEVEL_ATTRIBUTION in wl["description"]
    assert wl["description"].count("NOT chart datum") == 1
    # the currents-only caveats of CIOPS do not leak into the water-level text
    assert "narrow passes" not in wl["description"]


def test_emit_build_failure_keeps_currents_and_is_rejected(capsys):
    cur = toy_currents()
    out = cw.emit(cur, {"a": {"vertical_datum": "bogus"}}, "https://r", True, ATTR)
    assert out[0] is cur and len(out) == 2
    assert "water-level source not built" in capsys.readouterr().err
    accepted, errs = gi.accept_fragments(out, "toy.py")
    assert [s["id"] for s in accepted] == ["toy"]
    assert any("could not build" in e and "bogus" in e for e in errs)


def test_emit_flag_and_empty():
    cur = toy_currents()
    assert cw.emit(cur, {"a": {"vertical_datum": "model_native"}}, "https://r", False, ATTR) == [cur]
    assert cw.emit(cur, {}, "https://r", True, ATTR) == [cur]


def test_builder_multipolygon_geometry():
    cur = toy_currents()
    cur["files"][0]["boundary_geometry"] = {"type": "MultiPolygon", "coordinates": [
        [[[0, 0], [1, 0], [1, 1], [0, 0]]], [[[5, 5], [6, 5], [6, 6], [5, 5]]]]}
    wl = cw.waterlevel_source(cur, {"a": {"vertical_datum": "model_native"},
                                    "b": {"vertical_datum": "model_native"}}, "https://r", ATTR)
    assert wl["region"]["bounding_box"] == {"min_lat": 0, "min_lon": 0, "max_lat": 6, "max_lon": 6}
    assert len(wl["region"]["boundary_geometry"]["coordinates"]) == 3
    cur["files"][0]["boundary_geometry"] = {"type": "Point", "coordinates": [0, 0]}
    with pytest.raises(ValueError, match="Polygon or MultiPolygon"):
        cw.waterlevel_source(cur, {"a": {"vertical_datum": "model_native"}}, "https://r", ATTR)


# --- other consumers ------------------------------------------------------------

def collector_index(capsys):
    fragments = []
    for name in INDEX_COLLECTORS:
        accepted, errs = gi.accept_fragments(run_collector(name, capsys), name)
        assert errs == []
        fragments.extend(accepted)
    index, errs = gi.build_index(fragments, "2026-01-01T00:00:00Z")
    assert errs == []
    return index


def test_index_from_collectors(capsys):
    index = collector_index(capsys)
    assert index["catalog_schema_version"] == "1.1.0"
    assert index["source_count"] == 9 + 9 + 1
    wl = [s for s in index["sources"] if s["type"] == "grib2-waterlevel"]
    assert sum(len(s["files"]) for s in wl) == 67
    assert {"rws_dcsm_waterlevel", "noaa_stofs_waterlevel"} <= {s["id"] for s in wl}
    assert [s["id"] for s in index["sources"] if s["type"] == "grib2-datum-separation"] == \
        ["lat_separation"]


def test_opencpn_catalog_has_no_waterlevel(capsys):
    import generate_opencpn_catalog as oc
    index = collector_index(capsys)
    catalog, manifests = oc.build_catalog(index, "https://example.org/x")
    text = json.dumps(catalog) + json.dumps(manifests)
    assert "waterlevel" not in text and "_wl_" not in text
    currents_only = {**index, "sources": [s for s in index["sources"] if s["type"] == "grib2"]}
    assert oc.build_catalog(currents_only, "https://example.org/x") == (catalog, manifests)
    assert len(catalog["sources"]) == 9


def test_coverage_filter():
    assert stl.COVERAGE_EXCLUDED_TYPES == {"grib2-waterlevel", "grib2-datum-separation"}
    srcs = [{"type": "grib2"}, {"type": "grib2-waterlevel"}, {"type": "utcef"},
            {"type": "grib2-datum-separation"}, {}]
    assert stl.coverage_sources(srcs) == [{"type": "grib2"}, {"type": "utcef"}, {}]
    for t in stl.COVERAGE_EXCLUDED_TYPES:
        assert t in stl.TYPE_STYLES and stl.style_for(t) is not stl.DEFAULT_STYLE


def test_coverage_geojson_excludes_waterlevel(tmp_path, capsys):
    index = collector_index(capsys)
    only_currents = {**index, "sources": [s for s in index["sources"]
                                          if s["type"] not in stl.COVERAGE_EXCLUDED_TYPES]}
    outs = {}
    for label, idx in (("full", index), ("currents", only_currents)):
        ip, op = tmp_path / f"{label}.json", tmp_path / f"{label}.geojson"
        ip.write_text(json.dumps(idx), encoding="utf-8")
        r = subprocess.run([sys.executable, os.path.join(TC, "generate_coverage_geojson.py"),
                            "--index", str(ip), "--output", str(op)],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        outs[label] = json.loads(op.read_text(encoding="utf-8"))
    assert outs["full"] == outs["currents"]
    assert "waterlevel" not in json.dumps(outs["full"]).lower().replace("water level", "")


def test_render_coverage_map_uses_the_filter():
    src = open(os.path.join(TC, "render_coverage_map.py"), encoding="utf-8").read()
    assert "coverage_sources(index.get(" in src


# --- release notes ----------------------------------------------------------------

def test_release_notes_water_level_column(monkeypatch, capsys):
    import currents_release_notes as crn
    for key, wl_file in (("ibi", "ibi_galicia_wl_native.grb2"), ("dcsm", "dcsm_wadden_wl_native.grb2")):
        monkeypatch.setattr(sys, "argv", ["x", key])
        crn.main()
        out = capsys.readouterr().out
        assert "Water level" in out and "model level (not chart datum)" in out
        assert wl_file in out


def test_ofs_release_notes_water_level_column(capsys):
    import ofs_release_notes as orn
    orn.main()
    out = capsys.readouterr().out
    assert "| Water level |" in out and "sfbofs_wl_native.grb2" in out
    assert out.count("_wl_native.grb2](") == 15
    rows = [l for l in out.splitlines() if l.startswith("| ")]
    assert len({l.count("|") for l in rows}) == 1


def test_ofs_release_notes_flag_off_has_no_water_level_column(monkeypatch, capsys):
    import nos_ofs
    import ofs_release_notes as orn
    monkeypatch.setattr(nos_ofs, "PUBLISH_WATERLEVEL_TO_CATALOG", False)
    orn.main()
    out = capsys.readouterr().out
    assert "Water level" not in out and "_wl_" not in out
    rows = [l for l in out.splitlines() if l.startswith("| ")]
    assert len({l.count("|") for l in rows}) == 1


def test_release_notes_cell_for_region_without_waterlevel():
    cfg = {"vertical_datum": "model_native", "waterlevel": False}
    assert cw.release_notes_cell("a", cfg, "https://r") == "—"
    assert "_wl_native.grb2" in cw.release_notes_cell("a", {"vertical_datum": "model_native"}, "https://r/")


# --- golden hashes of the currents sources ----------------------------------------

GOLDEN = os.path.join(HERE, "currents_sources.sha256.json")


def currents_digest(src):
    import hashlib
    return hashlib.sha256(json.dumps(strip_volatile(src), sort_keys=True).encode("utf-8")).hexdigest()


@pytest.mark.parametrize("name", ALL_COLLECTORS)
def test_currents_source_golden_hash(name, capsys):
    golden = json.load(open(GOLDEN, encoding="utf-8"))
    cur = run_collector(name, capsys)[0]
    assert currents_digest(cur) == golden[cur["id"]], (
        f"The currents source {cur['id']} changed. If you changed a collector's currents "
        f"output on purpose, update tests/currents_sources.sha256.json (a currents change must "
        f"be a visible, reviewed change).")


def test_release_notes_cell_bad_config_never_raises(capsys):
    from catalog_waterlevel import release_notes_cell
    assert release_notes_cell("r1", {"vertical_datum": "bogus"}, "https://x") == "—"
    assert release_notes_cell("r1", {"vertical_datum": "model_native",
                                     "datum_method": "model_mdt"}, "https://x") == "—"
    assert "warning" in capsys.readouterr().err


def test_bsh_currents_source_golden_hash(monkeypatch, capsys):
    """bsh_currents links straight to the BSH FTP (no generator of ours), so its
    source is pinned too: the BSH water-level work must not change it. The FTP
    probe is stubbed with a fixed cycle; main() prints one source, not a list."""
    import bsh_currents
    monkeypatch.setattr(bsh_currents, "find_latest_cycle", lambda: ("2026-12-16T00:00:00Z", "00"))
    bsh_currents.main()
    cur = json.loads(capsys.readouterr().out)
    golden = json.load(open(GOLDEN, encoding="utf-8"))
    assert currents_digest(cur) == golden["bsh_currents"], (
        "The currents source bsh_currents changed. If on purpose, update "
        "tests/currents_sources.sha256.json.")
