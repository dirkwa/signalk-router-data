# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Index generator: validation of water-level / datum-separation sources and
the cross-source checks. No subprocesses, no network."""

import copy

import pytest

import generate_index as gi

IBI_CURRENTS = {
    "id": "toy", "type": "grib2", "name": "Surface Current Forecasts — Toy (T)",
    "description": "d", "source": "s", "url": "https://example.org",
    "region": {"bounding_box": {}, "boundary_geometry": {}},
    "update_check": {"method": "expiry", "max_age_hours": 24, "last_checked": ""},
    "files": [{"region_id": "r1", "url_template": "https://x/r1_currents.grb2"},
              {"region_id": "r2", "url_template": "https://x/r2_currents.grb2"}],
}


def wl_file(rid="r1", datum="model_native", method="raw", tag="native", **extra):
    f = {"region_id": rid, "currents_region_id": rid,
         "boundary_geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
         "url_template": f"https://x/{rid}_wl_{tag}.grb2",
         "name": f"Region {rid}", "description": "d", "type": "forecast",
         "forecast_hours": [0], "cycle_hours": ["00"],
         "vertical_datum": datum, "datum_method": method}
    f.update(extra)
    return f


def wl_source(files=None, **extra):
    s = {
        "id": "toy_waterlevel", "type": "grib2-waterlevel", "quantity": "water_level",
        "units": "m", "currents_source_id": "toy", "name": "Water Level Forecasts — Toy",
        "description": "d", "source": "s", "url": "https://example.org",
        "region": {"bounding_box": {}, "boundary_geometry": {}},
        "update_check": {"method": "expiry", "max_age_hours": 24, "last_checked": ""},
        "files": files if files is not None else [wl_file("r1"), wl_file("r2")],
    }
    s.update(extra)
    return s


def sep_source(**file_extra):
    f = {"region_id": "r1", "filename": "r1_msl_to_lat.grb2", "url": "https://x/r1_msl_to_lat.grb2",
         "sha256": "a" * 64, "size_bytes": 1234, "from_datum": "msl", "to_datum": "lat",
         "datum_method": "official_grid"}
    f.update(file_extra)
    return {
        "id": "toy_sep", "type": "grib2-datum-separation", "quantity": "datum_separation",
        "units": "m", "name": "Sep", "description": "d", "source": "s", "url": "https://x",
        "region": {"bounding_box": {}, "boundary_geometry": {}},
        "update_check": {"method": "expiry", "max_age_hours": 24, "last_checked": ""},
        "files": [f],
    }


def errors_of(src):
    return gi.validate_source(src, "t.py")


def msl_file(rid="r1", **extra):
    return wl_file(rid, datum="msl", method="model_mdt", tag="msl", **extra)


# --- version -------------------------------------------------------------

def test_schema_version_single_constant():
    assert gi.CATALOG_SCHEMA_VERSION == "1.1.0"
    assert gi.TOP_LEVEL_SCHEMA["catalog_schema_version"] == gi.CATALOG_SCHEMA_VERSION
    index, _ = gi.build_index([copy.deepcopy(IBI_CURRENTS)], "2026-01-01T00:00:00Z")
    assert index["catalog_schema_version"] == gi.CATALOG_SCHEMA_VERSION
    assert index["source_count"] == 1


# --- water-level validator ----------------------------------------------

def test_good_waterlevel_source_passes():
    assert errors_of(wl_source()) == []


def test_source_level_defaults_apply_and_file_overrides_win():
    files = [{k: v for k, v in wl_file("r1").items() if k not in ("vertical_datum", "datum_method")},
             msl_file("r2")]
    src = wl_source(files, vertical_datum="model_native", datum_method="raw")
    assert errors_of(src) == []
    # the file value, not the source default, is checked: r2 is msl+model_mdt
    # (valid) although the source default pair would be wrong for it
    bad = wl_source([wl_file("r1", datum="msl", method="raw", tag="msl")],
                    vertical_datum="model_native", datum_method="raw")
    assert any("not allowed" in e for e in errors_of(bad))
    # file filename tag is checked against the resolved (file) datum, not the default
    mismatch = wl_source([wl_file("r1", datum="msl", method="model_mdt", tag="native")],
                         vertical_datum="msl", datum_method="model_mdt")
    assert any("file name tag" in e for e in errors_of(mismatch))


@pytest.mark.parametrize("drop", [("vertical_datum",), ("datum_method",),
                                  ("vertical_datum", "datum_method")])
def test_missing_datum_or_method_everywhere_is_invalid(drop):
    f = {k: v for k, v in wl_file().items() if k not in drop}
    errs = errors_of(wl_source([f]))
    assert any("neither on the file nor on the source" in e for e in errs)


def test_unknown_datum_and_method():
    assert any("unknown vertical_datum" in e for e in
               errors_of(wl_source([wl_file(datum="bogus", tag="native")])))
    assert any("unknown datum_method" in e for e in
               errors_of(wl_source([wl_file(method="bogus")])))
    assert any("unknown vertical_datum" in e for e in errors_of(wl_source(vertical_datum="x")))


@pytest.mark.parametrize("datum,method,tag", [
    ("model_native", "model_mdt", "native"),
    ("msl", "raw", "msl"),
    ("lat", "provider_field", "lat"),
    ("mllw", "tide_model_grid", "mllw"),
])
def test_method_datum_pairs(datum, method, tag):
    assert any("not allowed" in e for e in errors_of(wl_source([wl_file(datum=datum, method=method, tag=tag)])))


@pytest.mark.parametrize("datum,method", [
    ("model_native", "raw"), ("msl", "model_mdt"), ("msl", "model_mean"), ("lat", "official_grid"),
    ("lat", "tide_model_grid"), ("mllw", "provider_field"), ("msl", "provider_field"),
    ("chs_cd", "official_grid"),
    ("igld85", "official_grid"), ("lwd", "official_grid"),
])
def test_valid_pairs_with_tags(datum, method):
    tag = gi.DATUM_TAGS[datum]
    assert errors_of(wl_source([wl_file(datum=datum, method=method, tag=tag)])) == []


def test_filename_tag_must_match_datum():
    errs = errors_of(wl_source([wl_file(datum="model_native", tag="msl")]))
    assert any("file name tag 'msl'" in e for e in errs)
    f = wl_file()
    f["url_template"] = "https://x/r1_currents.grb2"
    assert any("must end in _wl_" in e for e in errors_of(wl_source([f])))


def test_duplicate_region_id():
    errs = errors_of(wl_source([wl_file("r1"), wl_file("r1")]))
    assert any("duplicate region_id" in e for e in errs)


@pytest.mark.parametrize("field", ["quantity", "units", "currents_source_id"])
def test_required_source_fields(field):
    s = wl_source()
    s[field] = "wrong" if field != "currents_source_id" else ""
    assert errors_of(s)


def test_missing_currents_region_id():
    f = wl_file()
    del f["currents_region_id"]
    assert any("currents_region_id" in e for e in errors_of(wl_source([f])))


def test_malformed_waterlevel_source_does_not_raise():
    for bad in ({"id": "x", "type": "grib2-waterlevel"},
                wl_source(files=["nope"]), wl_source(files={"a": 1}),
                wl_source([wl_file(datum_conversions="x")]),
                wl_source([wl_file(datum_conversions=[1])]),
                wl_source(vertical_datum=["x"]), wl_source(datum_method={"a": 1}),
                wl_source([wl_file(datum=["x"])]), wl_source([wl_file(method=["x"])]),
                wl_source([msl_file(datum_conversions=[conv(to=["lat"])])]),
                sep_source(from_datum=["x"]), sep_source(to_datum={"a": 1}),
                {**wl_source(), "id": ["x"]},
                None, [], "x"):
        assert errors_of(bad)


# --- conversions (validator) --------------------------------------------

def conv(to="lat", source_id="toy_sep", region_id="r1"):
    return {"to_datum": to, "source_id": source_id, "region_id": region_id}


def test_conversion_rules():
    assert errors_of(wl_source([msl_file(datum_conversions=[conv()])])) == []
    # to_datum == file datum
    assert any("equals the file" in e for e in
               errors_of(wl_source([msl_file(datum_conversions=[conv("msl")])])))
    # not in vocabulary
    assert any("unknown to_datum" in e for e in
               errors_of(wl_source([msl_file(datum_conversions=[conv("zzz")])])))
    # two conversions to the same datum
    assert any("duplicate conversion" in e for e in
               errors_of(wl_source([msl_file(datum_conversions=[conv(), conv()])])))
    # missing keys
    assert any("missing 'source_id'" in e for e in
               errors_of(wl_source([msl_file(datum_conversions=[{"to_datum": "lat", "region_id": "r1"}])])))
    # two different targets are fine
    assert errors_of(wl_source([msl_file(datum_conversions=[conv("lat"), conv("mllw")])])) == []


# --- separation validator -----------------------------------------------

def test_good_separation_source():
    assert errors_of(sep_source()) == []


@pytest.mark.parametrize("extra,needle", [
    ({"from_datum": "lat"}, "from_datum equals to_datum"),
    ({"from_datum": "zzz"}, "unknown from_datum"),
    ({"to_datum": "zzz"}, "unknown to_datum"),
    ({"sha256": "xyz"}, "sha256"),
    ({"size_bytes": 0}, "size_bytes"),
    ({"size_bytes": True}, "size_bytes"),
    ({"datum_method": "raw"}, "not a separation"),
    ({"from_datum": "chs_cd", "datum_method": "provider_field"}, "not allowed"),
    ({"datum_method": None}, "unknown datum_method"),
    ({"region_id": ""}, "region_id"),
])
def test_bad_separation(extra, needle):
    assert any(needle in e for e in errors_of(sep_source(**extra))), extra


def test_duplicate_separation_grid():
    s = sep_source()
    s["files"].append(copy.deepcopy(s["files"][0]))
    assert any("duplicate grid" in e for e in errors_of(s))


# --- cross-source -------------------------------------------------------

def cross(*sources):
    return gi.check_cross_source([copy.deepcopy(s) for s in sources])


def test_cross_good():
    kept, errs = cross(IBI_CURRENTS, wl_source())
    assert errs == []
    assert [s["id"] for s in kept] == ["toy", "toy_waterlevel"]


def test_missing_currents_source_drops_only_waterlevel():
    other = {**copy.deepcopy(IBI_CURRENTS), "id": "other"}
    kept, errs = cross(other, wl_source())
    assert [s["id"] for s in kept] == ["other"]
    assert len(errs) == 1 and "not in the index" in errs[0]


def test_currents_source_wrong_type():
    cur = {**copy.deepcopy(IBI_CURRENTS), "type": "utcef"}
    kept, errs = cross(cur, wl_source())
    assert [s["id"] for s in kept] == ["toy"] and "not 'grib2'" in errs[0]


def test_region_not_in_currents_drops():
    kept, errs = cross(IBI_CURRENTS, wl_source([wl_file("r1"), wl_file("zz")]))
    assert [s["id"] for s in kept] == ["toy"]
    assert "zz" in errs[0]


def test_conversion_cross_checks():
    ok = wl_source([msl_file(datum_conversions=[conv()]), msl_file("r2")])
    kept, errs = cross(IBI_CURRENTS, sep_source(), ok)
    assert errs == [] and len(kept) == 3

    # unresolved pointer
    kept, errs = cross(IBI_CURRENTS, ok)
    assert [s["id"] for s in kept] == ["toy"] and "toy_sep" in errs[0]
    # pointer to a source of the wrong type
    fake = {**copy.deepcopy(ok), "id": "toy_sep"}
    kept, errs = cross(IBI_CURRENTS, ok, fake)
    assert "toy_waterlevel" not in [s["id"] for s in kept]
    assert any("is not a grib2-datum-separation source" in e for e in errs)
    # no grid for the region
    kept, errs = cross(IBI_CURRENTS, sep_source(region_id="r9"), ok)
    assert "no grid for region" in errs[0]
    # wrong from_datum: the file is msl, the grid goes from lat
    kept, errs = cross(IBI_CURRENTS, sep_source(from_datum="lat", to_datum="mllw",
                                                 datum_method="official_grid"),
                       wl_source([msl_file(datum_conversions=[conv("mllw")])]))
    assert [s["id"] for s in kept if s["type"] == "grib2-waterlevel"] == []
    assert "does not convert" in errs[0]
    # wrong to_datum
    kept, errs = cross(IBI_CURRENTS, sep_source(),
                       wl_source([msl_file(datum_conversions=[conv("mllw")])]))
    assert "does not convert" in errs[0]


def test_conversion_uses_resolved_datum_from_source_default():
    f = {k: v for k, v in msl_file(datum_conversions=[conv()]).items()
         if k not in ("vertical_datum", "datum_method")}
    src = wl_source([f], vertical_datum="msl", datum_method="model_mdt")
    kept, errs = cross(IBI_CURRENTS, sep_source(), src)
    assert errs == [] and len(kept) == 3


def test_duplicate_ids_drop_waterlevel_only():
    kept, errs = cross(IBI_CURRENTS, wl_source(), wl_source())
    assert [s["id"] for s in kept] == ["toy"] and len(errs) == 2


def test_currents_sources_untouched_by_bad_waterlevel():
    cur = copy.deepcopy(IBI_CURRENTS)
    fragments, errs = gi.accept_fragments([cur, wl_source([wl_file(tag="msl")])], "x.py")
    assert [s["id"] for s in fragments] == ["toy"] and errs
    index, cross_errs = gi.build_index(fragments, "2026-01-01T00:00:00Z")
    assert index["sources"][0]["files"] == IBI_CURRENTS["files"]
    assert index["sources"][0]["update_check"]["last_checked"] == "2026-01-01T00:00:00Z"
    # cross-source failure: water level dropped, currents kept, source_count reflects it
    fragments, errs = gi.accept_fragments([copy.deepcopy(IBI_CURRENTS),
                                           wl_source([wl_file("nope")])], "x.py")
    index, cross_errs = gi.build_index(fragments, "t")
    assert [s["id"] for s in index["sources"]] == ["toy"]
    assert index["source_count"] == 1 and cross_errs


def test_existing_validation_unchanged_for_other_types():
    bad = copy.deepcopy(IBI_CURRENTS)
    del bad["url"]
    assert any("missing or null 'url'" in e for e in errors_of(bad))
    assert errors_of(IBI_CURRENTS) == []


# --- review round 1 ---------------------------------------------------------

def test_url_template_is_required():
    f = wl_file()
    del f["url_template"]
    f["filename"] = "r1_wl_native.grb2"
    errs = errors_of(wl_source([f]))
    assert any("missing 'url_template'" in e for e in errs)


def test_file_name_is_anchored_and_exact():
    f = wl_file()
    f["url_template"] = "https://x/r1_wl_native.grb2.idx"
    assert any("must end in _wl_" in e for e in errors_of(wl_source([f])))
    f["url_template"] = "https://x/other_wl_native.grb2"
    assert any("must be 'r1_wl_native.grb2'" in e for e in errors_of(wl_source([f])))
    # a matching tag in a directory name is not enough
    f["url_template"] = "https://x/r1_wl_native.grb2/r1_currents.grb2"
    assert errors_of(wl_source([f]))


def test_duplicate_currents_region_id():
    errs = errors_of(wl_source([wl_file("r1"), wl_file("r1")]))
    assert any("duplicate currents_region_id" in e for e in errs)


def test_separation_sha256_format():
    for bad in ("a" * 63, "A" * 64, "g" * 64, "", None, 123):
        assert any("sha256" in e for e in errors_of(sep_source(sha256=bad))), bad


def test_conversion_must_point_at_own_region():
    ok = wl_source([msl_file("r1", datum_conversions=[conv(region_id="r2")]), msl_file("r2")])
    sep = sep_source(region_id="r2")
    kept, errs = cross(IBI_CURRENTS, sep, ok)
    assert [s["id"] for s in kept] == ["toy", "toy_sep"]
    assert "own region" in errs[0]
    good = wl_source([msl_file("r1", datum_conversions=[conv(region_id="r1")]), msl_file("r2")])
    kept, errs = cross(IBI_CURRENTS, sep_source(region_id="r1"), good)
    assert errs == [] and len(kept) == 3


def test_cross_source_non_string_and_duplicate_currents_ids():
    bad = {**copy.deepcopy(IBI_CURRENTS), "id": ["x"]}
    kept, errs = cross(bad, IBI_CURRENTS, wl_source())
    assert [s["id"] for s in kept] == ["toy", "toy_waterlevel"]
    assert any("non-string id" in e for e in errs)
    kept, errs = cross({"id": {"a": 1}, "type": "grib2-waterlevel"}, IBI_CURRENTS)
    assert [s["id"] for s in kept] == ["toy"] and errs
    # two sources with the currents id: the water-level source is dropped, both currents stay
    kept, errs = cross(IBI_CURRENTS, IBI_CURRENTS, wl_source())
    assert [s["id"] for s in kept] == ["toy", "toy"]
    assert any("more than one source" in e for e in errs)


# --- review round 2 ---------------------------------------------------------

def test_non_string_region_id_is_rejected_not_raised():
    cur = copy.deepcopy(IBI_CURRENTS)
    cur["files"][0]["region_id"] = []
    assert any("'region_id' must be" in e for e in errors_of(cur))
    fragments, errs = gi.accept_fragments([cur, wl_source()], "x.py")
    assert errs and "toy" not in [s["id"] for s in fragments]
    # check_cross_source called directly with such a source must not raise either
    kept, errs = gi.check_cross_source([cur, wl_source()])
    assert [s["id"] for s in kept] == ["toy"] or errs


def test_cross_check_survives_bad_currents_region_id():
    cur = copy.deepcopy(IBI_CURRENTS)
    cur["files"][0]["region_id"] = []
    index, errs = gi.build_index([cur, wl_source()], "t")
    assert "toy_waterlevel" not in [s["id"] for s in index["sources"]]


def test_duplicate_separation_id_drops_waterlevel():
    ok = wl_source([msl_file("r1", datum_conversions=[conv()]), msl_file("r2")])
    kept, errs = cross(IBI_CURRENTS, sep_source(), sep_source(), ok)
    assert "toy_waterlevel" not in [s["id"] for s in kept]
    assert [s["id"] for s in kept].count("toy_sep") == 2
    assert any("more than one source" in e for e in errs)


def test_waterlevel_files_need_boundary_geometry():
    for bad in (None, {}, {"type": "Point", "coordinates": [0, 0]},
                {"type": "Polygon", "coordinates": []}, "x"):
        f = wl_file()
        if bad is None:
            del f["boundary_geometry"]
        else:
            f["boundary_geometry"] = bad
        assert any("boundary_geometry" in e for e in errors_of(wl_source([f]))), bad
    f = wl_file()
    f["boundary_geometry"] = {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]]]}
    assert errors_of(wl_source([f])) == []


def test_currents_region_id_must_equal_region_id():
    f = wl_file("r1", currents_region_id="r2")
    assert any("must equal region_id" in e for e in errors_of(wl_source([f])))


def test_validator_crash_is_reported_and_currents_kept(monkeypatch):
    def boom(src):
        raise RuntimeError("boom")
    monkeypatch.setattr(gi, "_validate_waterlevel", boom)
    fragments, errs = gi.accept_fragments([copy.deepcopy(IBI_CURRENTS), wl_source()], "x.py")
    assert [s["id"] for s in fragments] == ["toy"]
    assert any("could not validate" in e and "boom" in e for e in errs)


@pytest.mark.parametrize("field,value,needle", [
    ("name", None, "missing 'name'"),
    ("description", "", "missing 'description'"),
    ("type", "hindcast", "'type' must be"),
    ("type", None, "'type' must be"),
    ("forecast_hours", [], "'forecast_hours' must be"),
    ("forecast_hours", None, "'forecast_hours' must be"),
    ("cycle_hours", "00", "'cycle_hours' must be"),
])
def test_template_file_fields_required(field, value, needle):
    f = wl_file("r1")
    if value is None:
        del f[field]
    else:
        f[field] = value
    assert any(needle in e for e in errors_of(wl_source([f])))


@pytest.mark.parametrize("frm,to,method,ok", [
    ("msl", "lat", "tide_model_grid", True),
    ("lat", "msl", "tide_model_grid", True),        # reverse grid
    ("model_native", "msl", "model_mdt", True),     # per-region model grid
    ("msl", "lat", "raw", False),                   # raw is no separation
    ("model_native", "msl", "raw", False),
    ("chs_cd", "lat", "provider_field", False),     # allowed for neither end
])
def test_separation_method_either_end(frm, to, method, ok):
    errs = errors_of(sep_source(from_datum=frm, to_datum=to, datum_method=method))
    assert (not errs) == ok, errs
