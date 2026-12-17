#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Catalog builder for water-level sources (type `grib2-waterlevel`).

Used by the source collectors in sources/ so that each does not carry its own
copy: given a collector's currents source (type `grib2`) and its region
configs, `waterlevel_source` returns the matching water-level source, or None
when no region qualifies. The currents source is never modified.

Stdlib only (the collectors and generate_index.py run without numpy).
See specs/tide-current-catalog.md (water level) for the format.
"""

import copy
import sys

import datum_separation
from datum_vocab import DATUM_TAGS, METHODS_FOR_DATUM, wl_filename

_NOT_CHART_DATUM = ("Model level, NOT chart datum: do not add it to charted depths or "
                    "use it as a depth reference.")


def _title(currents_name: str) -> str:
    """'Surface Current Forecasts — X (Y)' -> 'Water Level Forecasts — X (Y)'."""
    _, sep, rest = currents_name.partition(" — ")
    return f"Water Level Forecasts — {rest}" if sep else f"Water Level Forecasts — {currents_name}"


def _datum_of(rid: str, cfg: dict) -> tuple[str, str]:
    datum = cfg.get("vertical_datum")
    if datum not in DATUM_TAGS:
        raise ValueError(f"{rid}: vertical_datum {datum!r} is not one of {', '.join(DATUM_TAGS)}")
    method = cfg.get("datum_method") or ("raw" if datum == "model_native" else None)
    if method not in METHODS_FOR_DATUM[datum]:
        raise ValueError(f"{rid}: datum_method {method!r} is not allowed with vertical_datum "
                         f"{datum!r} (allowed: {', '.join(METHODS_FOR_DATUM[datum])})")
    return datum, method


def release_notes_cell(rid: str, cfg: dict, release_base: str) -> str:
    """Markdown cell for the release-notes "Water level" column."""
    if cfg.get("waterlevel", True) is False:
        return "—"
    try:
        datum, _ = _datum_of(rid, cfg)
    except ValueError as e:
        # Bad water-level config must never fail the release-notes step,
        # which runs before the currents upload.
        print(f"warning: release notes: {e}; water-level cell left empty", file=sys.stderr)
        return "—"
    fname = wl_filename(rid, datum)
    note = "model level (not chart datum)" if datum == "model_native" else f"datum: {datum}"
    return f"[{fname}]({release_base.rstrip('/')}/{fname}) — {note}"


def _polygons(geometry: dict) -> list:
    """The polygons (each a list of rings) of a Polygon or MultiPolygon geometry."""
    kind = geometry.get("type") if isinstance(geometry, dict) else None
    if kind == "Polygon":
        return [geometry["coordinates"]]
    if kind == "MultiPolygon":
        return list(geometry["coordinates"])
    raise ValueError(f"boundary_geometry must be a Polygon or MultiPolygon, got {kind!r}")


def _bbox(polygons: list) -> dict:
    pts = [pt for poly in polygons for ring in poly for pt in ring]
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    return {"min_lat": min(lats), "min_lon": min(lons), "max_lat": max(lats), "max_lon": max(lons)}


def waterlevel_source(currents_source: dict, regions: dict, release_base: str,
                      attribution: str) -> dict | None:
    """Water-level source for `currents_source`, or None if no region has water level.

    `regions` maps region_id -> region config (needs `vertical_datum`; optional
    `datum_method`, and `waterlevel: False` to opt a region out). Only regions
    present in `currents_source["files"]` are emitted, so a water-level file is
    never advertised without its currents file on the same grid. `attribution`
    is the licence/credit text of the data provider, added to the description.
    """
    base = release_base.rstrip("/")
    separations = datum_separation.load()
    files = []
    resolved = []
    for cf in currents_source["files"]:
        rid = cf["region_id"]
        cfg = regions.get(rid)
        if cfg is None or cfg.get("waterlevel", True) is False:
            continue
        datum, method = _datum_of(rid, cfg)
        resolved.append((datum, method))
        files.append({
            "region_id": rid,
            "name": f"{cf['name']} (water level)",
            "description": f"Water level forecast on the same grid as the surface currents "
                           f"of this region. {_NOT_CHART_DATUM if datum == 'model_native' else ''}".strip(),
            "boundary_geometry": copy.deepcopy(cf["boundary_geometry"]),
            "type": "forecast",
            "url_template": f"{base}/{wl_filename(rid, datum)}",
            "forecast_hours": list(cf["forecast_hours"]),
            "cycle_hours": list(cf["cycle_hours"]),
            "currents_region_id": rid,
            "vertical_datum": datum,
            "datum_method": method,
        })
        conversions = datum_separation.conversions_for(currents_source["id"], rid, datum,
                                                       separations)
        if conversions:
            files[-1]["datum_conversions"] = conversions
    if not files:
        return None

    polygons = [p for f in files for p in _polygons(f["boundary_geometry"])]
    tags = [t for t in currents_source.get("tags", [])
            if t not in ("ocean-currents", "high-density", "water-level")]
    tags += ["water-level"]
    if any(d == "model_native" for d, _ in resolved):
        tags += ["model-datum"]

    parts = [
        "Gridded water level (sea surface height) forecasts, published with the surface "
        f"currents source '{currents_source['id']}' on the same grids and extracted by "
        "signalk-router-data scripts (https://github.com/marcelrv/signalk-router-data).",
    ]
    if any(d == "model_native" for d, _ in resolved):
        parts.append(_NOT_CHART_DATUM + " Each file states its vertical datum.")
    if attribution:
        parts.append(attribution)

    source = {
        "id": f"{currents_source['id']}_waterlevel",
        "source": currents_source["source"],
        "type": "grib2-waterlevel",
        "quantity": "water_level",
        "units": "m",
        "currents_source_id": currents_source["id"],
        "name": _title(currents_source["name"]),
        "description": " ".join(parts),
        "contributor": currents_source["contributor"],
        "url": currents_source["url"],
        "tags": tags,
        "region": {
            "name": currents_source["region"].get("name", ""),
            "bounding_box": _bbox(polygons),
            "boundary_geometry": {"type": "MultiPolygon", "coordinates": polygons},
        },
        "update_check": copy.deepcopy(currents_source["update_check"]),
        "files": files,
    }
    if len(set(resolved)) == 1:
        source["vertical_datum"], source["datum_method"] = resolved[0]
    return source


def emit(currents_source: dict, regions: dict, release_base: str,
         publish_waterlevel: bool, attribution: str) -> list:
    """What a collector prints: [currents_source] or [currents_source, waterlevel_source].

    If the water-level source cannot be built, the currents source is still
    emitted, with a stub water-level source that generate_index rejects and
    reports (so the problem is not silent and the currents are never lost).
    """
    out = [currents_source]
    if publish_waterlevel:
        try:
            wl = waterlevel_source(currents_source, regions, release_base, attribution)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            print(f"{currents_source['id']}: water-level source not built: {msg}", file=sys.stderr)
            wl = {"id": f"{currents_source['id']}_waterlevel", "type": "grib2-waterlevel",
                  "build_error": msg}
        if wl is not None:
            out.append(wl)
    return out
