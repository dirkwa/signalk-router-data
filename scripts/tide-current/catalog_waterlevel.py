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

from datum_vocab import DATUM_TAGS, METHODS_FOR_DATUM, wl_filename

_REPO_MARKER = "(https://github.com/marcelrv/signalk-router-data). "

_NOT_CHART_DATUM = ("Model level, NOT chart datum: do not add it to charted depths or "
                    "use it as a depth reference.")


def _attribution(currents_description: str) -> str:
    """Licence/attribution text of the currents description (what follows the repo link)."""
    _, sep, rest = currents_description.partition(_REPO_MARKER)
    return rest.strip() if sep else ""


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
    datum, _ = _datum_of(rid, cfg)
    fname = wl_filename(rid, datum)
    note = "model level (not chart datum)" if datum == "model_native" else f"datum: {datum}"
    return f"[{fname}]({release_base.rstrip('/')}/{fname}) — {note}"


def _bbox(polygons: list) -> dict:
    pts = [pt for poly in polygons for ring in poly for pt in ring]
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    return {"min_lat": min(lats), "min_lon": min(lons), "max_lat": max(lats), "max_lon": max(lons)}


def waterlevel_source(currents_source: dict, regions: dict, release_base: str) -> dict | None:
    """Water-level source for `currents_source`, or None if no region has water level.

    `regions` maps region_id -> region config (needs `vertical_datum`; optional
    `datum_method`, and `waterlevel: False` to opt a region out). Only regions
    present in `currents_source["files"]` are emitted, so a water-level file is
    never advertised without its currents file on the same grid.
    """
    base = release_base.rstrip("/")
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
    if not files:
        return None

    polygons = [f["boundary_geometry"]["coordinates"] for f in files]
    tags = [t for t in currents_source.get("tags", []) if t not in ("ocean-currents", "high-density")]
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
    attribution = _attribution(currents_source.get("description", ""))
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
         publish_waterlevel: bool) -> list:
    """What a collector prints: [currents_source] or [currents_source, waterlevel_source]."""
    out = [currents_source]
    if publish_waterlevel:
        wl = waterlevel_source(currents_source, regions, release_base)
        if wl is not None:
            out.append(wl)
    return out
