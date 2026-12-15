#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
# See the LICENSE file in the repository root, or <https://www.gnu.org/licenses/>.
"""
Master orchestrator for the tide/current data index.

Discovers every script in sources/*.py (excluding _tools/), runs each as a
subprocess, collects their JSON fragments, validates, and merges into a
single tide-current-index.json.

Usage:
    python3 generate_index.py --output-dir .
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datum_vocab import DATUM_METHODS, DATUM_TAGS, METHODS_FOR_DATUM  # noqa: E402

# Written to the index and documented in specs/tide-current-catalog.md.
CATALOG_SCHEMA_VERSION = "1.1.0"

WATERLEVEL_TYPE = "grib2-waterlevel"
SEPARATION_TYPE = "grib2-datum-separation"

TOP_LEVEL_SCHEMA = {
    "catalog_schema_version": CATALOG_SCHEMA_VERSION,
    "version": 1,
    "generated": "",
    "source_count": 0,
    "sources": [],
}

REQUIRED_SOURCE_FIELDS = [
    "id", "type", "name", "description", "source", "url",
    "region", "update_check", "files",
]

OPTIONAL_SOURCE_FIELDS = ["tags"]

REQUIRED_REGION_FIELDS = ["boundary_geometry", "bounding_box"]
REQUIRED_UPDATE_FIELDS = ["method"]


def _is_str(v) -> bool:
    return isinstance(v, str) and v != ""


def _validate_common(src: dict) -> list[str]:
    errors = []
    for field in REQUIRED_SOURCE_FIELDS:
        if field not in src or src[field] is None:
            errors.append(f"  missing or null '{field}'")
    if isinstance(src.get("region"), dict):
        for f in REQUIRED_REGION_FIELDS:
            if f not in src["region"]:
                errors.append(f"  region missing '{f}'")
    elif "region" in src:
        errors.append("  'region' must be an object")
    if isinstance(src.get("update_check"), dict):
        for f in REQUIRED_UPDATE_FIELDS:
            if f not in src["update_check"]:
                errors.append(f"  update_check missing '{f}'")
    elif "update_check" in src:
        errors.append("  'update_check' must be an object")
    if isinstance(src.get("files"), list):
        for i, entry in enumerate(src["files"]):
            if not isinstance(entry, dict):
                errors.append(f"  files[{i}] must be an object")
            elif "filename" not in entry and "url_template" not in entry:
                errors.append(f"  files[{i}] must have 'filename' or 'url_template'")
    elif "files" in src:
        errors.append("  'files' must be an array")
    if "tags" in src:
        if not isinstance(src["tags"], list):
            errors.append(f"  'tags' must be an array, got {type(src['tags']).__name__}")
        elif not all(isinstance(t, str) for t in src["tags"]):
            errors.append("  all 'tags' entries must be strings")
    return errors


def _check_datum_method(datum, method, where: str) -> list[str]:
    errors = []
    if datum not in DATUM_TAGS:
        errors.append(f"  {where}: unknown vertical_datum {datum!r}")
    if method not in DATUM_METHODS:
        errors.append(f"  {where}: unknown datum_method {method!r}")
    if datum in DATUM_TAGS and method in DATUM_METHODS and method not in METHODS_FOR_DATUM[datum]:
        errors.append(f"  {where}: datum_method {method!r} is not allowed with vertical_datum "
                      f"{datum!r} (allowed: {', '.join(METHODS_FOR_DATUM[datum])})")
    return errors


_WL_NAME = re.compile(r"_wl_([a-z0-9]+)\.grb2$")


def resolve_datum(src: dict, entry: dict) -> tuple:
    """(vertical_datum, datum_method) of a water-level file: file value, else source default."""
    return (entry.get("vertical_datum", src.get("vertical_datum")),
            entry.get("datum_method", src.get("datum_method")))


def _validate_waterlevel(src: dict) -> list[str]:
    errors = []
    if src.get("quantity") != "water_level":
        errors.append(f"  'quantity' must be 'water_level', got {src.get('quantity')!r}")
    if src.get("units") != "m":
        errors.append(f"  'units' must be 'm', got {src.get('units')!r}")
    if not _is_str(src.get("currents_source_id")):
        errors.append("  missing 'currents_source_id'")
    # Source-level defaults: each value is checked on its own; the pair is
    # checked on every file's resolved values.
    if "vertical_datum" in src and src["vertical_datum"] not in DATUM_TAGS:
        errors.append(f"  source: unknown vertical_datum {src['vertical_datum']!r}")
    if "datum_method" in src and src["datum_method"] not in DATUM_METHODS:
        errors.append(f"  source: unknown datum_method {src['datum_method']!r}")

    seen = set()
    for i, entry in enumerate(src.get("files") or []):
        if not isinstance(entry, dict):
            continue
        where = f"files[{i}]"
        rid = entry.get("region_id")
        if not _is_str(rid):
            errors.append(f"  {where}: missing 'region_id'")
        elif rid in seen:
            errors.append(f"  {where}: duplicate region_id {rid!r}")
        else:
            seen.add(rid)
        if not _is_str(entry.get("currents_region_id")):
            errors.append(f"  {where}: missing 'currents_region_id'")
        if not _is_str(entry.get("url_template")):
            errors.append(f"  {where}: missing 'url_template'")

        datum, method = resolve_datum(src, entry)
        if datum is None:
            errors.append(f"  {where}: no vertical_datum (neither on the file nor on the source)")
        if method is None:
            errors.append(f"  {where}: no datum_method (neither on the file nor on the source)")
        if datum is not None and method is not None:
            errors.extend(_check_datum_method(datum, method, where))
        if datum in DATUM_TAGS and _is_str(entry.get("url_template")):
            m = _WL_NAME.search(entry["url_template"])
            if not m:
                errors.append(f"  {where}: url_template must end in _wl_<datum tag>.grb2")
            elif m.group(1) != DATUM_TAGS[datum]:
                errors.append(f"  {where}: file name tag {m.group(1)!r} does not match "
                              f"vertical_datum {datum!r} (expected {DATUM_TAGS[datum]!r})")

        conversions = entry.get("datum_conversions")
        if conversions is None:
            continue
        if not isinstance(conversions, list):
            errors.append(f"  {where}: 'datum_conversions' must be an array")
            continue
        to_seen = set()
        for j, conv in enumerate(conversions):
            cw = f"{where}.datum_conversions[{j}]"
            if not isinstance(conv, dict):
                errors.append(f"  {cw}: must be an object")
                continue
            for f in ("to_datum", "source_id", "region_id"):
                if not _is_str(conv.get(f)):
                    errors.append(f"  {cw}: missing '{f}'")
            to = conv.get("to_datum")
            if _is_str(to):
                if to not in DATUM_TAGS:
                    errors.append(f"  {cw}: unknown to_datum {to!r}")
                if to == datum:
                    errors.append(f"  {cw}: to_datum equals the file's vertical_datum")
                if to in to_seen:
                    errors.append(f"  {cw}: duplicate conversion to {to!r}")
                to_seen.add(to)
    return errors


def _validate_separation(src: dict) -> list[str]:
    errors = []
    if src.get("quantity") != "datum_separation":
        errors.append(f"  'quantity' must be 'datum_separation', got {src.get('quantity')!r}")
    if src.get("units") != "m":
        errors.append(f"  'units' must be 'm', got {src.get('units')!r}")
    seen = set()
    for i, entry in enumerate(src.get("files") or []):
        if not isinstance(entry, dict):
            continue
        where = f"files[{i}]"
        for f in ("filename", "url", "region_id"):
            if not _is_str(entry.get(f)):
                errors.append(f"  {where}: missing '{f}'")
        sha = entry.get("sha256")
        if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
            errors.append(f"  {where}: 'sha256' must be 64 lowercase hex digits")
        size = entry.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            errors.append(f"  {where}: 'size_bytes' must be a positive integer")
        frm, to = entry.get("from_datum"), entry.get("to_datum")
        for name, v in (("from_datum", frm), ("to_datum", to)):
            if v not in DATUM_TAGS:
                errors.append(f"  {where}: unknown {name} {v!r}")
        if frm in DATUM_TAGS and frm == to:
            errors.append(f"  {where}: from_datum equals to_datum")
        if to in DATUM_TAGS:
            errors.extend(_check_datum_method(to, entry.get("datum_method"), where))
        key = (entry.get("region_id"), frm, to)
        if key in seen:
            errors.append(f"  {where}: duplicate grid for region {key[0]!r} {frm!r} -> {to!r}")
        seen.add(key)
    return errors


def validate_source(src: dict, path: str) -> list[str]:
    if not isinstance(src, dict):
        return [f"{path}:", "  source must be an object"]
    errors = _validate_common(src)
    kind = src.get("type")
    if kind in (WATERLEVEL_TYPE, SEPARATION_TYPE):
        check = _validate_waterlevel if kind == WATERLEVEL_TYPE else _validate_separation
        try:
            errors.extend(check(src))
        except Exception as e:  # a malformed water-level source must never raise
            errors.append(f"  could not validate: {type(e).__name__}: {e}")
    if errors:
        errors.insert(0, f"{path}:")
    return errors


def check_cross_source(sources: list[dict]) -> tuple[list[dict], list[str]]:
    """Drop water-level sources whose references do not resolve.

    Runs after every collector. Only `grib2-waterlevel` sources can be
    dropped here; every other source is returned unchanged and in order.
    """
    by_id = {}
    dup_ids = set()
    for s in sources:
        if s["id"] in by_id:
            dup_ids.add(s["id"])
        by_id.setdefault(s["id"], s)

    kept, errors = [], []
    for s in sources:
        if s.get("type") != WATERLEVEL_TYPE:
            kept.append(s)
            continue
        problems = _cross_problems(s, by_id, dup_ids)
        if problems:
            errors.append(f"{s['id']}: dropped, " + "; ".join(problems))
        else:
            kept.append(s)
    return kept, errors


def _cross_problems(wl: dict, by_id: dict, dup_ids: set) -> list[str]:
    problems = []
    if wl["id"] in dup_ids:
        problems.append("duplicate source id")
    cur = by_id.get(wl["currents_source_id"])
    if cur is None:
        problems.append(f"currents source {wl['currents_source_id']!r} not in the index")
        cur_regions = None
    elif cur.get("type") != "grib2":
        problems.append(f"currents source {cur['id']!r} has type {cur.get('type')!r}, not 'grib2'")
        cur_regions = None
    else:
        cur_regions = {f.get("region_id") for f in cur["files"]}
    for entry in wl["files"]:
        rid = entry["region_id"]
        if cur_regions is not None and entry["currents_region_id"] not in cur_regions:
            problems.append(f"{rid}: currents_region_id {entry['currents_region_id']!r} "
                            f"is not a region of {wl['currents_source_id']!r}")
        datum, _ = resolve_datum(wl, entry)
        for conv in entry.get("datum_conversions") or []:
            sep = by_id.get(conv["source_id"])
            if sep is None or sep.get("type") != SEPARATION_TYPE:
                problems.append(f"{rid}: conversion source {conv['source_id']!r} is not a "
                                f"{SEPARATION_TYPE} source in the index")
                continue
            grids = [g for g in sep["files"] if g.get("region_id") == conv["region_id"]]
            if not grids:
                problems.append(f"{rid}: no grid for region {conv['region_id']!r} in "
                                f"{conv['source_id']!r}")
            elif not any(g.get("from_datum") == datum and g.get("to_datum") == conv["to_datum"]
                         for g in grids):
                problems.append(f"{rid}: grid {conv['region_id']!r} in {conv['source_id']!r} does "
                                f"not convert {datum!r} -> {conv['to_datum']!r}")
    return problems


def accept_fragments(parsed, name: str) -> tuple[list[dict], list[str]]:
    """Validate one collector's parsed output (an object or an array of sources)."""
    items = parsed if isinstance(parsed, list) else [parsed]
    accepted, errors = [], []
    for fragment in items:
        ve = validate_source(fragment, name)
        if ve:
            errors.extend(ve)
            continue
        accepted.append(fragment)
    return accepted, errors


def build_index(fragments: list[dict], now: str) -> tuple[dict, list[str]]:
    """Cross-check the accepted fragments and build the index document."""
    sources, errors = check_cross_source(fragments)
    for fragment in sources:
        fragment["update_check"]["last_checked"] = now
    index = {
        "catalog_schema_version": CATALOG_SCHEMA_VERSION,
        "version": 1,
        "generated": now,
        "source_count": len(sources),
        "sources": sources,
    }
    return index, errors


def main():
    parser = argparse.ArgumentParser(
        description="Generate tide-current-index.json from source collectors."
    )
    parser.add_argument(
        "--output-dir", default=".",
        help="Output directory for tide-current-index.json (default: .)",
    )
    args = parser.parse_args()

    scripts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
    output_dir = os.path.abspath(args.output_dir)

    if not os.path.isdir(scripts_dir):
        print(f"Sources directory not found: {scripts_dir}", file=sys.stderr)
        sys.exit(1)

    collector_pattern = os.path.join(scripts_dir, "*.py")
    scripts = sorted(glob.glob(collector_pattern))

    if not scripts:
        print("No collector scripts found in sources/", file=sys.stderr)
        sys.exit(1)

    fragments = []
    errors = []

    for script_path in scripts:
        name = os.path.basename(script_path)
        print(f"  Running {name} ...", file=sys.stderr)
        try:
            result = subprocess.run(
                [sys.executable, script_path],
                capture_output=True, text=True, timeout=120,
            )
        except subprocess.TimeoutExpired:
            errors.append(f"{name}: timed out")
            continue
        except OSError as e:
            errors.append(f"{name}: failed to run — {e}")
            continue

        if result.returncode != 0:
            stderr = result.stderr.strip()
            errors.append(f"{name}: exited {result.returncode}"
                          + (f" ({stderr})" if stderr else ""))
            continue

        if not result.stdout.strip():
            errors.append(f"{name}: produced no output")
            continue

        try:
            parsed = json.loads(result.stdout)
        except json.JSONDecodeError as e:
            errors.append(f"{name}: invalid JSON — {e}")
            continue

        # Accept both a single source object and an array of sources
        accepted, ve = accept_fragments(parsed, name)
        errors.extend(ve)
        fragments.extend(accepted)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index, cross_errors = build_index(fragments, now)
    errors.extend(cross_errors)
    fragments = index["sources"]

    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "tide-current-index.json")

    needs_update = True
    if os.path.exists(index_path):
        with open(index_path) as f:
            existing = json.load(f)
        # Strip volatile timestamps from top level and each source fragment
        def strip_volatile(obj):
            if isinstance(obj, dict):
                return {k: strip_volatile(v) for k, v in obj.items()
                        if k not in ("generated", "last_checked")}
            if isinstance(obj, list):
                return [strip_volatile(i) for i in obj]
            return obj
        if strip_volatile(existing) == strip_volatile(index):
            needs_update = False

    if needs_update:
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)
        print(f"  Written {index_path} with {len(fragments)} sources", file=sys.stderr)
    else:
        print(f"  {index_path} unchanged", file=sys.stderr)

    if errors:
        print("\nWarnings / errors:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
