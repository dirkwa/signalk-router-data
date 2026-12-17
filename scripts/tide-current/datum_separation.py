#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Catalog side of the LAT separation grids (type `grib2-datum-separation`,
specs/tide-current-catalog.md section 10).

The grids are made by generate_datum_separation.py and hosted on the release
RELEASE_TAG; MANIFEST, committed beside this file, lists them with their
hashes. From it this module builds the separation source (printed by
sources/lat_separation.py) and the `datum_conversions` of each water-level
file that has a grid (used by catalog_waterlevel.py), so both always name
the same grids. A grid's file name carries its hash, so a rebuilt grid never
replaces what an older index lists. The index workflow leaves the
separations in only once it has seen every listed grid on the release
(RELEASED_ENV, set from this module's `missing`); any other run leaves them
out.

Stdlib only, no network: the collectors and generate_index.py run without
numpy.
"""

import json
import os
import sys

# Off: neither the separation source nor the water-level files' pointers to
# it reach the catalog (a pointer to a missing source drops its water level).
PUBLISH_TO_CATALOG = True
# Set to "1" by the index workflow once it has seen every listed grid on the
# release. Without it (a local run, a failed check) the separations stay out,
# so no index lists a grid that cannot be downloaded.
RELEASED_ENV = "LAT_SEPARATION_RELEASED"
SOURCE_ID = "lat_separation"
RELEASE_TAG = "datum-separation"
RELEASE_BASE = f"https://github.com/marcelrv/signalk-router-data/releases/download/{RELEASE_TAG}"
MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datum_separation.json")

# Credit for the CMEMS mean dynamic topography a grid takes from a model's
# static files (catalog id of the currents source -> product DOI).
_CMEMS_DOI = {
    "cmems_ibi": "https://doi.org/10.48670/moi-00027",
    "cmems_nws": "https://doi.org/10.48670/moi-00054",
    "cmems_med": "https://doi.org/10.48670/mds-00359",
}


def published() -> bool:
    return PUBLISH_TO_CATALOG and os.environ.get(RELEASED_ENV) == "1"


def missing(released_names, manifest: dict | None = None) -> list:
    """Listed grids that are not among the release's asset names."""
    names = set(released_names)
    return [g["filename"] for g in (manifest or load())["grids"] if g["filename"] not in names]


def load(path: str | None = None) -> dict:
    """The committed list of grids; an empty one when there is none."""
    path = path or MANIFEST
    if not os.path.exists(path):
        return {"grids": []}
    with open(path) as f:
        return json.load(f)


def conversions_for(currents_source_id: str, rid: str, vertical_datum: str,
                    manifest: dict | None = None) -> list:
    """`datum_conversions` of the water-level file of region `rid` (of the currents
    source `currents_source_id`) on `vertical_datum`."""
    if not published():
        return []
    grids = (manifest or load())["grids"]
    return [{"to_datum": g["to_datum"], "source_id": SOURCE_ID, "region_id": rid}
            for g in grids if g["currents_source_id"] == currents_source_id
            and g["region_id"] == rid and g["from_datum"] == vertical_datum]


def _polygon(b: dict) -> list:
    return [[[b["min_lon"], b["min_lat"]], [b["max_lon"], b["min_lat"]],
             [b["max_lon"], b["max_lat"]], [b["min_lon"], b["max_lat"]],
             [b["min_lon"], b["min_lat"]]]]


def source(manifest: dict | None = None) -> dict | None:
    """The `grib2-datum-separation` source, or None when no grid is listed."""
    manifest = manifest or load()
    grids = manifest["grids"]
    if not grids:
        return None
    files = [{
        "filename": g["filename"],
        "url": f"{RELEASE_BASE}/{g['filename']}",
        "sha256": g["sha256"],
        "size_bytes": g["size_bytes"],
        "region_id": g["region_id"],
        "from_datum": g["from_datum"],
        "to_datum": g["to_datum"],
        "datum_method": g["datum_method"],
    } for g in grids]
    polygons = [_polygon(g["bounds"]) for g in grids]
    pts = [pt for poly in polygons for ring in poly for pt in ring]
    dois = sorted({_CMEMS_DOI[g["currents_source_id"]] for g in grids
                   if g["currents_source_id"] in _CMEMS_DOI})
    parts = [
        "Static grids that turn a water-level forecast of this index into a level above "
        "Lowest Astronomical Tide (level_lat = level + separation), one per region on the grid "
        "of its water-level file, made by signalk-router-data scripts "
        "(https://github.com/marcelrv/signalk-router-data). LAT below mean sea level comes from "
        "the MSL-LAT surface (datums/msl-lat.gz), which leans towards less water: use it for "
        "an estimate of the tide above chart datum, never for under-keel clearance.",
        manifest["surface_attribution"] + ".",
    ]
    if dois:
        parts.append("Mean dynamic topography of the model water levels: Generated using E.U. "
                     f"Copernicus Marine Service Information ({', '.join(dois)}).")
    return {
        "id": SOURCE_ID,
        "source": "signalk-router-data",
        "type": "grib2-datum-separation",
        "quantity": "datum_separation",
        "units": "m",
        "name": "Datum separations to LAT for the water-level forecasts",
        "description": " ".join(parts),
        "contributor": "signalk-router-data",
        "url": "https://github.com/marcelrv/signalk-router-data/tree/main/scripts/EOT20",
        "tags": ["grib2", "datum", "lat", "water-level", "static"],
        "region": {
            "name": "Regions of the water-level forecasts",
            "bounding_box": {"min_lat": min(p[1] for p in pts), "min_lon": min(p[0] for p in pts),
                             "max_lat": max(p[1] for p in pts), "max_lon": max(p[0] for p in pts)},
            "boundary_geometry": {"type": "MultiPolygon", "coordinates": polygons},
        },
        "update_check": {"method": "sha256", "last_checked": ""},
        "files": files,
    }


if __name__ == "__main__":
    # The release's asset names, one per line, on stdin: lists the grids
    # still missing there and exits 1 if there are any.
    gone = missing(line.strip() for line in sys.stdin)
    for name in gone:
        print(name)
    sys.exit(1 if gone else 0)
