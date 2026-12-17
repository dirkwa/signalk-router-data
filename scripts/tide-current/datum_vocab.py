#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Vertical datum vocabulary for water-level files and the catalog.

One table, stdlib only: used by the GRIB2 generators (via waterlevel.py,
which re-exports these names), by the catalog collectors and by
generate_index.py. See specs/tide-current-catalog.md (water level) for the
meaning of each value.
"""

# Catalog `vertical_datum` -> file name tag (`<rid>_wl_<tag>.grb2`).
DATUM_TAGS = {
    "model_native": "native",
    "msl": "msl",
    "lat": "lat",
    "mllw": "mllw",
    "chs_cd": "cd",
    "igld85": "igld85",
    "lwd": "lwd",
}

# Catalog `vertical_datum` -> S-100 vertical datum name; None where the datum
# is not an S-100 value (a model's own level) or is a local datum with no
# S-100 enumeration of its own. The description is for humans.
DATUM_S100 = {
    "model_native": None,
    "msl": "meanSeaLevel",
    "lat": "lowestAstronomicalTide",
    "mllw": "meanLowerLowWater",
    "chs_cd": "Canadian chart datum (local)",
    "igld85": "International Great Lakes Datum 1985 (local)",
    "lwd": "Great Lakes Low Water Datum (local)",
}

# Catalog `datum_method`: how the file's level was put on its datum.
DATUM_METHODS = ("raw", "model_mdt", "model_mean", "provider_field",
                 "official_grid", "tide_model_grid")

# Method -> datums it may be used with, and the reverse.
METHODS_FOR_DATUM = {
    "model_native": ("raw",),
    "msl": ("model_mdt", "model_mean", "provider_field", "official_grid"),
    "lat": ("official_grid", "tide_model_grid"),
    "mllw": ("provider_field", "official_grid"),
    "chs_cd": ("official_grid",),
    "igld85": ("official_grid",),
    "lwd": ("official_grid",),
}


def wl_filename(rid: str, vertical_datum: str) -> str:
    try:
        tag = DATUM_TAGS[vertical_datum]
    except KeyError:
        raise ValueError(f"{rid}: unknown vertical datum {vertical_datum!r} "
                         f"(known: {', '.join(DATUM_TAGS)})") from None
    return f"{rid}_wl_{tag}.grb2"
