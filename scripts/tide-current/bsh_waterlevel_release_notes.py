#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Emit the markdown body of the rolling `bsh-waterlevel-latest` GitHub release
(generate_bsh_waterlevel.py), built from sources/bsh_currents.py so the region
table never drifts from what the generator writes. This release holds water
level only: the BSH surface currents are BSH's own files on the BSH FTP.
Stdlib-only.

Usage:
    python3 bsh_waterlevel_release_notes.py > notes.md
"""

import os
import sys

from currents_release_notes import _COMMON_FOOTER, _coverage
from datum_vocab import wl_filename

_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import bsh_currents  # noqa: E402

TITLE = "Water Level Forecasts — North Sea and Baltic Sea (BSH HBM)"
FORECAST_HOURS = 72  # generate_bsh_waterlevel.DEFAULT_FORECAST_HOURS (that module needs numpy)

GRIDS = {
    "ku": "30″ lat × 50″ lon (≈0.5 nmi), HBM fine coastal grid",
    "noku": "3′ lat × 5′ lon (≈3 nmi), HBM coarse grid",
}


def notes() -> str:
    base = bsh_currents.WATERLEVEL_RELEASE_BASE
    head = ["Region", "Download", "Coverage", "Grid", "Forecast"]
    lines = [
        "Rolling data release: gridded **water level forecasts** for the BSH surface-current "
        "regions in the North Sea and the Baltic Sea, regenerated twice a day from the 00 and "
        "12 UTC runs of the BSH operational circulation model HBM (elevation product `elev_ku` "
        "/ `elev_noku`). "
        "Each file is on exactly the grid of the matching BSH surface-current file "
        "(`Current_<area>_<cycle>_<day>.grb2` on the BSH FTP), so the two line up cell for cell.",
        "",
        "Updated twice daily, about 08:30 and 20:30 UTC.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join("-" * (len(h) + 2) for h in head) + "|",
    ]
    for r in bsh_currents.REGIONS:
        rid = r["region_id"]
        cfg = bsh_currents.WATERLEVEL_REGIONS[rid]
        if cfg.get("waterlevel", True) is False:
            row = [r["name"], "— (no HBM water-level grid for the Elbe)", _coverage(r["bounds"]),
                   "—", "—"]
        else:
            fname = wl_filename(rid, cfg["vertical_datum"])
            row = [r["name"], f"[{fname}]({base}/{fname})", _coverage(r["bounds"]),
                   GRIDS[cfg["hbm_grid"]], f"+{FORECAST_HOURS} h, hourly"]
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "- **Model level, NOT chart datum.** The values are HBM's sea surface elevation above the "
        "model reference level (file names end in `_wl_native`). Do not add them to charted "
        "depths or use them as a depth reference.",
        "- GRIB2, one message per hour: discipline 10, category 3, parameter 1 (sea surface height), "
        "12-bit packing (≈4 mm steps). Dry tidal flats are missing values, as in the model.",
        *_COMMON_FOOTER,
        "- Data provided by Bundesamt für Seeschifffahrt und Hydrographie (BSH), "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the model's "
        "quarter-hourly elevation is cut to the grid of each BSH surface-current region, reduced "
        "to full hours and re-encoded as GRIB2. These repackaged files are **not an official BSH "
        "product** and are not endorsed by BSH — do not use for primary navigation.",
        "- Background: [#27](https://github.com/marcelrv/signalk-router-data/issues/27).",
    ]
    return "\n".join(lines)


def main() -> None:
    print(notes())


if __name__ == "__main__":
    main()
