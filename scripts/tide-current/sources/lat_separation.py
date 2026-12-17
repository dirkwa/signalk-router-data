#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Source collector: the LAT separation grids of the water-level forecasts
(type `grib2-datum-separation`), from the list committed in
datum_separation.json (see datum_separation.py, which also holds
PUBLISH_TO_CATALOG). Stdlib only; it does not download anything.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import datum_separation  # noqa: E402


def main() -> None:
    src = datum_separation.source() if datum_separation.PUBLISH_TO_CATALOG else None
    json.dump([src] if src else [], sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
