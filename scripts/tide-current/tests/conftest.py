# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Put scripts/tide-current on sys.path so tests can import the modules directly."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# The index workflow sets this once the LAT separation grids are on their
# release; the tests build the catalog as that workflow does.
os.environ.setdefault("LAT_SEPARATION_RELEASED", "1")
