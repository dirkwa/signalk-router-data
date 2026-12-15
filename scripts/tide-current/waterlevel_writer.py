# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Check and write the water-level file of a region, shared by every generator
(CMEMS, DCSM-style, NOAA OFS, ECCC CIOPS). Imports only numpy, grib2_writer
and waterlevel, so a generator that runs without xarray/copernicusmarine (CIOPS:
netCDF4 only) can use it.

The `arr` dict a caller passes to write_waterlevel:

    lat0, lon0, inc_lat, inc_lon, ni, nj   grid, as for encode_grib2
    bd, bt                                 base date (YYYYMMDD) and time (HHMM)
    hours       lead hour per currents step
    valid       currents validity per currents step (nj, ni) bool
    wl          water level per step (nj, ni) float, or None: no water level
    wl_valid    water-level validity per step (nj, ni) bool
    wl_hours    optional: lead hour per water-level step (default: hours)

`r` is the region config: vertical_datum (required), and optionally
clip_wl_to_currents, max_clipped_fraction and the check_waterlevel keys.
Water level is optional: any problem returns None and prints the reason,
the currents are never touched.

Requires: numpy.
"""

import os
import sys
import traceback

import numpy as np

from grib2_writer import (
    CATEGORY_SURFACE_PROPERTIES, PARAM_SEA_LEVEL_DEVIATION, encode_scalar_grib2,
)
from waterlevel import (
    DEFAULT_MIN_WET_FRACTION, MIN_STEPS_FOR_TIDAL_CHECK, WL_BITS_PER_VALUE, check_waterlevel, wl_filename,
)

# A water-level source may lack a few hours of the currents. A few missing
# hours are tolerated, a short forecast is not shipped silently.
DEFAULT_MIN_WL_STEP_FRACTION = 0.9
# clip_wl_to_currents: the most water-level cells (share of the valid ones)
# that may lie outside the currents mask before the file is refused anyway.
DEFAULT_MAX_CLIPPED_FRACTION = 0.10


def _clip_to_currents(rid, r, arr, hours):
    """Drop water-level cells outside the currents mask, for models whose
    water level is defined on more coastal cells than their currents (NWS:
    the same 68-805 cells per region at every step, live 2026-12-15). Refuses
    (False) when more than max_clipped_fraction of the water-level cells would
    go, since that points to a misaligned grid rather than a coastline."""
    max_frac = r.get("max_clipped_fraction", DEFAULT_MAX_CLIPPED_FRACTION)
    cur = dict(zip(arr["hours"], arr["valid"]))
    clipped, worst = [], 0
    for h, wv in zip(hours, arr["wl_valid"]):
        cv = cur.get(h)
        if cv is None:  # hours without currents are reported by check_waterlevel
            clipped.append(wv)
            continue
        out = int((wv & ~cv).sum())
        n = int(wv.sum())
        if n and out / n > max_frac:
            print(f"  {rid}: water level not written: +{h} h has {out} of {n} cells outside "
                  f"the currents mask (more than {100 * max_frac:.0f}%)", file=sys.stderr)
            return False
        worst = max(worst, out)
        clipped.append(wv & cv)
    arr["wl_valid"] = clipped
    if worst:
        print(f"  {rid}: water level clipped to the currents mask "
              f"(up to {worst} cells per step)", file=sys.stderr)
    return True


def write_waterlevel(rid, r, arr, out_dir):
    """Check the water-level fields and write `<rid>_wl_<datum>.grb2` if they
    pass. Returns the path, or None (nothing written) when the check fails or
    there is no water level. The hours are arr["wl_hours"] when a second
    dataset set them, else the currents' hours."""
    if arr["wl"] is None:
        print(f"  {rid}: water level skipped: no usable water-level variable", file=sys.stderr)
        return None
    hours = arr["hours"] if arr.get("wl_hours") is None else arr["wl_hours"]
    if r.get("clip_wl_to_currents"):
        if not _clip_to_currents(rid, r, arr, hours):
            return None
    problems = check_waterlevel(arr["wl"], arr["wl_valid"], hours,
                                currents_valid=arr["valid"], currents_hours=arr["hours"],
                                cfg=r)
    if problems:
        print(f"  {rid}: water level failed checks, not written:", file=sys.stderr)
        for p in problems:
            print(f"    - {p}", file=sys.stderr)
        return None
    if len(hours) >= MIN_STEPS_FOR_TIDAL_CHECK:
        # Logged so min_tidal_std_m can be tuned from the workflow logs.
        always = np.stack(arr["wl_valid"]).all(axis=0)
        std = np.std(np.stack([np.asarray(f)[always] for f in arr["wl"]]), axis=0)
        print(f"  {rid}: water level median temporal std {float(np.median(std)):.3f} m",
              file=sys.stderr)
    wl_path = os.path.join(out_dir, wl_filename(rid, r["vertical_datum"]))
    encode_scalar_grib2(
        arr["lat0"], arr["lon0"], arr["inc_lat"], arr["inc_lon"], arr["ni"], arr["nj"],
        arr["wl"], arr["wl_valid"], hours, arr["bd"], arr["bt"], wl_path,
        category=CATEGORY_SURFACE_PROPERTIES, parameter=PARAM_SEA_LEVEL_DEVIATION,
        bits_per_value=WL_BITS_PER_VALUE,
    )
    return wl_path


def enough_wl_steps(rid, r, n_wl, n_currents):
    """True when n_wl of the n_currents steps (at least
    r["min_wl_step_fraction"], default 0.9) have water level; else prints the
    reason and returns False, so a short forecast is dropped, not shipped."""
    min_fraction = r.get("min_wl_step_fraction", DEFAULT_MIN_WL_STEP_FRACTION)
    if n_wl == 0 or n_wl / n_currents < min_fraction:
        print(f"  {rid}: no water level: only {n_wl} of {n_currents} currents steps have it "
              f"(minimum {100 * min_fraction:.0f}%)", file=sys.stderr)
        return False
    return True


def wl_hour_usable(r, wl_valid, cur_valid):
    """False when one hour's water level covers less than r["min_wet_fraction"]
    (default as in check_waterlevel) of that hour's currents cells, e.g. a
    readable but all-NaN field. Such an hour is dropped like a missing one, so
    enough_wl_steps decides whether the file is still worth writing, instead of
    one bad hour failing the whole check. An hour without any currents cell
    is unusable too: it would leave check_waterlevel an empty intersection."""
    n_cur = int(cur_valid.sum())
    if n_cur == 0:
        return False
    return int(wl_valid.sum()) / n_cur >= r.get("min_wet_fraction", DEFAULT_MIN_WET_FRACTION)


def try_write_waterlevel(rid, r, arr, out_dir):
    """write_waterlevel that never raises: True when the file was written. Any
    error is logged and only costs the water-level file."""
    try:
        return write_waterlevel(rid, r, arr, out_dir) is not None
    except Exception as e:
        print(f"  {rid}: water level ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
        traceback.print_exc()
        return False
