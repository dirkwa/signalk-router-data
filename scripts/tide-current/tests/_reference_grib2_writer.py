# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""FROZEN REFERENCE, do not edit or refactor.

Verbatim copy of write_msg/encode_grib2 from grib2_writer.py as of origin/main
before the scalar refactor. Tests compare the live encode_grib2 against this
byte for byte, which is independent of the eccodes version (unlike committed
sha256 hashes)."""

import os

import numpy as np

MISSING_VALUE = -9999.0


def write_msg(f, data, valid, lat0, lon0, inc_lat, inc_lon, ni, nj, date_val, time_val, step, is_u,
              bits_per_value=None):
    import eccodes as ec

    gid = ec.codes_grib_new_from_samples("GRIB2")
    try:
        ec.codes_set(gid, "centre", 7)  # NCEP/US (NOAA-derived data); also used for Copernicus-derived output
        ec.codes_set(gid, "dataDate", date_val)
        ec.codes_set(gid, "dataTime", time_val)
        ec.codes_set(gid, "stepRange", step)
        ec.codes_set(gid, "stepType", "instant")
        ec.codes_set(gid, "typeOfLevel", "surface")
        ec.codes_set(gid, "level", 0)
        ec.codes_set(gid, "gridType", "regular_ll")
        ec.codes_set(gid, "Ni", ni)
        ec.codes_set(gid, "Nj", nj)
        ec.codes_set(gid, "latitudeOfFirstGridPointInDegrees", lat0)
        ec.codes_set(gid, "longitudeOfFirstGridPointInDegrees", lon0)
        # Last grid point is derived from first point + (N-1)*increment so
        # it is exactly consistent with Ni/Nj and the increments, rather
        # than an independently-measured corner that could disagree by a
        # fraction of a cell with the declared increment.
        ec.codes_set(gid, "latitudeOfLastGridPointInDegrees", lat0 + (nj - 1) * inc_lat)
        ec.codes_set(gid, "longitudeOfLastGridPointInDegrees", lon0 + (ni - 1) * inc_lon)
        ec.codes_set(gid, "iDirectionIncrementInDegrees", abs(inc_lon))
        ec.codes_set(gid, "jDirectionIncrementInDegrees", abs(inc_lat))
        # Callers are responsible for flipping their arrays to ascending
        # (south->north / west->east) before calling in — this is always
        # that scan order.
        ec.codes_set(gid, "iScansNegatively", 0)
        ec.codes_set(gid, "jScansPositively", 1)
        ec.codes_set(gid, "discipline", 10)
        ec.codes_set(gid, "parameterCategory", 1)
        # 2 = u-component (eastward), 3 = v-component (northward) — the
        # plugin (src/gribcurrents.ts isCurrentField/buildSlots) pairs
        # strictly on params (2,3) or (0,1); u=1/v=2 would be silently
        # misread as something else entirely.
        ec.codes_set(gid, "parameterNumber", 2 if is_u else 3)
        ec.codes_set(gid, "packingType", "grid_simple")
        # None keeps eccodes' default (24 bits). 12 bits still resolves
        # currents to ~1 mm/s; see generate_dcsm_gribs.py.
        if bits_per_value is not None:
            ec.codes_set(gid, "bitsPerValue", int(bits_per_value))
        ec.codes_set(gid, "bitmapPresent", 1)
        ec.codes_set(gid, "missingValue", MISSING_VALUE)
        out = data.astype(np.float64)
        out[~valid] = MISSING_VALUE
        ec.codes_set_values(gid, out.ravel())
        ec.codes_write(gid, f)
    finally:
        ec.codes_release(gid)


def encode_grib2(lat0, lon0, inc_lat, inc_lon, ni, nj, all_u, all_v, all_valid_u, all_valid_v, hours, bd, bt, path,
                 bits_per_value=None):
    # Written to a temp name and renamed only on success: the workflows
    # upload every ./*.grb2 in the output dir, so a failed encode must never
    # leave a truncated file under the final name (it would clobber the
    # previous good release asset).
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            for h, u, v, valid_u, valid_v in zip(hours, all_u, all_v, all_valid_u, all_valid_v):
                write_msg(f, u, valid_u, lat0, lon0, inc_lat, inc_lon, ni, nj, bd, bt, h, True,
                          bits_per_value)
                write_msg(f, v, valid_v, lat0, lon0, inc_lat, inc_lon, ni, nj, bd, bt, h, False,
                          bits_per_value)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
