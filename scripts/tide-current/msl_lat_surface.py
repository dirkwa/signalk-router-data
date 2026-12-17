#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Reader for the MSL-LAT separation surface (`datums/msl-lat.gz`, built by
scripts/EOT20/msl_lat.py): how far LAT lies below mean sea level.

The file holds several grids, best first; a position takes its value from the
first grid that has one there. Within a grid, the value is the bilinear mean of
the cell corners that have one; a position with none (a coastal model cell)
takes the nearest corner with a value within SEARCH_CELLS cells, so a model's
coastal node keeps a separation. See scripts/EOT20/README.md for the format.

Requires: numpy.
"""

import gzip
import json

import numpy as np

MAGIC = b"MSLLAT2"
SEARCH_CELLS = 2


def read(path):
    """(header, [(grid, values float32 (nj, ni) with NaN for no value)])."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    first = raw.index(b"\n")
    if raw[:first] != MAGIC:
        raise ValueError(f"{path}: not an {MAGIC.decode()} file")
    second = raw.index(b"\n", first + 1)
    header = json.loads(raw[first + 1:second])
    grids = []
    offset = second + 1
    for g in header["grids"]:
        n = g["ni"] * g["nj"]
        values = np.frombuffer(raw, dtype="<u2", count=n, offset=offset).reshape(g["nj"], g["ni"])
        offset += 2 * n
        metres = values.astype(np.float32) * np.float32(g["scale"])
        metres[values == g["nodata"]] = np.nan
        grids.append((g, metres))
    if offset != len(raw):
        raise ValueError(f"{path}: {len(raw) - offset} bytes after the last grid")
    return header, grids


def _sample_grid(grid, values, lat, lon):
    ni, nj = grid["ni"], grid["nj"]
    is_global = abs(ni * grid["di"] - 360) < grid["di"] / 2
    dlon = lon - grid["lon0"]
    dlon = np.mod(dlon, 360) if is_global else np.mod(dlon + 180, 360) - 180
    x = dlon / grid["di"]
    y = (lat - grid["lat0"]) / grid["dj"]
    i0 = np.floor(x).astype(np.int64)
    j0 = np.floor(y).astype(np.int64)
    wx = x - i0
    wy = y - j0

    def at(i, j):
        inside = (j >= 0) & (j < nj)
        if is_global:
            i = np.mod(i, ni)
        else:
            inside &= (i >= 0) & (i < ni)
        out = np.full(i.shape, np.nan, dtype=np.float64)
        out[inside] = values[j[inside], i[inside]]
        return out

    total = np.zeros(lat.shape)
    weight = np.zeros(lat.shape)
    for di, dj, w in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)),
                      (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
        v = at(i0 + di, j0 + dj)
        ok = np.isfinite(v)
        total[ok] += v[ok] * w[ok]
        weight[ok] += w[ok]
    with np.errstate(invalid="ignore"):
        result = np.where(weight > 0, total / np.where(weight > 0, weight, 1), np.nan)

    for r in range(1, SEARCH_CELLS + 1):
        todo = np.isnan(result)
        if not todo.any():
            break
        best = np.full(lat.shape, np.nan)
        best_d = np.full(lat.shape, np.inf)
        for dj in range(-r, r + 2):
            for di in range(-r, r + 2):
                v = at(i0 + di, j0 + dj)
                d = (i0 + di - x) ** 2 + (j0 + dj - y) ** 2
                better = todo & np.isfinite(v) & (d < best_d)
                best[better] = v[better]
                best_d[better] = d[better]
        result[todo] = best[todo]
    return result


def separation(grids, lat, lon):
    """Metres LAT lies below MSL at each position (NaN where no grid has a value)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    result = np.full(lat.shape, np.nan)
    for grid, values in grids:
        todo = np.isnan(result)
        if not todo.any():
            break
        result[todo] = _sample_grid(grid, values, lat[todo], lon[todo])
    return result
