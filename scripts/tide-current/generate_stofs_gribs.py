#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
GRIB2 generator for NOAA STOFS-2D-Global forecast currents and water
levels, for Pacific islands without a regional model (New Caledonia).

Pipeline: pick the newest run on the NODD bucket -> find the region's mesh
nodes and triangles (cached between runs) -> read only those nodes' values
from the run's files with HTTP range requests -> interpolate linearly on the
model's own triangles onto a regular lat/lon grid -> write the currents
(u, v per hour) as `<rid>_currents.grb2` and, if it passes the shared checks,
the water level as `<rid>_wl_msl.grb2` (waterlevel_writer).

Source facts (checked on real runs, Dec 2026):
  - stofs_2d_glo.YYYYMMDD/stofs_2d_glo.tCCz.fields.cwl.vel.nc is netCDF
    classic (CDF1, ~39 GB): x, y, element (1-based, nfaces x 3) and depth
    as fixed variables, then one record per hour holding time, u-vel and
    v-vel (float64, m/s, depth-averaged) for all 12.8 M nodes. A record
    variable's values for one hour are contiguous, so the nodes of one
    region are a few range requests per variable and hour.
  - ...fields.cwl.nc is netCDF-4 (HDF5, ~10 GB): zeta (time x node, float32,
    "Corrected Water Level", metres above local mean sea level) in
    uncompressed chunks of one hour x ~3.2 M nodes, so it is read by range
    the same way once the chunk offsets are known. Dry nodes hold -99999.
  - 186 hourly steps: 6 h nowcast, then +1..+180 h. The time axis counts
    seconds from a base date that changes between runs; the run's own time
    is in the global attribute rundes ("2026121300 :-6 hr nowcast ...").
  - The files of a run appear ~3.5-4 h after its analysis time.
  - The mesh nodes of one area are numbered close together (New Caledonia:
    nodes 3.35 M to 3.84 M), so the merged ranges stay few.

Interpolation: a target point inside a mesh triangle takes the triangle's
linear (barycentric) interpolation; the mesh ends at the coast, so water is
never interpolated across land. A point outside every triangle takes the
nearest node if it is within half a target-cell diagonal (the coastline
half-cell, as in the DCSM files); everything else is missing. Water level is
missing where a contributing node is dry; currents there read 0.

Usage:
    python generate_stofs_gribs.py [--output-dir DIR] [--regions r1,r2]
        [--run YYYYMMDDHH] [--mesh-cache DIR] [--forecast-hours N]

Requires: numpy, scipy, h5py, fsspec, aiohttp, eccodes, netCDF4 (imported by generate_dcsm_gribs).
"""

import argparse
import os
import struct
import sys
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import fsspec
import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from grib2_writer import encode_grib2, retry
from waterlevel_writer import try_write_waterlevel
from generate_dcsm_gribs import KM_PER_DEG_LAT, _project, target_axes

_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)
import noaa_stofs  # noqa: E402

REGIONS = noaa_stofs.REGIONS

# Nodes this far outside a region box are still read, so the triangles
# reach the box edges.
CROP_MARGIN_DEG = 0.1
# Two runs of wanted nodes closer than this are fetched as one range: a
# request costs more than reading a few kB more.
MERGE_GAP_NODES = 4096
# Fixed mesh variables are read in pieces of this size.
PIECE_BYTES = 32 << 20
FETCH_THREADS = 16
REQUEST_TIMEOUT_S = 120
DRY = -99999.0
HEADER_BYTES = 1 << 16
# How many triangles nearest a target point are tested for containing it.
CANDIDATE_TRIANGLES = 12
USER_AGENT = "signalk-router-data (+https://github.com/marcelrv/signalk-router-data)"


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _get_range(url: str, start: int, length: int) -> bytes:
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{start + length - 1}", "User-Agent": USER_AGENT})
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:
                data = r.read()
            if len(data) != length:
                raise RuntimeError(f"short read: {len(data)} of {length} bytes")
            return data
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"range {start}+{length} of {url}: {e}") from e
            time.sleep(5 * attempt)


def _exists(url: str) -> bool:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60):
            return True
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return False
        raise


def fetch_all(jobs: list) -> list:
    """[(url, start, length), ...] -> their bytes, in order, in parallel."""
    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        return list(pool.map(lambda j: _get_range(*j), jobs))


# ---------------------------------------------------------------------------
# Run selection
# ---------------------------------------------------------------------------

def run_urls(run: datetime) -> dict:
    base = f"{noaa_stofs.BUCKET_URL}/stofs_2d_glo.{run:%Y%m%d}/stofs_2d_glo.t{run:%H}z.fields"
    return {"vel": f"{base}.cwl.vel.nc", "cwl": f"{base}.cwl.nc"}


def pick_run(wanted: datetime = None) -> datetime:
    """The newest run of the last two days whose two files are both up."""
    if wanted is not None:
        candidates = [wanted]
    else:
        now = datetime.now(timezone.utc)
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        candidates = sorted((day - timedelta(days=d) + timedelta(hours=int(c))
                             for d in (0, 1, 2) for c in noaa_stofs.CYCLES), reverse=True)
        candidates = [r for r in candidates if r <= now]
    for run in candidates:
        if all(retry(_exists, label="HEAD", url=u) for u in run_urls(run).values()):
            return run
    raise RuntimeError("no complete STOFS-2D-Global run found" if wanted is None
                       else f"run {wanted:%Y%m%d%H} is not (yet) on the bucket")


# ---------------------------------------------------------------------------
# netCDF classic header (CDF1/CDF2)
# ---------------------------------------------------------------------------

_NC_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}
_NC_DTYPES = {4: ">i4", 5: ">f4", 6: ">f8"}


def parse_cdf_header(b: bytes) -> dict:
    """Name -> {shape, dtype, begin, record} of every variable, plus
    numrecs and recsize, from a netCDF classic header."""
    if b[:3] != b"CDF" or b[3] not in (1, 2):
        raise RuntimeError(f"not a netCDF classic file: {b[:4]!r}")
    offset_size = 8 if b[3] == 2 else 4
    p = 4

    def i32():
        nonlocal p
        v = struct.unpack(">i", b[p:p + 4])[0]
        p += 4
        return v

    def name():
        nonlocal p
        n = i32()
        s = b[p:p + n].decode()
        p += (n + 3) // 4 * 4
        return s

    def skip_atts():
        nonlocal p
        i32()
        for _ in range(i32()):
            name()
            nc_type, count = i32(), i32()
            p += (count * _NC_SIZES[nc_type] + 3) // 4 * 4

    numrecs = i32()
    i32()
    dims = [(name(), i32()) for _ in range(i32())]
    skip_atts()
    i32()
    out, recsize = {}, 0
    for _ in range(i32()):
        vname = name()
        ids = [i32() for _ in range(i32())]
        skip_atts()
        nc_type, vsize = i32(), i32()
        begin = struct.unpack(">q" if offset_size == 8 else ">i", b[p:p + offset_size])[0]
        p += offset_size
        record = bool(ids) and dims[ids[0]][1] == 0
        shape = tuple(dims[k][1] for k in ids[1 if record else 0:])
        if record:
            recsize += vsize
        if p > len(b):
            raise RuntimeError("netCDF header longer than the bytes read")
        out[vname] = {"shape": shape, "dtype": _NC_DTYPES.get(nc_type), "begin": begin, "record": record}
    return {"vars": out, "numrecs": numrecs, "recsize": recsize}


def read_fixed(url: str, var: dict) -> np.ndarray:
    dt = np.dtype(var["dtype"])
    total = int(np.prod(var["shape"])) * dt.itemsize
    jobs = [(url, var["begin"] + s, min(PIECE_BYTES, total - s)) for s in range(0, total, PIECE_BYTES)]
    return np.frombuffer(b"".join(fetch_all(jobs)), dtype=dt).reshape(var["shape"])


# ---------------------------------------------------------------------------
# Mesh of one region
# ---------------------------------------------------------------------------

def node_ranges(nodes: np.ndarray) -> list:
    """Sorted node indices -> [(first, count), ...] with small gaps merged."""
    breaks = np.nonzero(np.diff(nodes) > MERGE_GAP_NODES)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [nodes.size - 1]])
    return [(int(nodes[s]), int(nodes[e] - nodes[s] + 1)) for s, e in zip(starts, ends)]


def gather(chunks: list, ranges: list, nodes: np.ndarray) -> np.ndarray:
    """Values of `nodes` from the per-range arrays read for `ranges`."""
    firsts = np.array([f for f, _ in ranges])
    k = np.searchsorted(firsts, nodes, side="right") - 1
    flat = np.concatenate(chunks)
    base = np.concatenate([[0], np.cumsum([c.size for c in chunks])[:-1]])
    return flat[base[k] + nodes - firsts[k]]


def build_mesh(url: str, hdr: dict, bounds: dict) -> dict:
    v = hdr["vars"]
    x, y = read_fixed(url, v["x"]), read_fixed(url, v["y"])
    m = CROP_MARGIN_DEG
    keep = ((x >= bounds["min_lon"] - m) & (x <= bounds["max_lon"] + m)
            & (y >= bounds["min_lat"] - m) & (y <= bounds["max_lat"] + m))
    nodes = np.nonzero(keep)[0]
    if nodes.size == 0:
        raise RuntimeError("region lies outside the model mesh")
    local = np.full(x.size, -1, dtype=np.int64)
    local[nodes] = np.arange(nodes.size)
    tris = []
    el = v["element"]
    row_bytes = 3 * 4
    rows = el["shape"][0]
    step = PIECE_BYTES // row_bytes
    jobs = [(url, el["begin"] + r * row_bytes, min(step, rows - r) * row_bytes) for r in range(0, rows, step)]
    for data in fetch_all(jobs):
        e = np.frombuffer(data, dtype=">i4").reshape(-1, 3).astype(np.int64) - 1
        loc = local[e]
        tris.append(loc[(loc >= 0).all(axis=1)])
    return {"node_count": int(x.size), "nodes": nodes, "lon": x[nodes].astype(np.float64),
            "lat": y[nodes].astype(np.float64), "tris": np.concatenate(tris)}


def load_mesh(url: str, hdr: dict, rid: str, bounds: dict, cache_dir: str) -> dict:
    """The region's mesh, from the cache when the run's mesh still matches
    it (same node count, same coordinates at the cached nodes)."""
    path = os.path.join(cache_dir, f"{rid}_mesh.npz") if cache_dir else None
    if path and os.path.exists(path):
        c = dict(np.load(path))
        if int(c["node_count"]) == hdr["vars"]["x"]["shape"][0]:
            ranges = node_ranges(c["nodes"])
            xs = fetch_all([(url, hdr["vars"]["x"]["begin"] + f * 8, n * 8) for f, n in ranges])
            x = gather([np.frombuffer(b, ">f8") for b in xs], ranges, c["nodes"])
            if np.array_equal(x, c["lon"]):
                return c
        print(f"  {rid}: cached mesh no longer matches — rebuilding", file=sys.stderr)
    mesh = build_mesh(url, hdr, bounds)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, **mesh)
    return mesh


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------

def build_interpolator(mesh: dict, lats: np.ndarray, lons: np.ndarray):
    """Sparse (n_target x n_node) matrix and the target-valid mask."""
    lat0 = float(np.mean(lats))
    src = _project(mesh["lon"], mesh["lat"], lat0)
    lon_g, lat_g = np.meshgrid(lons, lats)
    tgt = _project(lon_g.ravel(), lat_g.ravel(), lat0)
    n_t = tgt.shape[0]
    tris = mesh["tris"]

    a, b, c = src[tris[:, 0]], src[tris[:, 1]], src[tris[:, 2]]
    _, cand = cKDTree((a + b + c) / 3).query(tgt, k=CANDIDATE_TRIANGLES)
    # Barycentric weights of every target in each of its candidates.
    ta, tb, tc = a[cand], b[cand], c[cand]
    v0, v1, v2 = tb - ta, tc - ta, tgt[:, None, :] - ta
    den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        wb = (v2[..., 0] * v1[..., 1] - v1[..., 0] * v2[..., 1]) / den
        wc = (v0[..., 0] * v2[..., 1] - v2[..., 0] * v0[..., 1]) / den
    wa = 1.0 - wb - wc
    eps = -1e-9
    inside = (wa >= eps) & (wb >= eps) & (wc >= eps) & np.isfinite(wa)
    has = inside.any(axis=1)
    first = inside.argmax(axis=1)
    idx_t = np.nonzero(has)[0]
    pick = first[idx_t]
    tri_of = cand[idx_t, pick]
    w = np.column_stack([wa[idx_t, pick], wb[idx_t, pick], wc[idx_t, pick]])
    w = np.clip(w, 0.0, 1.0)
    w /= w.sum(axis=1, keepdims=True)

    dx = abs(lons[1] - lons[0]) * KM_PER_DEG_LAT * np.cos(np.radians(lat0))
    dy = abs(lats[1] - lats[0]) * KM_PER_DEG_LAT
    radius = 0.5 * float(np.hypot(dx, dy))
    rest = np.nonzero(~has)[0]
    d, nn = cKDTree(src).query(tgt[rest], distance_upper_bound=radius)
    near = np.isfinite(d)
    idx_n = rest[near]

    mat = csr_matrix(
        (np.concatenate([w.ravel(), np.ones(idx_n.size)]),
         (np.concatenate([np.repeat(idx_t, 3), idx_n]),
          np.concatenate([tris[tri_of].ravel(), nn[near]]))),
        shape=(n_t, src.shape[0]))
    valid = np.zeros(n_t, dtype=bool)
    valid[idx_t] = True
    valid[idx_n] = True
    stats = {"interp": idx_t.size, "nearest": idx_n.size, "valid": int(valid.sum()), "total": n_t}
    return mat, valid.reshape(lat_g.shape), stats


# ---------------------------------------------------------------------------
# Water level (HDF5)
# ---------------------------------------------------------------------------

def open_cwl(url: str, run: datetime) -> dict:
    """Times (lead hours) and the byte layout of zeta in the cwl file."""
    f = fsspec.open(url, block_size=1 << 20, headers={"User-Agent": USER_AGENT}).open()
    h = h5py.File(f, "r")
    rundes = h.attrs["rundes"].decode() if isinstance(h.attrs["rundes"], bytes) else str(h.attrs["rundes"])
    if not rundes.startswith(f"{run:%Y%m%d%H}"):
        raise RuntimeError(f"cwl file is of run {rundes[:10]!r}, not {run:%Y%m%d%H}")
    tvar = h["time"]
    units = tvar.attrs["units"].decode()
    if not units.startswith("seconds since "):
        raise RuntimeError(f"unexpected time units {units!r}")
    base = datetime.strptime(units[len("seconds since "):][:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    leads = (tvar[:] - (run - base).total_seconds()) / 3600.0
    z = h["zeta"]
    if z.compression is not None or z.dtype != np.dtype("<f4") or z.chunks[0] != 1:
        raise RuntimeError(f"zeta layout changed: {z.dtype}, chunks {z.chunks}, {z.compression}")
    return {"h5": h, "file": f, "zeta": z, "leads": leads, "chunk": z.chunks[1]}


def zeta_jobs(url: str, cwl: dict, t: int, ranges: list) -> list:
    """Range requests for zeta at time index t over `ranges`: one list of
    requests per range, split at chunk borders."""
    per_range, C = [], cwl["chunk"]
    for first, count in ranges:
        jobs, i = [], first
        while i < first + count:
            c0 = i // C * C
            n = min(first + count, c0 + C) - i
            info = cwl["zeta"].id.get_chunk_info_by_coord((t, c0))
            jobs.append((url, info.byte_offset + (i - c0) * 4, n * 4))
            i += n
        per_range.append(jobs)
    return per_range


# ---------------------------------------------------------------------------
# Per region
# ---------------------------------------------------------------------------

def select_hours(leads: np.ndarray, min_hours: int, max_hours: int) -> list:
    """[(time index, lead hour), ...] for 0..max_hours; fails below min_hours."""
    picked = {int(round(L)): i for i, L in enumerate(leads)
              if 0 <= L <= max_hours + 1e-6 and abs(L - round(L)) < 1e-6}
    last = -1
    while last + 1 in picked:
        last += 1
    if last < min_hours:
        raise RuntimeError(f"run reaches only +{last} h (need +{min_hours} h)")
    return [(picked[h], h) for h in range(last + 1)]


def process_region(rid, r, run, urls, hdr, cwl, slots, out_dir, cache_dir, waterlevel=True):
    out = os.path.join(out_dir, f"{rid}_currents.grb2")
    mesh = load_mesh(urls["vel"], hdr, rid, r["bounds"], cache_dir)
    nodes = mesh["nodes"]
    lats, lons = target_axes(r["bounds"], r["target_res_deg"], r["target_res_deg"])
    nj, ni = len(lats), len(lons)
    mat, valid, st = build_interpolator(mesh, lats, lons)
    pattern = mat.copy()
    pattern.data[:] = 1.0
    ranges = node_ranges(nodes)
    print(f"  {rid}: {nodes.size} nodes, {mesh['tris'].shape[0]} triangles, {len(ranges)} ranges; "
          f"target {ni}x{nj}, {st['valid']} valid ({100 * st['valid'] / st['total']:.0f}%: "
          f"{st['interp']} interpolated, {st['nearest']} nearest)", file=sys.stderr)

    v = hdr["vars"]
    au, av, al, avl = [], [], [], []
    for ti, lead in slots:
        jobs = []
        for name in ("u-vel", "v-vel"):
            rec = v[name]["begin"] + ti * hdr["recsize"]
            jobs += [(urls["vel"], rec + f * 8, n * 8) for f, n in ranges]
        z_pieces = zeta_jobs(urls["cwl"], cwl, ti, ranges)
        for pieces in z_pieces:
            jobs += pieces
        data = fetch_all(jobs)
        k = len(ranges)
        u = gather([np.frombuffer(b, ">f8") for b in data[:k]], ranges, nodes)
        vv = gather([np.frombuffer(b, ">f8") for b in data[k:2 * k]], ranges, nodes)
        z_ranges, pos = [], 2 * k
        for pieces in z_pieces:
            z_ranges.append(b"".join(data[pos:pos + len(pieces)]))
            pos += len(pieces)
        z = gather([np.frombuffer(b, "<f4") for b in z_ranges], ranges, nodes).astype(np.float64)
        dry = z <= DRY + 1
        for comp in (u, vv):
            bad = (comp <= DRY + 1) | ~np.isfinite(comp)
            if (bad & ~dry).any():
                raise RuntimeError(f"{rid}: missing velocity at a wet node at +{lead} h")
            comp[bad | dry] = 0.0
        z[dry] = 0.0
        touches_dry = (pattern @ dry.astype(np.float64)).reshape(nj, ni) > 0
        au.append((mat @ u).reshape(nj, ni))
        av.append((mat @ vv).reshape(nj, ni))
        al.append((mat @ z).reshape(nj, ni))
        avl.append(valid & ~touches_dry)

    hours = [h for _, h in slots]
    lat0, lon0, res = float(lats[0]), float(lons[0]), float(r["target_res_deg"])
    bd, bt = int(f"{run:%Y%m%d}"), run.hour * 100
    encode_grib2(
        lat0, lon0, res, res, ni, nj, au, av, [valid] * len(au), [valid] * len(av), hours,
        bd, bt, out, bits_per_value=r.get("bits_per_value"),
    )
    if not waterlevel:
        return out, True
    arr = {"lat0": lat0, "lon0": lon0, "inc_lat": res, "inc_lon": res, "ni": ni, "nj": nj,
           "bd": bd, "bt": bt, "hours": hours, "valid": [valid] * len(au),
           "wl": al, "wl_valid": avl}
    return out, try_write_waterlevel(rid, r, arr, out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/stofs_gribs")
    parser.add_argument("--regions", default=None, help="Comma-separated region ids (default: all)")
    parser.add_argument("--run", default=None,
                        help="Use this run (YYYYMMDDHH) instead of the newest complete one")
    parser.add_argument("--mesh-cache", default=None,
                        help="Directory keeping each region's mesh between runs")
    parser.add_argument("--forecast-hours", type=int, default=None,
                        help="Require and write exactly this horizon (testing only)")
    parser.add_argument("--no-waterlevel", action="store_true",
                        help="Write the currents only")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    selected = args.regions.split(",") if args.regions else list(REGIONS)
    unknown = [rid for rid in selected if rid not in REGIONS]
    if unknown:
        sys.exit(f"Unknown region id(s): {', '.join(unknown)}")
    wanted = None
    if args.run:
        try:
            wanted = datetime.strptime(args.run, "%Y%m%d%H").replace(tzinfo=timezone.utc)
        except ValueError:
            sys.exit(f"--run must be YYYYMMDDHH, got {args.run!r}")

    try:
        run = pick_run(wanted)
        urls = run_urls(run)
        hdr = parse_cdf_header(retry(_get_range, label="vel header", url=urls["vel"], start=0,
                                     length=HEADER_BYTES))
        cwl = retry(open_cwl, label="cwl metadata", url=urls["cwl"], run=run)
        if hdr["numrecs"] != len(cwl["leads"]):
            raise RuntimeError(f"vel file has {hdr['numrecs']} hours, cwl file {len(cwl['leads'])}")
    except Exception as e:
        print(f"Run selection failed: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Run: {run:%Y-%m-%d %HZ}", file=sys.stderr)

    fh = args.forecast_hours
    generated, failed, wl_failed = 0, [], []
    for rid in selected:
        r = REGIONS[rid]
        print(f"\n=== {rid} ({r['name']}) ===", file=sys.stderr)
        min_h = fh if fh is not None else r["forecast_hours"]
        max_h = fh if fh is not None else r.get("max_forecast_hours", r["forecast_hours"])
        try:
            t0 = time.monotonic()
            slots = select_hours(cwl["leads"], min_h, max_h)
            path, wl_ok = process_region(rid, r, run, urls, hdr, cwl, slots, args.output_dir, args.mesh_cache,
                                  waterlevel=not args.no_waterlevel)
        except Exception as e:
            print(f"  {rid}: ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
            traceback.print_exc()
            failed.append(rid)
            continue
        print(f"  {os.path.basename(path)}: {os.path.getsize(path)} bytes, "
              f"{time.monotonic() - t0:.0f} s", file=sys.stderr)
        generated += 1
        if not wl_ok:
            wl_failed.append(rid)

    # Same exit-code contract as the other generators: 1 = nothing produced,
    # 2 = some regions failed, or lost their water-level file (the workflow
    # still uploads the others).
    if generated == 0:
        print("\nNo GRIB2 files generated — failing.", file=sys.stderr)
        sys.exit(1)
    if failed:
        print(f"\n{len(failed)} region(s) failed: {', '.join(failed)} — failing.", file=sys.stderr)
    if wl_failed:
        print(f"\nWater level failed for {len(wl_failed)} region(s): "
              f"{', '.join(wl_failed)} — failing.", file=sys.stderr)
    if failed or wl_failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
