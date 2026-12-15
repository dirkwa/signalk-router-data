# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Offline tests for the NOAA STOFS-2D-Global generator: the netCDF classic
header reader, node ranges, hour selection, the mesh interpolation and one
region end to end, with the range requests served from synthetic files laid
out like the live ones."""

import os
from datetime import datetime, timezone

import eccodes as ec
import netCDF4
import numpy as np
import pytest

import generate_stofs_gribs as stofs
import grib2_writer as gw


def _decode(path):
    out = []
    with open(path, "rb") as f:
        while (gid := ec.codes_grib_new_from_file(f)) is not None:
            try:
                ec.codes_set(gid, "missingValue", gw.MISSING_VALUE)
                ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
                out.append({
                    "step": int(ec.codes_get(gid, "stepRange")),
                    "key": tuple(ec.codes_get(gid, k) for k in
                                 ("discipline", "parameterCategory", "parameterNumber")),
                    "vals": ec.codes_get_values(gid).reshape(nj, ni),
                    "ok": ec.codes_get_array(gid, "bitmap").reshape(nj, ni).astype(bool),
                })
            finally:
                ec.codes_release(gid)
    return out


def test_parse_cdf_header_finds_fixed_and_record_variables(tmp_path):
    path = tmp_path / "vel.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.title = "made up"
        ds.createDimension("time", None)
        ds.createDimension("node", 5)
        ds.createDimension("nele", 2)
        ds.createDimension("nvertex", 3)
        ds.createVariable("x", "f8", ("node",))[:] = np.arange(5) + 0.5
        ds.createVariable("element", "i4", ("nele", "nvertex"))[:] = [[1, 2, 3], [2, 4, 3]]
        ds.createVariable("time", "f8", ("time",))[:] = [0.0, 3600.0]
        u = ds.createVariable("u-vel", "f8", ("time", "node"))
        u[:] = np.arange(10, dtype=float).reshape(2, 5) / 10
    raw = path.read_bytes()
    hdr = stofs.parse_cdf_header(raw[:stofs.HEADER_BYTES])
    v = hdr["vars"]
    assert hdr["numrecs"] == 2
    assert v["x"] == {"shape": (5,), "dtype": ">f8", "begin": v["x"]["begin"], "record": False}
    assert v["element"]["shape"] == (2, 3) and not v["element"]["record"]
    assert v["u-vel"]["record"] and v["u-vel"]["shape"] == (5,)
    x = np.frombuffer(raw, ">f8", 5, v["x"]["begin"])
    assert np.array_equal(x, np.arange(5) + 0.5)
    rec1 = np.frombuffer(raw, ">f8", 5, v["u-vel"]["begin"] + hdr["recsize"])
    assert np.allclose(rec1, np.arange(5, 10) / 10)


def test_parse_cdf_header_rejects_other_files():
    with pytest.raises(RuntimeError, match="not a netCDF classic"):
        stofs.parse_cdf_header(b"\x89HDF\r\n\x1a\n")


def test_node_ranges_merge_small_gaps_and_gather_picks_the_nodes():
    gap = stofs.MERGE_GAP_NODES
    nodes = np.array([10, 11, 15, 20 + gap, 21 + gap])
    ranges = stofs.node_ranges(nodes)
    assert ranges == [(10, 6), (20 + gap, 2)]
    chunks = [np.arange(f, f + n, dtype=float) for f, n in ranges]
    assert np.array_equal(stofs.gather(chunks, ranges, nodes), nodes.astype(float))


def test_select_hours_takes_whole_hours_from_the_run_on():
    leads = np.arange(-6, 10, dtype=float)
    assert stofs.select_hours(leads, 3, 5) == [(6 + h, h) for h in range(6)]
    with pytest.raises(RuntimeError, match=r"\+9 h"):
        stofs.select_hours(leads, 12, 20)
    # a gap ends the forecast
    gappy = np.array([0.0, 1.0, 2.0, 4.0])
    assert stofs.select_hours(gappy, 2, 4) == [(0, 0), (1, 1), (2, 2)]


def _square_mesh(n=12, lon0=165.0, lat0=-22.0, step=0.1, gap_every=None):
    """n x n nodes, two triangles per square; node k sits at global index
    1000 + k so the ranges do not start at 0, and with gap_every the
    numbering jumps by 100 after every that many nodes."""
    lon, lat = np.meshgrid(lon0 + step * np.arange(n), lat0 + step * np.arange(n))
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([b, d, c])])
    nodes = 1000 + k.ravel()
    if gap_every:
        nodes = nodes + 100 * (k.ravel() // gap_every)
    return {"node_count": 5000, "nodes": nodes, "lon": lon.ravel(), "lat": lat.ravel(),
            "tris": tris}


def test_interpolator_is_exact_for_a_linear_field_and_stops_off_the_mesh():
    mesh = _square_mesh()
    lats = np.array([-21.95, -21.75, -21.55, -20.0])
    lons = np.array([165.05, 165.25, 165.45, 167.0])
    mat, valid, st = stofs.build_interpolator(mesh, lats, lons)
    f = 2.0 * mesh["lon"] - 3.0 * mesh["lat"]
    got = (mat @ f).reshape(4, 4)
    lon_g, lat_g = np.meshgrid(lons, lats)
    assert valid[:3, :3].all() and not valid[3].any() and not valid[:, 3].any()
    assert np.allclose(got[valid], (2.0 * lon_g - 3.0 * lat_g)[valid])
    assert st["interp"] == 9


ZETA_CHUNK = 4


def _zeta_pieces(total):
    """Stand-in for zeta_jobs: zeta stored one hour after another, each hour
    split into chunks of ZETA_CHUNK nodes."""
    def jobs(url, cwl_, t, ranges):
        per_range = []
        for f, n in ranges:
            pieces, i = [], f
            while i < f + n:
                m = min(f + n, (i // ZETA_CHUNK + 1) * ZETA_CHUNK) - i
                pieces.append((url, (t * total + i) * 4, m * 4))
                i += m
            per_range.append(pieces)
        return per_range
    return jobs


@pytest.mark.parametrize("gap_every", [None, 7])
def test_process_region_writes_currents_and_msl_water_level(tmp_path, monkeypatch, gap_every):
    # gap_every=7: many node ranges, each crossing zeta chunk borders
    monkeypatch.setattr(stofs, "MERGE_GAP_NODES", 50)
    mesh = _square_mesh(gap_every=gap_every)
    total = mesh["node_count"]
    hours = list(range(8))
    rng = np.arange(mesh["nodes"].size)
    u = {h: np.full(total, stofs.DRY) for h in hours}
    v = {h: np.full(total, stofs.DRY) for h in hours}
    z = {h: np.full(total, stofs.DRY, dtype="<f4") for h in hours}
    for h in hours:
        tide = 0.8 * np.sin(2 * np.pi * h / 12.42)
        u[h][mesh["nodes"]] = 0.5 + 0.01 * rng
        v[h][mesh["nodes"]] = -0.2
        z[h][mesh["nodes"]] = tide + 0.0001 * rng
    # one dry node inside the mesh: the currents there read 0, the water level is missing
    for h in hours:
        dry = mesh["nodes"][8]
        u[h][dry] = v[h][dry] = z[h][dry] = stofs.DRY
    vel = b"".join(u[h].astype(">f8").tobytes() + v[h].astype(">f8").tobytes() for h in hours)
    cwl = b"".join(z[h].tobytes() for h in hours)
    files = {"vel": vel, "cwl": cwl}
    hdr = {"vars": {"u-vel": {"begin": 0}, "v-vel": {"begin": total * 8}}, "recsize": 2 * total * 8}

    monkeypatch.setattr(stofs, "load_mesh", lambda *a, **k: mesh)
    monkeypatch.setattr(stofs, "zeta_jobs", _zeta_pieces(total))
    gathered = []
    real_gather = stofs.gather
    monkeypatch.setattr(stofs, "gather", lambda *a: gathered.append(real_gather(*a).copy()) or real_gather(*a))
    monkeypatch.setattr(stofs, "fetch_all", lambda jobs: [
        files[url][s:s + n] for url, s, n in jobs])

    r = dict(stofs.REGIONS["stofs_new_caledonia"],
             bounds={"min_lat": -21.95, "max_lat": -20.95, "min_lon": 165.05, "max_lon": 166.05},
             target_res_deg=0.1)
    run = datetime(2026, 12, 15, 6, tzinfo=timezone.utc)
    out, wl_ok = stofs.process_region("stofs_test", r, run, {"vel": "vel", "cwl": "cwl"}, hdr, None,
                               [(h, h) for h in hours], str(tmp_path), None)

    assert wl_ok
    if gap_every:
        assert len(stofs.node_ranges(mesh["nodes"])) > 10
    assert os.path.basename(out) == "stofs_test_currents.grb2"
    cur = _decode(out)
    assert {m["key"] for m in cur} == {(10, 1, 2), (10, 1, 3)}
    assert sorted({m["step"] for m in cur}) == hours
    wl = _decode(tmp_path / "stofs_test_wl_msl.grb2")
    assert [m["step"] for m in wl] == hours
    assert {m["key"] for m in wl} == {(10, 3, 1)}
    # the cell next to the dry node has no water level but keeps its current
    assert cur[0]["ok"].all()
    assert 1 <= (~wl[0]["ok"]).sum() <= 4
    expect = 0.8 * np.sin(2 * np.pi * 3 / 12.42)
    assert abs(float(np.median(wl[3]["vals"][wl[3]["ok"]])) - expect) < 0.05
    # every node read its own value: u, v and zeta of each hour, in that order
    for h in hours:
        for got, want in zip(gathered[3 * h:3 * h + 3], (u, v, z)):
            assert np.array_equal(got, want[h][mesh["nodes"]])
    assert not any(p.name.endswith(".grb2") and "_wl_" in p.name and "msl" not in p.name
                   for p in tmp_path.iterdir())


def test_process_region_without_water_level(tmp_path, monkeypatch):
    mesh = _square_mesh()
    total = mesh["node_count"]
    buf = {"vel": np.zeros(2 * total).astype(">f8").tobytes(), "cwl": np.zeros(total, "<f4").tobytes()}
    hdr = {"vars": {"u-vel": {"begin": 0}, "v-vel": {"begin": total * 8}}, "recsize": 2 * total * 8}
    monkeypatch.setattr(stofs, "load_mesh", lambda *a, **k: mesh)
    monkeypatch.setattr(stofs, "zeta_jobs", lambda url, c, t, ranges: [
        [(url, f * 4, n * 4)] for f, n in ranges])
    monkeypatch.setattr(stofs, "fetch_all", lambda jobs: [buf[u][s:s + n] for u, s, n in jobs])
    r = dict(stofs.REGIONS["stofs_new_caledonia"],
             bounds={"min_lat": -21.95, "max_lat": -21.55, "min_lon": 165.05, "max_lon": 165.45},
             target_res_deg=0.1)
    run = datetime(2026, 12, 15, 0, tzinfo=timezone.utc)
    _, wl_ok = stofs.process_region("stofs_test", r, run, {"vel": "vel", "cwl": "cwl"}, hdr, None,
                                    [(0, 0)], str(tmp_path), None, waterlevel=False)
    assert wl_ok
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stofs_test_currents.grb2"]
