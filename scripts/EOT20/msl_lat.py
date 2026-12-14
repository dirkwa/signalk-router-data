"""How far chart datum (LAT) lies below mean sea level, worldwide, as the
MSLLAT2 file signalk-tidal-currents reads.

The file holds several grids; a reader takes the first one with a value:

1. National surfaces where they are open, which match the charts there:
   France (Shom BathyElli NM - ZH, Licence Ouverte Etalab 2.0), Denmark
   (SDFI DKMSL - DKLAT) and the Netherlands (NSGI NLGEO2018 - NLLAT2018;
   NAP stands in for mean sea level), both CC BY 4.0 from the PROJ CDN.
2. Around the overseas French ports of Shom's Références Altimétriques
   Maritimes (RAM, Licence Ouverte Etalab 2.0: New Caledonia, Polynesia,
   the Antilles, Guiana, Réunion, Mayotte, Saint-Pierre-et-Miquelon): EOT20 scaled to the ports' mean sea
   level above chart datum within RAM_RADIUS_KM, with no margin, since the
   ports give the chart datum itself.
3. Everywhere else the EOT20 tide model (DGFI-TUM, CC BY 4.0): LAT as the
   lowest tide predicted hourly over 19 years from its astronomical
   constituents, scaled to match the LAT of the TICON-3 tide gauges
   (GESLA-3 based, CC BY 4.0) within GAUGE_RADIUS_KM, then reduced by a
   margin from how far that still misses the gauges (leave-one-out).

    python3 msl_lat.py --eot20 DIR --ticon TICON_3.txt --bathyelli DIR --proj DIR \
        --ram RAM.csv OUT.gz
"""

import argparse
import collections
import glob
import gzip
import json
from pathlib import Path

import numpy as np
import pyTMD.constituents
import tifffile
import xarray as xr
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

# Mostly weather and season, not astronomical tide.
LEFT_OUT = {"s1", "sa", "ssa"}
START_MJD = 58849.0  # 2020-01-01
YEARS = 19
CHUNK = 2048
SCALE = 0.01
NODATA = 65535
EARTH_KM = 6371.0
# Above any chart datum on Earth (Bay of Fundy ~8 m); larger values come from
# EOT20 in estuaries it does not resolve (Amazon, upper St. Lawrence).
MAX_SEPARATION_M = 9.0

GAUGE_RADIUS_KM = 100.0
GAUGE_NEIGHBOURS = 16
MIN_DISTANCE_KM = 1.0
RATIO_CLIP = (0.05, 5.0)
MIN_GAUGE_LAT_M = 0.02
# Kept share minus a constant, for EOT20 cells with and without a gauge
# within GAUGE_RADIUS_KM. Chosen from the leave-one-out residuals printed
# below: a separation too large claims water that is not there.
MARGIN_CORRECTED = (0.9, 0.1)
MARGIN_UNCORRECTED = (0.75, 0.0)

NATIONAL_STEP = 0.01
# EPSG areas of use of DKLAT(2023) depth (EPSG:10550) and LAT NL depth (EPSG:9287).
DENMARK_AREA = (3.25, 54.36, 16.51, 58.27)
NETHERLANDS_AREA = (2.53, 51.32, 7.21, 55.77)
BATHYELLI_REACH_KM = 2.0
# The RAM ports are dense along the coasts they cover (New Caledonia: ~10-30 km
# apart); beyond this the gauge-corrected EOT20 grid takes over.
RAM_RADIUS_KM = 50.0
# Metropolitan France has BathyElli; there the RAM ports' ratios would only
# reach across the Channel into British waters charted on another datum.
METROPOLE = (-6.0, 41.0, 10.0, 52.0)

# TICON-3 names that pyTMD spells otherwise.
TICON_NAMES = {
    "mks": "mks2",
    "msq": "msqm",
    "ni2": "nu2",
    "mi2": "mu2",
    "lm2": "lambda2",
    "ep2": "eps2",
}

ATTRIBUTION = (
    "Chart datum below MSL: Shom BathyElli and Références Altimétriques Maritimes (Licence Ouverte Etalab 2.0); SDFI DKLAT, DKMSL "
    "and NSGI NLLAT2018, NLGEO2018 (CC BY 4.0); EOT20, Hart-Davis et al. 2021, DGFI-TUM, "
    "https://doi.org/10.17882/79489 (CC BY 4.0); TICON-3, Hart-Davis et al. 2022, "
    "https://doi.org/10.1594/PANGAEA.951610 (CC BY 4.0)"
)


def unit_vectors(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return (
        np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * EARTH_KM
    )


def tide_arguments(names, mjd):
    pu, pf, g = pyTMD.constituents.arguments(mjd, names, corrections="FES")
    theta = np.radians(g) + pu
    return np.vstack([(pf * np.cos(theta)).T, (-pf * np.sin(theta)).T]).astype(
        np.float32
    )


def lowest_tide(harmonics, names):
    """Lowest predicted tide per row of [real..., imag...] harmonics."""
    mjd = START_MJD + np.arange(0, YEARS * 365.25 * 24) / 24.0
    y = tide_arguments(names, mjd)
    lowest = np.empty(len(harmonics), np.float32)
    for k in range(0, len(harmonics), CHUNK):
        lowest[k : k + CHUNK] = (harmonics[k : k + CHUNK] @ y).min(axis=1)
        if k // CHUNK % 200 == 0:
            print(f"  {k}/{len(harmonics)}", flush=True)
    return lowest


def eot20(directory):
    names, re_parts, im_parts = [], [], []
    lon = lat = None
    for f in sorted(Path(directory).glob("*_ocean_eot20.nc")):
        c = f.name.split("_")[0].lower()
        if c in LEFT_OUT:
            continue
        with xr.open_dataset(f) as ds:
            amp = ds["amplitude"].values.astype(np.float64)  # cm
            pha = np.radians(ds["phase"].values.astype(np.float64))
            lon, lat = ds["lon"].values, ds["lat"].values
        names.append(c)
        re_parts.append(amp * np.cos(pha))
        im_parts.append(-amp * np.sin(pha))
    hre, him = np.stack(re_parts), np.stack(im_parts)
    if np.isclose(lon[-1] - lon[0], 360.0):
        lon, hre, him = lon[:-1], hre[..., :-1], him[..., :-1]
    flat_re = hre.reshape(len(names), -1).T
    flat_im = him.reshape(len(names), -1).T
    sea = np.all(np.isfinite(flat_re) & np.isfinite(flat_im), axis=1)
    sea &= np.any(flat_re != 0, axis=1) | np.any(flat_im != 0, axis=1)
    print(
        f"EOT20: {len(names)} constituents, {len(lon)}x{len(lat)}, {sea.sum()} sea cells",
        flush=True,
    )
    harmonics = np.hstack([flat_re[sea], flat_im[sea]]).astype(np.float32)
    separation = np.maximum(-lowest_tide(harmonics, names), 0) / 100.0
    grid = np.full(len(lat) * len(lon), np.nan)
    grid[sea] = separation
    grid = grid.reshape(len(lat), len(lon))
    grid[grid > MAX_SEPARATION_M] = np.nan
    return lon, lat, grid


def gauges(path):
    """TICON-3 coastal gauges: lat, lon and LAT below MSL in metres."""
    rows = collections.defaultdict(dict)
    kind = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 14 or not f[3] or not f[4]:
                continue
            key = (float(f[0]), float(f[1]))
            name = f[2].strip().lower()
            rows[key][TICON_NAMES.get(name, name)] = (float(f[3]), float(f[4]))
            kind[key] = f[13].strip()
    keys = [k for k in rows if kind[k] == "Coastal"]
    names = []
    for n in sorted({n for k in keys for n in rows[k]} - LEFT_OUT):
        try:
            pyTMD.constituents.arguments(np.array([START_MJD]), [n], corrections="FES")
            names.append(n)
        except ValueError:
            print(f"TICON-3: {n} left out (unknown to pyTMD)")
    x = np.zeros((len(keys), 2 * len(names)), np.float32)
    for r, key in enumerate(keys):
        for i, n in enumerate(names):
            a, p = rows[key].get(n, (0.0, 0.0))
            x[r, i] = a * np.cos(np.radians(p))
            x[r, len(names) + i] = -a * np.sin(np.radians(p))
    print(f"TICON-3: {len(keys)} coastal gauges, {len(names)} constituents", flush=True)
    lat_below = -lowest_tide(x, names) / 100.0
    pts = np.array(keys)
    return pts[:, 0], pts[:, 1], lat_below


def sample(lon, lat, grid, qlat, qlon):
    """Bilinear over sea corners, else the nearest sea cell within two."""
    ni, nj = len(lon), len(lat)
    di, dj = lon[1] - lon[0], lat[1] - lat[0]
    x = ((qlon - lon[0]) % 360) / di
    y = (qlat - lat[0]) / dj
    out = np.full(len(qlat), np.nan)
    for k in range(len(qlat)):
        i0, j0 = int(np.floor(x[k])), int(np.floor(y[k]))
        wx, wy = x[k] - i0, y[k] - j0
        s = w = 0.0
        for a, b, ww in (
            (0, 0, (1 - wx) * (1 - wy)),
            (1, 0, wx * (1 - wy)),
            (0, 1, (1 - wx) * wy),
            (1, 1, wx * wy),
        ):
            if 0 <= j0 + b < nj:
                v = grid[j0 + b, (i0 + a) % ni]
                if not np.isnan(v):
                    s += v * ww
                    w += ww
        if w > 0:
            out[k] = s / w
            continue
        for r in (1, 2):
            best, bd = np.nan, np.inf
            for b in range(-r, r + 2):
                for a in range(-r, r + 2):
                    if 0 <= j0 + b < nj:
                        v = grid[j0 + b, (i0 + a) % ni]
                        d = (i0 + a - x[k]) ** 2 + (j0 + b - y[k]) ** 2
                        if not np.isnan(v) and d < bd:
                            best, bd = v, d
            if not np.isnan(best):
                out[k] = best
                break
    return out


def idw_log_ratio(tree, ratios, points, radius_km=GAUGE_RADIUS_KM):
    """Inverse-distance mean of the gauges' log ratios within the radius; NaN beyond."""
    d, idx = tree.query(points, k=GAUGE_NEIGHBOURS, distance_upper_bound=radius_km)
    valid = np.isfinite(d)
    w = np.where(valid, 1.0 / np.maximum(d, MIN_DISTANCE_KM) ** 2, 0.0)
    lr = np.where(valid, np.log(ratios[np.minimum(idx, len(ratios) - 1)]), 0.0)
    wsum = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0, (w * lr).sum(axis=1) / wsum, np.nan)


def apply_margin(values, corrected):
    kept_c, minus_c = MARGIN_CORRECTED
    kept_u, minus_u = MARGIN_UNCORRECTED
    return np.where(
        corrected,
        np.maximum(values * kept_c - minus_c, 0),
        np.maximum(values * kept_u - minus_u, 0),
    )


def corrected_eot20(lon, lat, grid, ticon):
    glat, glon, glat_below = ticon
    at_gauge = sample(lon, lat, grid, glat, glon)
    ok = (
        np.isfinite(at_gauge)
        & (at_gauge > MIN_GAUGE_LAT_M)
        & (glat_below > MIN_GAUGE_LAT_M)
    )
    glat, glon, truth, model = glat[ok], glon[ok], glat_below[ok], at_gauge[ok]
    ratios = np.clip(truth / model, *RATIO_CLIP)
    pts = unit_vectors(glat, glon)
    tree = cKDTree(pts)

    # Leave-one-out: each gauge predicted from the others.
    d, idx = tree.query(
        pts, k=GAUGE_NEIGHBOURS + 1, distance_upper_bound=GAUGE_RADIUS_KM
    )
    d, idx = d[:, 1:], idx[:, 1:]
    valid = np.isfinite(d)
    w = np.where(valid, 1.0 / np.maximum(d, MIN_DISTANCE_KM) ** 2, 0.0)
    lr = np.where(valid, np.log(ratios[np.minimum(idx, len(ratios) - 1)]), 0.0)
    wsum = w.sum(axis=1)
    has = wsum > 0
    pred = model.copy()
    pred[has] = model[has] * np.exp((w[has] * lr[has]).sum(axis=1) / wsum[has])
    final = apply_margin(pred, has)
    for label, values in (
        ("EOT20 alone", model),
        ("corrected", pred),
        ("corrected, margin", final),
    ):
        over = values - truth
        print(
            f"{label:18s} over 0.1 m at {np.mean(over > 0.1) * 100:4.1f} %, over 0.3 m at {np.mean(over > 0.3) * 100:4.1f} % "
            f"of {len(truth)} gauges; water left out {np.mean(np.maximum(-over, 0)):.2f} m on average"
        )

    jj, ii = np.nonzero(np.isfinite(grid))
    cells = unit_vectors(lat[jj], lon[ii])
    log_ratio = idw_log_ratio(tree, ratios, cells)
    corrected = np.isfinite(log_ratio)
    values = grid[jj, ii] * np.exp(np.where(corrected, log_ratio, 0.0))
    out = np.full_like(grid, np.nan)
    out[jj, ii] = apply_margin(values, corrected)
    print(
        f"EOT20: {corrected.mean() * 100:.0f} % of sea cells within {GAUGE_RADIUS_KM:.0f} km of a gauge",
        flush=True,
    )
    return out


def ram_ports(path):
    """Shom RAM ports outside metropolitan France: lat, lon and mean sea
    level above chart datum (NM)."""
    lat, lon, nm = [], [], []
    with open(path, encoding="utf-8") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        col = {k: i for i, k in enumerate(head)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            try:
                v = float(f[col["NM"]])
                la, lo = float(f[col["LATITUDE"]]), float(f[col["LONGITUDE"]])
            except (ValueError, IndexError):
                continue
            w, so, e, n = METROPOLE
            if w <= lo <= e and so <= la <= n:
                continue
            lat.append(la)
            lon.append(lo)
            nm.append(v)
    print(f"RAM: {len(nm)} overseas ports with a mean sea level", flush=True)
    return np.array(lat), np.array(lon), np.array(nm)


def ram_eot20(lon, lat, grid, ports):
    """EOT20 scaled to the RAM ports within RAM_RADIUS_KM, no margin."""
    plat, plon, truth = ports
    model = sample(lon, lat, grid, plat, plon)
    ok = np.isfinite(model) & (model > MIN_GAUGE_LAT_M) & (truth > MIN_GAUGE_LAT_M)
    plat, plon, truth, model = plat[ok], plon[ok], truth[ok], model[ok]
    ratios = np.clip(truth / model, *RATIO_CLIP)
    pts = unit_vectors(plat, plon)
    tree = cKDTree(pts)
    loo = np.array(
        [
            np.exp(
                idw_log_ratio(
                    cKDTree(np.delete(pts, k, 0)),
                    np.delete(ratios, k),
                    pts[k : k + 1],
                    RAM_RADIUS_KM,
                )[0]
            )
            * model[k]
            for k in range(len(truth))
        ]
    )
    has = np.isfinite(loo)
    over = loo[has] - truth[has]
    print(
        f"RAM leave-one-out ({has.sum()} of {len(truth)} ports with a neighbour): "
        f"median {np.median(over):+.2f} m, over 0.1 m at {np.mean(over > 0.1) * 100:.1f} %, "
        f"over 0.3 m at {np.mean(over > 0.3) * 100:.1f} %"
    )
    jj, ii = np.nonzero(np.isfinite(grid))
    log_ratio = idw_log_ratio(
        tree, ratios, unit_vectors(lat[jj], lon[ii]), RAM_RADIUS_KM
    )
    near = np.isfinite(log_ratio)
    out = np.full_like(grid, np.nan)
    out[jj[near], ii[near]] = grid[jj[near], ii[near]] * np.exp(log_ratio[near])
    return out


def read_tif(path):
    page = tifffile.TiffFile(path).pages[0]
    a = page.asarray().astype(np.float64)
    a[a <= -32767] = np.nan
    sx, sy, _ = page.tags[33550].value
    tie = page.tags[33922].value
    lon = tie[3] + sx * np.arange(a.shape[1])
    lat = tie[4] - sy * np.arange(a.shape[0])
    return lon, lat[::-1], a[::-1]


def bilinear(lon, lat, grid, qlat, qlon):
    x = (qlon - lon[0]) / (lon[1] - lon[0])
    y = (qlat - lat[0]) / (lat[1] - lat[0])
    i0 = np.clip(np.floor(x).astype(int), 0, len(lon) - 2)
    j0 = np.clip(np.floor(y).astype(int), 0, len(lat) - 2)
    wx, wy = x - i0, y - j0
    v = (
        grid[j0, i0] * (1 - wx) * (1 - wy)
        + grid[j0, i0 + 1] * wx * (1 - wy)
        + grid[j0 + 1, i0] * (1 - wx) * wy
        + grid[j0 + 1, i0 + 1] * wx * wy
    )
    inside = (x >= 0) & (x <= len(lon) - 1) & (y >= 0) & (y <= len(lat) - 1)
    return np.where(inside, v, np.nan)


def difference_grid(proj, msl_name, lat_name, area):
    """MSL minus LAT, both heights above the ellipsoid, on the LAT grid, cut
    to the LAT surface's EPSG area of use (west, south, east, north): the
    grids are filled beyond it, up rivers they do not model."""
    lon, lat, lat_h = read_tif(Path(proj) / lat_name)
    w, s, e, n = area
    cols = (lon >= w) & (lon <= e)
    rows = (lat >= s) & (lat <= n)
    lon, lat, lat_h = lon[cols], lat[rows], lat_h[np.ix_(rows, cols)]
    mlon, mlat, msl_h = read_tif(Path(proj) / msl_name)
    qlon, qlat = np.meshgrid(lon, lat)
    msl_on = bilinear(mlon, mlat, msl_h, qlat.ravel(), qlon.ravel()).reshape(
        lat_h.shape
    )
    return lon, lat, np.maximum(msl_on - lat_h, 0)


def france(directory):
    def points(level):
        files = sorted(
            glob.glob(str(Path(directory) / f"**/*_{level}.glhi"), recursive=True)
        )
        return np.vstack([np.loadtxt(f, usecols=(0, 1, 2)) for f in files])

    zh, nm = points("ZH"), points("NM")
    if zh.shape != nm.shape or np.abs(zh[:, :2] - nm[:, :2]).max() > 1e-9:
        raise SystemExit("BathyElli ZH and NM points differ")
    sep = nm[:, 2] - zh[:, 2]
    w, s = np.floor(zh[:, :2].min(axis=0) / NATIONAL_STEP) * NATIONAL_STEP
    e, n = np.ceil(zh[:, :2].max(axis=0) / NATIONAL_STEP) * NATIONAL_STEP
    lon = np.arange(round((e - w) / NATIONAL_STEP) + 1) * NATIONAL_STEP + w
    lat = np.arange(round((n - s) / NATIONAL_STEP) + 1) * NATIONAL_STEP + s
    qlon, qlat = np.meshgrid(lon, lat)
    q = np.c_[qlon.ravel(), qlat.ravel()]
    near = cKDTree(unit_vectors(zh[:, 1], zh[:, 0])).query(
        unit_vectors(q[:, 1], q[:, 0]), distance_upper_bound=BATHYELLI_REACH_KM
    )[0]
    values = np.full(len(q), np.nan)
    reach = np.isfinite(near)
    values[reach] = LinearNDInterpolator(zh[:, :2], sep)(q[reach])
    print(f"BathyElli: {len(sep)} points, {reach.sum()} cells", flush=True)
    return lon, lat, values.reshape(qlat.shape)


def encode(name, lon, lat, grid):
    values = np.full(grid.shape, NODATA, np.uint16)
    ok = np.isfinite(grid)
    values[ok] = np.minimum(np.floor(grid[ok] / SCALE), NODATA - 1).astype(np.uint16)
    header = {
        "name": name,
        "lon0": round(float(lon[0]), 6),
        "lat0": round(float(lat[0]), 6),
        "di": round(float(lon[1] - lon[0]), 6),
        "dj": round(float(lat[1] - lat[0]), 6),
        "ni": len(lon),
        "nj": len(lat),
        "scale": SCALE,
        "nodata": NODATA,
    }
    kept = grid[ok]
    print(
        f"{name}: {ok.sum()} values, median {np.median(kept):.2f} m, max {kept.max():.2f} m"
    )
    return header, values.astype("<u2").tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eot20", required=True, help="EOT20 ocean_tides directory")
    ap.add_argument("--ticon", required=True, help="TICON_3.txt")
    ap.add_argument(
        "--bathyelli",
        required=True,
        help="directory holding the BathyElli v2.1 ZH and NM .glhi files",
    )
    ap.add_argument(
        "--proj", required=True, help="directory holding the PROJ CDN grids"
    )
    ap.add_argument("--ram", required=True, help="RAM.csv of Shom's RAM_PACK")
    ap.add_argument("out")
    args = ap.parse_args()

    grids = [
        encode("france", *france(args.bathyelli)),
        encode(
            "denmark",
            *difference_grid(
                args.proj,
                "dk_sdfi_dkmsl_2023.tif",
                "dk_sdfi_dklat_2023.tif",
                DENMARK_AREA,
            ),
        ),
        encode(
            "netherlands",
            *difference_grid(
                args.proj,
                "nl_nsgi_nlgeo2018.tif",
                "nl_nsgi_nllat2018.tif",
                NETHERLANDS_AREA,
            ),
        ),
    ]
    lon, lat, grid = eot20(args.eot20)
    grids.append(
        encode("ram", lon, lat, ram_eot20(lon, lat, grid, ram_ports(args.ram)))
    )
    grids.append(
        encode("eot20", lon, lat, corrected_eot20(lon, lat, grid, gauges(args.ticon)))
    )

    header = {"attribution": ATTRIBUTION, "grids": [h for h, _ in grids]}
    with gzip.open(args.out, "wb", compresslevel=9) as f:
        f.write(f"MSLLAT2\n{json.dumps(header)}\n".encode())
        for _, body in grids:
            f.write(body)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
