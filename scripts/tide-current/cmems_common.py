# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Shared pieces of the Copernicus Marine (CMEMS) forecast generators
(generate_ibi_gribs.py, generate_nws_gribs.py, generate_med_gribs.py,
generate_bal_gribs.py): the subset wrapper, the dataset -> arrays step, the
water-level attach/check/write steps and the per-region run loop with its
exit codes.

All four datasets are plain regular lat/lon grids with land as NaN, so the
pipeline is the same; only the dataset ids, the optional depth axis (BAL) and
where the water level comes from differ. IBI ships `zos` in the currents
dataset; NWS and MED have it in a separate `ssh` dataset and BAL has `sla` in
the currents dataset but needs its own request (no depth axis, so it cannot
share the depth-bounded uo/vo request). attach_waterlevel covers the
separate-request cases.

Water level is optional everywhere: whatever goes wrong with it (request,
variable, grid, steps, checks) only drops the `<rid>_wl_<datum>.grb2` file,
never the currents; the run then exits 2 after every region is processed.

Requires: numpy, xarray (copernicusmarine only when a subset is requested).
"""

import os
import sys
import traceback

import numpy as np
import xarray as xr

from grib2_writer import (
    CATEGORY_SURFACE_PROPERTIES, PARAM_SEA_LEVEL_DEVIATION,
    check_uniform, encode_scalar_grib2, retry,
)
from waterlevel import (
    MIN_STEPS_FOR_TIDAL_CHECK, WL_BITS_PER_VALUE, check_waterlevel, wl_filename,
)

# A water-level dataset may lag the currents at either end of the window. A
# few missing hours are tolerated, a short forecast is not shipped silently.
DEFAULT_MIN_WL_STEP_FRACTION = 0.9
# clip_wl_to_currents: the most water-level cells (share of the valid ones)
# that may lie outside the currents mask before the file is refused anyway.
DEFAULT_MAX_CLIPPED_FRACTION = 0.10


def subset(label, *, dataset_id, variables, bounds, start, end, nc_path, attempts=3, **extra):
    """copernicusmarine.subset (with retry) of a bounding box and time window
    into nc_path, tried `attempts` times. start/end are datetimes; extra keywords (e.g. the BAL depth
    bounds) go to the API unchanged."""
    # Imported here, not at module level, so the offline tests can import
    # the generators without the copernicusmarine package.
    import copernicusmarine

    retry(
        copernicusmarine.subset,
        label=label,
        attempts=attempts,
        dataset_id=dataset_id,
        variables=variables,
        minimum_longitude=bounds["min_lon"],
        maximum_longitude=bounds["max_lon"],
        minimum_latitude=bounds["min_lat"],
        maximum_latitude=bounds["max_lat"],
        start_datetime=start.strftime("%Y-%m-%dT%H:%M:%S"),
        end_datetime=end.strftime("%Y-%m-%dT%H:%M:%S"),
        output_filename=os.path.basename(nc_path),
        output_directory=os.path.dirname(nc_path),
        overwrite=True,
        disable_progress_bar=True,
        **extra,
    )
    return nc_path


def _ascending_axes(ds):
    """The dataset's latitude/longitude as float64, ascending, plus whether
    each had to be flipped. Defensive: confirmed ascending in practice for
    some datasets and descending for others, so never assume it."""
    lat = ds["latitude"].values.astype(np.float64)
    lon = ds["longitude"].values.astype(np.float64)
    flip_lat = lat.shape[0] > 1 and lat[-1] < lat[0]
    if flip_lat:
        lat = lat[::-1]
    flip_lon = lon.shape[0] > 1 and lon[-1] < lon[0]
    if flip_lon:
        lon = lon[::-1]
    return lat, lon, flip_lat, flip_lon


def _field(ds, name, i, flip_lat, flip_lon):
    # Explicit (latitude, longitude) order: on a square grid a transposed
    # variable would otherwise be written transposed without any error.
    a = ds[name].isel(time=i).transpose("latitude", "longitude").values.astype(np.float64)
    if flip_lat:
        a = a[::-1, :]
    if flip_lon:
        a = a[:, ::-1]
    return a


def arrays_from_dataset(ds, rid, wl_var=None):
    """Turn the downloaded dataset into ascending-order arrays ready for the
    GRIB2 writer: grid (lat0/lon0/increments/ni/nj), hours, base date/time
    and per-hour u, v, valid, plus the ascending `lat`/`lon` axes and the
    `times` (datetime64) for comparing a second dataset. `wl`/`wl_valid` are
    the `wl_var` fields and their masks, or None when wl_var is None or the
    dataset does not have it. Returns None for an empty time axis."""
    times = ds["time"].values
    if len(times) == 0:
        return None
    lat, lon, flip_lat, flip_lon = _ascending_axes(ds)

    ni, nj = len(lon), len(lat)
    inc_lat = (lat[-1] - lat[0]) / (nj - 1) if nj > 1 else 0.0
    inc_lon = (lon[-1] - lon[0]) / (ni - 1) if ni > 1 else 0.0
    check_uniform(lat, inc_lat, "latitude", rid)
    check_uniform(lon, inc_lon, "longitude", rid)

    ref_time = times[0]
    bd = int(np.datetime_as_string(ref_time, unit="D").replace("-", ""))
    bt = int(np.datetime_as_string(ref_time, unit="h")[-2:]) * 100

    has_wl = wl_var is not None and wl_var in ds
    out = {"lat0": float(lat[0]), "lon0": float(lon[0]), "inc_lat": inc_lat, "inc_lon": inc_lon,
           "ni": ni, "nj": nj, "bd": bd, "bt": bt, "lat": lat, "lon": lon, "times": times,
           "u": [], "v": [], "valid": [], "hours": [],
           "wl": [] if has_wl else None, "wl_valid": [] if has_wl else None}
    for i in range(len(times)):
        u = _field(ds, "uo", i, flip_lat, flip_lon)
        v = _field(ds, "vo", i, flip_lat, flip_lon)
        # Land is already NaN via the source's own CF _FillValue —
        # confirmed live, no separate mask variable to fetch.
        out["u"].append(u)
        out["v"].append(v)
        out["valid"].append(np.isfinite(u) & np.isfinite(v))
        out["hours"].append(round((times[i] - ref_time) / np.timedelta64(1, "h")))
        if has_wl:
            # The water level is optional: an unreadable field only drops
            # water level, never the currents (process_region writes those
            # first).
            try:
                z = _field(ds, wl_var, i, flip_lat, flip_lon)
            except Exception as e:
                print(f"  {rid}: {wl_var} unreadable at step {i} ({type(e).__name__}: {e}); "
                      f"no water level for this region", file=sys.stderr)
                has_wl = False
                out["wl"] = out["wl_valid"] = None
                continue
            out["wl"].append(z)
            out["wl_valid"].append(np.isfinite(z))
    return out


def attach_waterlevel(arr, wl_ds, rid, wl_var, cfg=None):
    """Fill arr["wl"], arr["wl_valid"] and arr["wl_hours"] from a second
    dataset (the water level of NWS, MED and BAL is its own request). On any
    problem they are all None and the reason is printed; the currents in arr
    are never touched.

    The grid is compared on coordinates (same lengths, same values within
    a thousandth of a cell, which also covers float32 rounding of the
    coordinates), not on wet masks: the water-level mask must be allowed to
    differ, and a failing mask check is reported by check_waterlevel instead.
    Only the steps present in both datasets are kept (the ends of the two
    time ranges can differ), with hours counted from the currents' reference
    time. If fewer than cfg["min_wl_step_fraction"] (default 0.9) of the
    currents steps have water level, it is dropped rather than shipping a
    short forecast."""
    min_fraction = (cfg or {}).get("min_wl_step_fraction", DEFAULT_MIN_WL_STEP_FRACTION)
    arr["wl"] = arr["wl_valid"] = arr["wl_hours"] = None

    def drop(reason):
        print(f"  {rid}: no water level: {reason}", file=sys.stderr)
        return arr

    if wl_var not in wl_ds:
        return drop(f"no {wl_var} variable in the water-level dataset")
    lat, lon, flip_lat, flip_lon = _ascending_axes(wl_ds)
    if lat.shape != arr["lat"].shape or lon.shape != arr["lon"].shape:
        return drop(f"{wl_var} grid ({len(lat)}x{len(lon)}) differs from the currents grid "
                    f"({len(arr['lat'])}x{len(arr['lon'])})")
    # float32 coordinates round by up to ~2e-6 deg at 55N, so the tolerance
    # follows the cell size (1-cell axes fall back to the other axis, or 1e-6).
    incs = [abs(x) for x in (arr["inc_lat"], arr["inc_lon"]) if x]
    atol = 1e-3 * min(incs) if incs else 1e-6
    dlat = float(np.max(np.abs(lat - arr["lat"])))
    dlon = float(np.max(np.abs(lon - arr["lon"])))
    # Written as "not <=" so a NaN coordinate (NaN difference) fails too.
    if not (dlat <= atol and dlon <= atol):
        return drop(f"{wl_var} grid differs from the currents grid "
                    f"(max |dlat| {dlat:.2e}, max |dlon| {dlon:.2e} deg, tolerance {atol:.1e})")

    wl_times = wl_ds["time"].values
    # np.unique: a duplicated time must not count twice towards the fraction.
    _, first = np.unique(wl_times, return_index=True)
    common = first[np.isin(wl_times[first], arr["times"])]
    n_cur = len(arr["times"])
    if len(common) == 0 or len(common) / n_cur < min_fraction:
        return drop(f"only {len(common)} of {n_cur} currents steps have {wl_var} "
                    f"(minimum {100 * min_fraction:.0f}%)")

    ref_time = arr["times"][0]
    wl, wl_valid, wl_hours = [], [], []
    for i in common:
        try:
            z = _field(wl_ds, wl_var, i, flip_lat, flip_lon)
        except Exception as e:
            arr["wl"] = arr["wl_valid"] = arr["wl_hours"] = None
            return drop(f"{wl_var} unreadable at step {i} ({type(e).__name__}: {e})")
        wl.append(z)
        wl_valid.append(np.isfinite(z))
        wl_hours.append(round((wl_times[i] - ref_time) / np.timedelta64(1, "h")))
    arr["wl"], arr["wl_valid"], arr["wl_hours"] = wl, wl_valid, wl_hours
    return arr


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


def waterlevel_from_request(rid, r, arr, out_dir, wl_var, request, prepare=None):
    """Water level from its own subset request (NWS, MED, BAL): fetch, attach,
    check, write. `request` is the keyword set for subset() minus label and
    nc_path; `prepare(ds)` may reshape the opened dataset (BAL drops a size-1
    depth axis). Returns True when the water-level file was written. Any
    failure, from the request to the write, only returns False."""
    nc_path = os.path.join(out_dir, f"_{rid}_wl_raw.nc")
    try:
        # Two attempts, not three: when the ssh dataset is down, that costs
        # every region a wait that the currents (already written) don't need.
        subset(rid, nc_path=nc_path, attempts=2, **request)
        ds = xr.open_dataset(nc_path)
        try:
            if prepare is not None:
                ds = prepare(ds)
            attach_waterlevel(arr, ds, rid, wl_var, cfg=r)
        finally:
            ds.close()
        return write_waterlevel(rid, r, arr, out_dir) is not None
    except Exception as e:
        print(f"  {rid}: water level ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
        traceback.print_exc()
        return False
    finally:
        # A failed cleanup must not turn a written currents file into a
        # failed region: log it and keep the water-level result.
        try:
            if os.path.exists(nc_path):
                os.remove(nc_path)
        except OSError as e:
            print(f"  {rid}: could not remove {nc_path}: {e}", file=sys.stderr)


def run_regions(regions, process_region, args, unknown_is_failure=False):
    """Process the selected regions and exit with the run's status. process_region
    is called as process_region(rid, r, args.output_dir, args.forecast_hours,
    waterlevel=not args.no_waterlevel) and returns (currents path or None,
    water-level ok). args.regions is a comma-separated id list or None for
    all; an unknown id is only reported unless unknown_is_failure.

    Every configured region is expected to produce a file each run, so a
    failed region means its release asset is going stale. Exit 2 for that —
    the workflow still uploads the regions that succeeded, then fails the
    job. Exit 1 means nothing at all was produced (auth failure, API outage,
    schema change). Exit 2 also when only water level failed for a region
    whose currents were written (a region whose currents failed skips water
    level, so that list never overlaps)."""
    os.makedirs(args.output_dir, exist_ok=True)
    selected = args.regions.split(",") if args.regions else list(regions.keys())

    generated = 0
    failed = []
    wl_failed = []
    for rid in selected:
        r = regions.get(rid)
        if r is None:
            print(f"Unknown region id: {rid}", file=sys.stderr)
            if unknown_is_failure:
                failed.append(rid)
            continue

        print(f"\n=== {rid} ({r['name']}) ===", file=sys.stderr)
        try:
            path, wl_ok = process_region(rid, r, args.output_dir, args.forecast_hours,
                                         waterlevel=not args.no_waterlevel)
        except Exception as e:
            print(f"  {rid}: ERROR — {type(e).__name__}: {e!r}", file=sys.stderr)
            traceback.print_exc()
            path, wl_ok = None, True

        if not path or not os.path.exists(path):
            print(f"  {rid}: Failed to generate GRIB2", file=sys.stderr)
            failed.append(rid)
            continue

        sz = os.path.getsize(path)
        print(f"  {os.path.basename(path)}: {sz} bytes", file=sys.stderr)
        generated += 1
        if not wl_ok:
            wl_failed.append(rid)

    if generated == 0:
        print("\nNo GRIB2 files generated for any region — failing.", file=sys.stderr)
        sys.exit(1)
    # Both summaries are printed before exiting, so the log shows both kinds
    # of failure in one run.
    if failed:
        print(f"\n{len(failed)} region(s) failed to generate: "
              f"{', '.join(failed)} — failing.", file=sys.stderr)
    if wl_failed:
        print(f"\nWater level failed for {len(wl_failed)} region(s): "
              f"{', '.join(wl_failed)} — failing.", file=sys.stderr)
    if failed or wl_failed:
        sys.exit(2)
