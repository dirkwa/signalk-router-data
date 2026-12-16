#!/usr/bin/env python3
# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""
Emit the markdown body for the rolling `<source>-currents-latest` GitHub
releases of the CMEMS (BAL, IBI, MED, NWS) and ECCC CIOPS surface-current
pipelines, and of the Rijkswaterstaat DCSM-FM, MET Norway NorKyst and NOAA
STOFS-2D-Global ones,
generated from each source module's REGIONS so the region table never
drifts from what the pipeline actually produces. Stdlib-only.
(The NOAA OFS release has its own generator: ofs_release_notes.py.)

Usage:
    python3 currents_release_notes.py {bal|ibi|med|nws|ciops|dcsm|norkyst|stofs} > notes.md
"""

import importlib
import os
import sys

from catalog_waterlevel import release_notes_cell

_SOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources")
if _SOURCES_DIR not in sys.path:
    sys.path.insert(0, _SOURCES_DIR)

_COMMON_FOOTER = [
    "- Assets are **overwritten in place** on every run — the download URLs above are stable.",
    "- Consumed automatically by the "
    "[signalk-tidal-currents](https://github.com/marcelrv/signalk-tidal-currents) plugin "
    "via `tide-current-index.json`.",
]


def _cmems_attribution(doi: str, endorsers: str, issue: int) -> list:
    return [
        f"- Generated using E.U. Copernicus Marine Service Information "
        f"(<https://doi.org/{doi}>). These repackaged files are **not an official "
        f"Copernicus product** and are not endorsed by {endorsers} — "
        f"do not use for primary navigation.",
        f"- Background: [#{issue}](https://github.com/marcelrv/signalk-router-data/issues/{issue}).",
    ]


# Per-release text. `module` is the sources/ module whose REGIONS drive the table.
SOURCES = {
    "bal": {
        "module": "cmems_bal",
        "intro": (
            "Rolling data release: gridded **surface current forecasts for the Baltic Sea outside "
            "German/Danish waters** — Kattegat, Sweden, Finland, the Baltic states and Poland "
            "(tide + weather forcing), regenerated twice daily from the "
            "[Copernicus Marine Service BAL analysis-and-forecast model]"
            "(https://data.marine.copernicus.eu/product/BALTICSEA_ANALYSISFORECAST_PHY_003_006/description) "
            "(dataset `cmems_mod_bal_phy_anfc_PT1H-i`, top model level at 0.5 m) — surface u/v "
            "only, subset at native resolution (~1 nm) and re-encoded as compact GRIB2. "
            "German and Danish waters are left to BSH's finer grids."
        ),
        "updated": "twice daily ~09:30 and ~21:30 UTC",
        "footer": _cmems_attribution("10.48670/moi-00010", "SMHI or Mercator Ocean International", 6),
    },
    "ibi": {
        "module": "cmems_ibi",
        "intro": (
            "Rolling data release: gridded **surface current forecasts for the Bay of Biscay, "
            "Iberian Peninsula and Gibraltar Strait** (tide + weather + river forcing), "
            "regenerated daily from the "
            "[Copernicus Marine Service IBI analysis-and-forecast model]"
            "(https://data.marine.copernicus.eu/product/IBI_ANALYSISFORECAST_PHY_005_001/description) "
            "(dataset `cmems_mod_ibi_phy_anfc_0.027deg-2D_PT1H-m`) — surface u/v only, "
            "subset at native resolution and re-encoded as compact GRIB2."
        ),
        "updated": "daily ~15:30 UTC",
        "footer": _cmems_attribution("10.48670/moi-00027", "Mercator Ocean International", 3),
    },
    "med": {
        "module": "cmems_med",
        "intro": (
            "Rolling data release: gridded **surface current forecasts for the Mediterranean "
            "Sea** (tide + weather forcing), regenerated daily from the "
            "[Copernicus Marine Service MED analysis-and-forecast model]"
            "(https://data.marine.copernicus.eu/product/MEDSEA_ANALYSISFORECAST_PHY_006_013/description) "
            "(dataset `cmems_mod_med_phy-cur_anfc_4.2km-2D_PT1H-m`) — surface u/v only, "
            "subset at native resolution and re-encoded as compact GRIB2."
        ),
        "updated": "daily ~17:30 UTC",
        "footer": _cmems_attribution("10.48670/mds-00359", "CMCC or Mercator Ocean International", 7),
    },
    "nws": {
        "module": "cmems_nws",
        "intro": (
            "Rolling data release: gridded **surface current forecasts for the UK, Ireland and "
            "English Channel** (tide + weather + river forcing), regenerated daily from the "
            "[Copernicus Marine Service NWS analysis-and-forecast model]"
            "(https://data.marine.copernicus.eu/product/NWSHELF_ANALYSISFORECAST_PHY_004_013/description) "
            "(dataset `cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT1H-i`) — surface u/v only, "
            "subset at native resolution and re-encoded as compact GRIB2."
        ),
        "updated": "daily ~13:30 UTC",
        "footer": _cmems_attribution("10.48670/moi-00054", "the Met Office or Mercator Ocean International", 3),
    },
    "ciops": {
        "module": "eccc_ciops",
        "intro": (
            "Rolling data release: gridded **surface current forecasts for British Columbia and "
            "Atlantic Canada** (tide + weather + river forcing), regenerated four times daily from "
            "Environment and Climate Change Canada's "
            "[Coastal Ice Ocean Prediction System (CIOPS)]"
            "(https://eccc-msc.github.io/open-data/msc-data/nwp_ciops/readme_ciops_en/) "
            "(CIOPS-East, CIOPS-West and CIOPS-Salish Sea, MSC Datamart) — surface u/v only, "
            "geographically subset (optionally block-pooled) and re-encoded from NetCDF as "
            "compact GRIB2."
        ),
        "updated": "4× daily (01/07/13/19 UTC, ~7.5 h after each 00/06/12/18Z run)",
        "footer": [
            "- **Model currents in narrow passes and rapids are much weaker than reality** — "
            "use the CHS station predictions there.",
            "- Data Source: Environment and Climate Change Canada. Contains information licenced "
            "under the [Data Server End-use Licence of Environment and Climate Change Canada]"
            "(https://eccc-msc.github.io/open-data/licence/readme_en/). These repackaged files are "
            "**not an official ECCC product** and are not endorsed by ECCC — not for navigation.",
        ],
    },
    "dcsm": {
        "module": "rws_dcsm",
        "intro": (
            "Rolling data release: high-resolution **forecast currents for the Dutch "
            "Wadden Sea and the Delta** (tide + wind + surge, depth-averaged), regenerated from "
            "the latest run of Rijkswaterstaat's operational DCSM-FM 100 m model as "
            "published on the open [NOOS Matroos](https://noos.matroos.rws.nl/) server "
            "(source `dcsm7_harmonie_bf_f2w_zuno`) — u/v regridded from the curvilinear model "
            "grid to a regular lat/lon grid and re-encoded as compact GRIB2."
        ),
        "updated": "four times a day (~05:00, 11:00, 17:00 and 23:00 UTC, from the newest model run)",
        "footer": [
            "- Depth-averaged currents: expect speeds ~20% below surface-current models "
            "such as BSH. Dry tidal flats read 0.",
            "- Source: Rijkswaterstaat / Deltares DCSM-FM (NOOS Matroos), "
            "[open data](https://www.rijkswaterstaat.nl/zakelijk/open-data) (CC0 1.0). These "
            "files are [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/): **\"Source: "
            "Rijkswaterstaat / Deltares DCSM-FM (NOOS Matroos); processed by signalk-router-data\"**. "
            "**Not an official Rijkswaterstaat product** and not endorsed by Rijkswaterstaat or "
            "Deltares — not for official navigation.",
        ],
    },
    "norkyst": {
        "module": "norkyst",
        "intro": (
            "Rolling data release: gridded **surface current forecasts for the Norwegian coast "
            "and fjords** (tide + weather + river forcing), regenerated daily from the 00 UTC run "
            "of MET Norway's [NorKyst v3 ocean model]"
            "(https://thredds.met.no/thredds/catalog/fou-hi/norkystv3.html?dataset=norkystv3_800m_m00_be) "
            "(ROMS, 800 m, dataset `norkystv3_800m_m00_be`) — surface u/v regridded to a regular "
            "lat/lon grid and re-encoded as compact GRIB2. Open sea far from land is left out "
            "to keep the files small."
        ),
        "updated": "daily ~07:00 UTC",
        "footer": [
            "- Based on data from the Norwegian Meteorological Institute (MET Norway), licensed "
            "[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) "
            "([crediting](https://www.met.no/en/free-meteorological-data/Licensing-and-crediting)). "
            "These repackaged files are **not an official MET Norway product** and are not "
            "endorsed by MET Norway — do not use for primary navigation.",
            "- Background: [#5](https://github.com/marcelrv/signalk-router-data/issues/5).",
        ],
    },
    "stofs": {
        "module": "noaa_stofs",
        "intro": (
            "Rolling data release: gridded **forecast currents and water levels for Pacific "
            "islands without a regional model** (tide + surge, depth-averaged), regenerated from "
            "the newest run of NOAA's [Surge and Tide Operational Forecast System 2D Global]"
            "(https://registry.opendata.aws/noaa-gestofs/) (STOFS-2D-Global, ADCIRC) — u/v and "
            "the water level interpolated from the model's unstructured mesh to a regular "
            "lat/lon grid and re-encoded as compact GRIB2."
        ),
        "updated": "four times a day (~04:30, 10:30, 16:30 and 22:30 UTC, from the newest model run)",
        "footer": [
            "- Depth-averaged currents. The mesh is ~2-2.5 km in the New Caledonian lagoon: "
            "the large passes and channels are resolved, narrow reef passes are not.",
            "- Water level in its own file per region, `<region>_wl_msl.grb2`: metres above "
            "local mean sea level (GRIB2 discipline 10, category 3, parameter 1); dry reef "
            "flats have none.",
            "- Source: NOAA/NOS Office of Coast Survey, STOFS-2D-Global, public domain "
            "(U.S. Government work), via the NOAA Open Data Dissemination program. These files "
            "are **not an official NOAA product** and not endorsed by NOAA — not for navigation.",
        ],
    },
}


def _deg(v: float) -> str:
    # One decimal, or two when one would round the bound (e.g. 4.55, 52.05).
    a = abs(v)
    return f"{a:.1f}" if abs(round(a, 1) - a) < 1e-9 else f"{a:.2f}"


def _lat(v: float) -> str:
    return f"{_deg(v)}°{'N' if v >= 0 else 'S'}"


def _lon(v: float) -> str:
    return f"{_deg(v)}°{'E' if v >= 0 else 'W'}"


def _span(lo: float, hi: float, fmt) -> str:
    a, b = fmt(lo), fmt(hi)
    # Same hemisphere → "41.5–43.7°N"; straddling → "1.3°W–4.5°E".
    return f"{a[:-2]}–{b}" if a[-1] == b[-1] else f"{a}–{b}"


def _coverage(b: dict) -> str:
    return f"{_span(b['min_lat'], b['max_lat'], _lat)}, {_span(b['min_lon'], b['max_lon'], _lon)}"


def _km(deg: float) -> str:
    km = deg * 111
    return f"≈{km:.0f} km" if km >= 10 else f"≈{km:.1f} km"


def _resolution(mod, r: dict) -> str:
    if "target_res_deg" in r:
        d = r["target_res_deg"]
        return f"{d:.3g}° ({_km(d)})"
    if "target_res_lat_deg" in r:
        # Non-square grid (NWS, DCSM): quote both steps, distance for the N-S one.
        km = r["target_res_lat_deg"] * 111
        dist = f"≈{km:.1f} km" if km >= 1 else f"≈{km * 1000:.0f} m"
        return (f"{r['target_res_lat_deg']:.3g}° lat × {r['target_res_lon_deg']:.3g}° lon "
                f"({dist})")
    # CIOPS: native resolution from the Datamart domain path, times pooling.
    native = mod.DOMAINS[r["domain"]]["path"].split("/")[-1]  # "2km" / "500m"
    meters = float(native[:-2]) * 1000 if native.endswith("km") else float(native[:-1])
    eff = meters * r.get("pool_step", 1)
    txt = f"{eff / 1000:g} km" if eff >= 1000 else f"{eff:g} m"
    return f"{txt} ({r['pool_step']}×{r['pool_step']} pooled)" if r.get("pool_step", 1) > 1 else txt


def _forecast(r: dict) -> str:
    # max_forecast_hours (DCSM): the run length varies, forecast_hours is the
    # guaranteed minimum.
    hi = r.get("max_forecast_hours")
    if hi and hi > r["forecast_hours"]:
        return f"+{r['forecast_hours']} h (up to +{hi} h), hourly"
    return f"+{r['forecast_hours']} h, hourly"


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in SOURCES:
        sys.exit(f"usage: {sys.argv[0]} {{{'|'.join(SOURCES)}}}")
    cfg = SOURCES[sys.argv[1]]
    mod = importlib.import_module(cfg["module"])
    has_domain = any("domain" in r for r in mod.REGIONS.values())

    # Water-level column only while the collector advertises water level.
    with_wl = getattr(mod, "PUBLISH_WATERLEVEL_TO_CATALOG", False)
    head = ["Region", "Download", "Coverage", "Resolution", "Forecast"]
    if with_wl:
        head.insert(2, "Water level")
    if has_domain:
        head.insert(1, "Model")
    lines = [
        cfg["intro"],
        "",
        f"Updated {cfg['updated']}.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join("-" * (len(h) + 2) for h in head) + "|",
    ]
    for rid, r in mod.REGIONS.items():
        fname = f"{rid}_currents.grb2"
        row = [
            r["name"],
            f"[{fname}]({mod.GITHUB_RELEASE_BASE}/{fname})",
            _coverage(r["bounds"]),
            _resolution(mod, r),
            _forecast(r),
        ]
        if with_wl:
            row.insert(2, release_notes_cell(rid, r, mod.GITHUB_RELEASE_BASE))
        if has_domain:
            row.insert(1, mod.DOMAINS[r["domain"]]["token"])
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", *_COMMON_FOOTER, *cfg["footer"]]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
