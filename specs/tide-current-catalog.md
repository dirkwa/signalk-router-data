# Tide/Current Data Source Catalog Specification

This document defines the schema of `tide-current-index.json` — the machine-readable catalog of tidal current data sources for the [SignalK Tidal Currents](https://github.com/marcelrv/signalk-tidal-currents) plugin.

## Changelog

- **1.1.0** (additive; a 1.0.0 consumer that ignores unknown types keeps working):
  - New source type `grib2-waterlevel`: forecast water level (sea surface height) on the grid of a
    `grib2` currents source (section 9).
  - New source type `grib2-datum-separation`: static GRIB2 grids that convert between vertical
    datums (section 10). None are published yet.
  - New fields on `grib2-waterlevel` sources: `quantity`, `units`, `currents_source_id`,
    `vertical_datum`, `datum_method`; on its files: `currents_region_id`, `vertical_datum`,
    `datum_method`, `datum_conversions`.
  - Vertical datum vocabulary and `datum_method` vocabulary (section 9.2).
  - Tags `water-level` and `model-datum`.
- **1.0.0**: first published version.

## 1. Format Overview

```json
{
  "catalog_schema_version": "1.1.0",
  "version": 1,
  "generated": "2026-07-03T10:30:00Z",
  "source_count": 2,
  "sources": [ ... ]
}
```

## 2. Top-Level Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `catalog_schema_version` | String | Yes | SemVer of this catalog specification (e.g. `"1.1.0"`) |
| `version` | Integer | Yes | Backward-compatible numeric version (same major as `catalog_schema_version`) |
| `generated` | String | Yes | ISO 8601 UTC timestamp when the catalog was generated |
| `source_count` | Integer | Yes | Number of entries in the `sources` array |
| `sources` | Array | Yes | List of tidal current data source entries |

## 3. Source Entry Schema

Each entry in the `sources` array describes one upstream data provider and its downloadable files.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | String | Yes | Unique stable identifier for this source |
| `source` | String | Yes | Machine-readable provider code for grouping/filtering (e.g. `"noaa"`, `"opencpn"`) |
| `type` | String | Yes | Data format: `"harmonic"` for XTide/OpenCPN harmonic files, `"grib2"` for GRIB2 gridded forecasts, `"grib2-waterlevel"` for GRIB2 water-level forecasts (section 9), `"grib2-datum-separation"` for datum separation grids (section 10), `"utcef"` for UTCEF datasets (see `specs/utcef-specification.md`). A consumer ignores a source whose `type` it does not know. |
| `name` | String | Yes | Human-readable source name |
| `description` | String | Yes | Longer description of the data and its coverage |
| `contributor` | String | Yes | Organization that provides the data |
| `url` | String | Yes | URL to the provider's homepage or data documentation |
| `tags` | Array | Yes | Array of tag strings for filtering and categorization |
| `region` | Object | Yes | Geographic scope of the source |
| `update_check` | Object | Yes | Mechanism for detecting new versions |
| `files` | Array | Yes | List of downloadable file entries |

### 3.1 `region` Object

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | String | Yes | Human-readable region name |
| `bounding_box` | Object | Yes | Geographic bounding box (`min_lat`, `min_lon`, `max_lat`, `max_lon`) |
| `boundary_geometry` | Object | Yes | GeoJSON Polygon or MultiPolygon for map rendering |

### 3.2 `update_check` Object

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `method` | String | Yes | Update detection method: `"sha256"` for static files, `"expiry"` for time-based |
| `last_checked` | String | Yes | ISO 8601 UTC timestamp of last verification |
| `max_age_hours` | Integer | No | Required for `"expiry"`: max age before re-download (e.g. `24`) |
| `latest_cycle` | String | No | For `"expiry"`: ISO 8601 UTC timestamp of the latest known forecast cycle |

### 3.3 File Entry Schema

Files can be either **static** (direct URL with integrity hash) or **template-based** (parameterized URL for time-series data).

#### Static File

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `filename` | String | Yes | Name of the file |
| `url` | String | Yes | Direct download URL |
| `sha256` | String | Yes | Hex SHA-256 hash for integrity |
| `size_bytes` | Integer | Yes | File size in bytes |

#### Template-Based File

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `region_id` | String | Yes | Identifier for the geographic sub-region |
| `name` | String | Yes | Human-readable region name |
| `description` | String | Yes | Description of the sub-region |
| `boundary_geometry` | Object | Yes | GeoJSON polygon of the sub-region for map rendering |
| `type` | String | Yes | `"forecast"` or `"nowcast"` |
| `variant` | String | No | Disambiguates multiple files that would otherwise share `region_id` + `type` (see below) |
| `url_template` | String | Yes | URL template with `{YYYYMMDD}`, `{HH}`, `{hour:03d}` variables |
| `forecast_hours` | Array | Yes | Array of forecast hour offsets (e.g. `[24, 48, 72]`) |
| `cycle_hours` | Array | Yes | Array of cycle hours (e.g. `["00"]`) |

**`region_id` + `type` + `variant` together must be unique within a source.** A source normally
bundles every forecast horizon it publishes into ONE template file (`forecast_hours: [24, 48,
72]` with one `url_template` parameterized by `{hour:03d}`) — that's the preferred shape, and
`variant` should be omitted (defaults to absent). Only use `variant` when a source genuinely
cannot bundle its horizons into one file/cycle — e.g. BSH publishes each forecast day as a
separate physical file with its own cycle-availability (day+1 at both the 00Z and 12Z cycles,
day+2/day+3 only at 12Z), which a single shared `cycle_hours` can't express. In that case, emit
one template file entry per horizon with the SAME `region_id`/`type` and a distinct `variant`
(e.g. `"+24h"`, `"+48h"`, `"+72h"`) so consumers can tell them apart and download/track each one
independently. A consumer that predates `variant` will still see these as ambiguous — this is an
additive, backward-compatible field, not a `catalog_schema_version` major bump, but producers
should prefer bundling over `variant` whenever the upstream data allows it.

## 4. URL Template Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `{YYYYMMDD}` | Forecast cycle date | `20260703` |
| `{HH}` | Cycle hour | `00` |
| `{hour:03d}` | Forecast hour offset | `024` |

## 5. Update Detection Flow

### SHA-256 Method (Static Sources)
1. Plugin reads `sha256` from the index
2. Computes SHA-256 of the local copy
3. If different → update available

### Expiry Method (Time-Series Sources)
1. Plugin reads `latest_cycle` and `max_age_hours`
2. Compares against last download timestamp
3. If `latest_cycle > last_download` or `now - last_download > max_age_hours` → newer data available

The plugin never needs to hit upstream URLs directly to check for updates — the catalog serves as the authoritative freshness indicator.

## 6. Tag Taxonomy

Standardized tags for the tide/current catalog:

| Tag | Description |
|-----|-------------|
| `harmonic` | XTide/OpenCPN ASCII harmonic constituents |
| `grib2` | GRIB2 gridded forecast fields |
| `utcef` | UTCEF datasets (ZIP container with harmonic current/height stations) |
| `global` | Global coverage |
| `regional` | Regional sub-region coverage |
| `gridded` | Gridded/interpolated data model |
| `station-based` | Discrete station locations |
| `forecast` | Forecast/prediction data |
| `static` | Rarely-changing reference data |
| `daily` | Updated daily |
| `community` | Community-contributed data |
| `noaa` | NOAA/NCEP source |
| `chs` | Canadian Hydrographic Service source |
| `non-commercial` | Upstream licence forbids commercial use; check the file's `license` metadata |
| `opencpn` | OpenCPN project source |
| `xtide` | XTide format |
| `ocean-currents` | Ocean current content |
| `water-level` | Water level (sea surface height) content, not currents |
| `model-datum` | Water level on the model's own reference, not a chart datum |

## 7. Producer

The catalog is generated by `scripts/tide-current/generate_index.py`, which:
1. Auto-discovers collector scripts in `scripts/tide-current/sources/*.py`
2. Runs each collector, captures JSON output
3. Validates schemas (per source type) and merges into the final index
4. Cross-checks water-level sources against the other sources (section 9.5)
5. Adds a new collector to add a new data source

## 8. Consumer

The [SignalK Tidal Currents](https://github.com/marcelrv/signalk-tidal-currents) plugin fetches this catalog to:
- Display available data sources in a download UI with coverage map
- Verify downloaded file integrity via SHA-256
- Detect new forecast cycles via expiry mechanism
- Filter/group sources by `source`, `type`, and `tags`

## 9. Water-level sources (`grib2-waterlevel`)

A water-level source is a separate source, never extra files inside the `grib2` currents source:
a consumer that predates this type must not download these files as currents. Its `id` is
`<currents source id>_waterlevel`.

### 9.1 Fields

On top of the usual source fields (section 3; `update_check` is the same as the currents
source's):

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `quantity` | String | Yes | `"water_level"` |
| `units` | String | Yes | `"m"` |
| `currents_source_id` | String | Yes | `id` of the `grib2` source whose regions these files share a grid with |
| `vertical_datum` | String | No | Default for files without their own value (section 9.2) |
| `datum_method` | String | No | Default for files without their own value |

File entries are template-based files (section 3.3) with one GRIB2 file per region (one message
per hour; discipline 10, category 3, parameter 1), plus:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `currents_region_id` | String | Yes | `region_id` of the file in `currents_source_id` on the same grid |
| `vertical_datum` | String | See below | Reference level of the values |
| `datum_method` | String | See below | How the values were put on that reference |
| `datum_conversions` | Array | No | Advertised conversions to other datums (section 10) |

**Resolution.** A file's datum is its own `vertical_datum`, else the source's. The same holds for
`datum_method`. If a value is missing in both places the file is invalid: there is no default.
A file's value always wins over the source default. A source dropped for any of the rules below
is dropped alone; no other source is affected.

**File name (R1).** The datum is part of the file name: the last path segment of the
`url_template` is exactly `<region_id>_wl_<tag>.grb2` where `<tag>` is the tag of the resolved
datum (table below), e.g. `ibi_galicia_wl_native.grb2`. `region_id` and `currents_region_id` are
each unique within a source, and `currents_region_id` equals `region_id` (the file is on the
currents grid of the same region). Every file carries a `boundary_geometry` (Polygon or
MultiPolygon). A producer that changes a region's datum publishes a new file name.
A consumer refuses a file whose name tag and datum disagree.

### 9.2 Vertical datums

| `vertical_datum` | File tag | S-100 vertical datum | Meaning |
|---|---|---|---|
| `model_native` | `native` | none (not a chart datum) | The model's own level as published (above the geoid, a model mean sea surface or a local model datum) |
| `msl` | `msl` | meanSeaLevel | Mean sea level |
| `lat` | `lat` | lowestAstronomicalTide | Lowest astronomical tide |
| `mllw` | `mllw` | meanLowerLowWater | US chart datum |
| `chs_cd` | `cd` | Canadian chart datum (local) | CHS chart datum |
| `igld85` | `igld85` | International Great Lakes Datum 1985 (local) | Height system of the Great Lakes gauges and charts |
| `lwd` | `lwd` | Great Lakes Low Water Datum (local) | Great Lakes chart datum: a fixed IGLD 1985 height per lake |

A consumer that meets a datum it does not know refuses the file.

| `datum_method` | Meaning | Allowed with |
|---|---|---|
| `raw` | As the model writes it, no change | `model_native` only |
| `model_mdt` | Model level minus the model's static mean dynamic topography | `msl` |
| `model_mean` | Model level minus a model mean of at least one year | `msl` |
| `provider_field` | The provider's own converted field | `msl`, `mllw` |
| `official_grid` | An official separation grid was applied | `msl`, `lat`, `mllw`, `chs_cd`, `igld85`, `lwd` |
| `tide_model_grid` | Gauge-scaled tide-model separation | `lat` |

`model_native` goes with `raw` and nothing else. Today every published file is
`model_native` / `raw`.

### 9.3 Consumer rules

- A `model_native` or `msl` level is for display and validation only. It is **not a chart datum**:
  never add it to charted depths. Only `lat`, `mllw`, `chs_cd` (and `lwd` for the Great Lakes) files
  may be used as a depth reference, and only by a consumer that has decided to.
- Never mix datums: do not combine, average or fall back between files of different datums or
  producers.
- Convert between datums only through an advertised separation (section 10), never by
  combining two files.
- Ignore a source or file of an unknown type or datum.

### 9.4 Example

```json
{
  "id": "cmems_ibi_waterlevel",
  "source": "copernicus",
  "type": "grib2-waterlevel",
  "quantity": "water_level",
  "units": "m",
  "currents_source_id": "cmems_ibi",
  "name": "Water Level Forecasts — Iberia/Biscay/Gibraltar (Copernicus Marine CMEMS IBI)",
  "description": "Gridded water level forecasts ... Model level, NOT chart datum: do not add it to charted depths ...",
  "contributor": "Copernicus Marine Service / Mercator Ocean International",
  "url": "https://data.marine.copernicus.eu/product/IBI_ANALYSISFORECAST_PHY_005_001/description",
  "tags": ["grib2", "regional", "gridded", "forecast", "copernicus", "water-level", "model-datum"],
  "vertical_datum": "model_native",
  "datum_method": "raw",
  "region": { "name": "...", "bounding_box": { "...": 0 }, "boundary_geometry": { "type": "MultiPolygon", "coordinates": [] } },
  "update_check": { "method": "expiry", "max_age_hours": 24, "last_checked": "2026-12-15T13:34:33Z" },
  "files": [
    {
      "region_id": "ibi_galicia",
      "currents_region_id": "ibi_galicia",
      "name": "NW Iberia / Galicia (Rias Baixas) (water level)",
      "description": "Water level forecast on the same grid as the surface currents of this region. ...",
      "boundary_geometry": { "type": "Polygon", "coordinates": [] },
      "type": "forecast",
      "url_template": "https://github.com/marcelrv/signalk-router-data/releases/download/ibi-currents-latest/ibi_galicia_wl_native.grb2",
      "forecast_hours": [0],
      "cycle_hours": ["15"],
      "vertical_datum": "model_native",
      "datum_method": "raw"
    }
  ]
}
```

### 9.5 Validation by the producer

`generate_index.py` drops a water-level source (and reports it) if any of these fail; currents
sources are never dropped or changed because of it:

- `quantity`, `units`, `currents_source_id` present and valid; every file has `region_id` (unique
  in the source), `currents_region_id`, `url_template`.
- The resolved datum and method exist, are in the vocabulary, and form an allowed pair; the file
  name tag matches the resolved datum.
- `currents_source_id` is a `grib2` source in the index and every `currents_region_id` is a region
  of it.
- Every `datum_conversions` entry resolves (section 10).
- Source ids are strings. A duplicate id drops the water-level source (also when its
  `currents_source_id` is shared by two sources), never the currents source.

A source dropped by any of these rules is reported and `generate_index.py` then exits 1, so the
index workflow fails and no index is committed until the problem is fixed.

## 10. Datum conversions and separation sources (`grib2-datum-separation`)

A water-level file can advertise how to express its level against another datum.

**Sign convention.** A separation is the height of `from_datum` above `to_datum`, in metres, so

    level_to = level_from + separation

(for example MSL above LAT is positive, so a level against LAT is the level against MSL plus the
separation).

A `grib2-datum-separation` source has `quantity: "datum_separation"`, `units: "m"`, and static
files (section 3.3, "Static File") with these extra fields:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `region_id` | String | Yes | The region whose water-level file this grid belongs to |
| `from_datum` | String | Yes | Datum of the level to convert from |
| `to_datum` | String | Yes | Datum of the result |
| `datum_method` | String | Yes | How the separation was derived: a method allowed (section 9.2) for `from_datum` or for `to_datum`, never `raw`. A `model_native` end is allowed: each grid belongs to one region's model grid |

Each file is one GRIB2 message on the same grid as the water-level file that points to it.
`from_datum` and `to_datum` differ, and a source has at most one grid per `region_id`, `from_datum`
and `to_datum`.

A water-level file points to a grid with `datum_conversions`:

```json
"datum_conversions": [
  { "to_datum": "lat", "source_id": "<separation source id>", "region_id": "<region id>" }
]
```

Rules: the pointer resolves to a grid of that source and region; the grid's `from_datum` equals
the file's resolved `vertical_datum`; the grid's `to_datum` equals the entry's `to_datum`; the
entry's `region_id` equals the file's own `region_id` (a file points only at the grid of its own
region); the
entry's `to_datum` differs from the file's datum; no two entries of one file have the same
`to_datum`. A consumer converts only through an advertised separation, and only while the two
files' grids are the same (first grid point, increments, `Ni`, `Nj`); a grid that no longer
matches the water-level file is ignored. The index publishes one
separation source, `lat_separation`: grids to `lat` for the CMEMS IBI, NWS and MED regions (from
`model_native`) and the STOFS regions (from `msl`).
