# MSL-LAT separation surface

`msl_lat.py` writes [`datums/msl-lat.gz`](../../datums/msl-lat.gz): how far
chart datum (LAT) lies below mean sea level, worldwide.

Ocean models give the water level (`zos`) about mean sea level, while
charted depths are mostly on LAT. A consumer adds the separation to a water
level to get its height above LAT, which a plotter can add to charted
depths. scripts/tide-current/generate_datum_separation.py samples it onto
each water-level region's grid (catalog source `lat_separation`). A separation
that is too large claims water that is not there, so wherever the data is
uncertain the file errs towards less water.

## Sources, best first

The file holds one grid per source; a reader takes the first one with a
value at a position.

1. **France**: Shom BathyElli v2.1, NM minus ZH (mean level minus chart
   datum), gridded at 0.01° within 2 km of its points. Licence Ouverte
   Etalab 2.0.
2. **Denmark**: SDFI DKMSL(2023) minus DKLAT(2023), within the EPSG area of
   use of DKLAT. CC BY 4.0, from the PROJ CDN.
3. **Netherlands**: NSGI NLGEO2018 (NAP, standing in for mean sea level)
   minus NLLAT2018, within its EPSG area of use. CC BY 4.0, from the PROJ
   CDN.
4. **French overseas ports**: Shom's [Références Altimétriques
   Maritimes](https://diffusion.shom.fr/references-altimetriques-maritimes-ram.html)
   (RAM, Licence Ouverte Etalab 2.0) give mean sea level above chart datum
   (NM) at 162 ports of New Caledonia, Polynesia, the Antilles, Guiana,
   Réunion, Mayotte and Saint-Pierre-et-Miquelon. Within 50 km of them,
   EOT20 (below) is scaled to their NM, with no margin, since NM is the
   charts' own datum. Leave-one-out over the 129 ports with a neighbour:
   median -0.01 m; 13 % give more than 0.1 m too much water, 2.3 % more
   than 0.3 m.
   Metropolitan ports are left out: BathyElli covers them.
5. **Everywhere else**: the [EOT20](https://doi.org/10.17882/79489) tide
   model (DGFI-TUM, CC BY 4.0) on its 1/8° grid. LAT is the lowest tide
   predicted hourly over 19 years from its astronomical constituents (S1,
   SA and SSA left out). Within 100 km of a coastal tide gauge of
   [TICON-3](https://doi.org/10.1594/PANGAEA.951610) (GESLA-3 based, CC BY
   4.0) it is scaled to match the gauges' LAT, computed the same way from
   their 37 constituents. Cells above 9 m (EOT20 in the Amazon and upper
   St. Lawrence) get no value.

## Accuracy and margin

Leave-one-out against 2,193 coastal gauges (each predicted from the others):

| | > 0.1 m too much water | > 0.3 m too much | water left out on average |
|---|---|---|---|
| EOT20 alone | 27 % | 16 % | 0.06 m |
| scaled to the gauges | 10 % | 3.6 % | 0.07 m |
| scaled, with margin | 3.5 % | 1.8 % | 0.25 m |

So the EOT20 grid keeps 90 % of the scaled separation minus 0.1 m near
gauges and 75 % elsewhere (`MARGIN_CORRECTED`, `MARGIN_UNCORRECTED`). The
national surfaces are used as they are. What remains are harbours, lagoons
and waters behind dams whose tide differs from the open coast; no grid
here resolves them. Not for navigation.

## File format

gzip of: the line `MSLLAT2`, one line of JSON
`{ attribution, grids: [{ name, lon0, lat0, di, dj, ni, nj, scale, nodata }] }`,
then each grid's `ni × nj` little-endian uint16 values in that order, rows
south to north, each row west to east from `lon0`. A value times `scale`
is metres LAT lies below MSL; `nodata` marks no value.

## Running it

- EOT20: `85762.zip` from [SEANOE](https://doi.org/10.17882/79489) (about
  2 GB); unzip `ocean_tides.zip` from it.
- TICON-3: `TICON_3.txt` from
  [PANGAEA](https://download.pangaea.de/dataset/951610/files/TICON_3.zip).
- BathyElli v2.1 ZH and NM, unpacked:
  `https://services.data.shom.fr/INSPIRE/telechargement/prepackageGroup/BATHYELLI_2_1_PACK_DL/prepackage/BATHYELLI_ZH_ell_V2_1/file/BATHYELLI_ZH_ell_V2_1.7z`
  and the same with `NM` in place of `ZH`.
- RAM: `RAM_PACK.7z` from
  `https://services.data.shom.fr/public/download/prepackageGroup/RAM_PACK_DL/prepackage/RAM_PACK/file/RAM_PACK.7z`;
  its `RAM_PACK/CSV/RAM.csv`.
- From https://cdn.proj.org: `dk_sdfi_dkmsl_2023.tif`,
  `dk_sdfi_dklat_2023.tif`, `nl_nsgi_nlgeo2018.tif`,
  `nl_nsgi_nllat2018.tif`.

```sh
pip install -r requirements.txt
python3 msl_lat.py --eot20 <dir>/ocean_tides --ticon TICON_3.txt \
  --bathyelli <dir> --proj <dir> --ram RAM.csv ../../datums/msl-lat.gz
```

It takes about 15 minutes on four cores and 4 GB of memory.
