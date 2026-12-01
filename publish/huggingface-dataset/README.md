---
license: cc-by-4.0
pretty_name: Berlin land surface temperature at 10 m (summer 2026, L4 seed 2)
tags:
  - geospatial
  - land-surface-temperature
  - landsat
  - remote-sensing
  - berlin
---

# Berlin land surface temperature at 10 m

Draft dataset card. Items marked "to confirm" are not verified.

## What it is

Land surface temperature (LST) maps of Berlin at 10 m, made by the final model (arm L4, seed 2,
`v6m-070b33c-l4-seed2-ep40-cos`) from Landsat 8/9 overpasses. Model: `<HF MODEL URL>`.
Code: `<GITHUB URL>`. Archive with DOI: `<ZENODO DOI>`.

## Files

- One folder per Landsat scene, `<scene_id>/`, holding `<scene_id>.lst10m.tif` and
  `<scene_id>.inference.json` (provenance of the run). Scene ids look like
  `LC08_L2SP_192023_20260503_02_T1`.
- One GeoTIFF per overpass in `overpass/`: `<sensor>_<path>_<date>.lst10m.tif`, for example
  `LC08_192_20260503.lst10m.tif`, with `<overpass>.json`. It is the mean of the scene products of
  the same path and date; pixels covered by two scenes get the mean (`src/blst/product/mosaic.py`).
- Source of the file list: `provenance/products_2026.tsv`. For L4 2026: 42 scene GeoTIFFs and
  21 overpass GeoTIFFs, about 457 MB (129 files) with the JSON files (local copy of the run outputs). The same
  list also holds the L1 arm (same layout) and 23 L4 minus L1 difference maps; which of these are
  published is open.
- Products for 2025 (39 scenes, 20 overpasses, about 441 MB) also exist. 2025 is the test year of
  the model; whether they are published is open.

## Format

- Grid: EPSG:25833, 10 m, canonical Berlin grid with origin (369190, 5838410) (`src/blst/grid.py`).
- One band, float32, unit Kelvin (band description "10 m LST Kelvin"), nodata NaN.
- Cloud-optimised GeoTIFF, tiled, deflate with predictor 3 (`src/blst/product/inference.py`).
- Pixels where the 100 m Landsat cell is not valid are NaN (`mask_native_invalid`, product form
  `block1000-masked`).

## Scenes

Landsat 8/9 overpasses from May to September 2026 (dates in `provenance/products_2026.tsv`,
2026-05-02 to 2026-09-23), selected with `configs/selection/inference_2026_v4.yaml` (year 2026,
cutoff 2026-09-30). These years are outside the training, validation and test years
(2017 to 2025). The scene selection thresholds for 2026 are the same as for training:
`inference_2026_v4.yaml` inherits `full_2017_2026_v4.yaml` and overrides only years, months,
cutoff and output path.

## How it was made

1. Landsat LST at 100 m is averaged to 1 km blocks (the prior).
2. The 22-channel feature stack (see the model card) is built on the 10 m grid.
3. The U-Net predicts a correction; prior plus correction is the 10 m LST, in 160 px tiles
   (stride 160).
4. Scenes are mosaicked per overpass.

## Limits

- Validated at 100 m only (validation 2024); no 10 m ground truth exists. See the model card.
- Berlin only; May to September; clear-sky Landsat scenes only.
- Static inputs come from fixed vintages: imperviousness 2021 for scene years from 2020 on
  (`vintage_for_scene_year` in `src/blst/data/static/imperviousness.py`); LoD2 buildings from
  the vintages 2017, 2021, 2022 (`configs/lod_vintages/v6.yaml`) plus 2024 from the static steps
  3-4. Each scene year takes the vintage from the carry-forward mapping read in
  `src/blst/data/dynamic/geometry.py` (`year_to_vintage`); the mapping file is not in this
  repository. For 2026 the latest vintage, 2024, is inferred, not read from the file (to confirm).
- Tile seams: tiles do not overlap, so edges between tiles can show steps. The thesis notes
  steps at tile edges in the seasonal mean (open point in the thesis material); not quantified here.

## Licence and attribution

CC BY 4.0. Notices (see `publish/ATTRIBUTION.md`):

> Landsat Collection 2 Level-2 image courtesy of the U.S. Geological Survey.
> Contains modified Copernicus Sentinel data 2026.
> Contains modified Copernicus Climate Change Service information 2026.
> Berlin geodata: Geoportal Berlin (Datenlizenz Deutschland Zero 2.0).

## Citation

`Pignotti, S. (2026): Berlin land surface temperature at 10 m. Zenodo. <ZENODO DOI>`
and the thesis (see `CITATION.cff`).
