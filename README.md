# blst: Berlin land surface temperature at 10 m

Code of a master's thesis that downscales Landsat land surface temperature
(LST) over Berlin from a 1 km prior to 10 m with a residual U-Net. The model
gets a 22-channel feature stack (Sentinel-2 spectral bands and indices,
building morphology from LoD2, shadows, ERA5 weather) and predicts a 10 m
correction to the prior; it is trained and scored on the 100 m Landsat
observation.

This repository holds only the final process ("v6"): data chain, training of
the ablation matrix, validation, spatial holdout and cross-validation, and the
Berlin-wide 10 m product. It is a rewrite of the code that produced the
thesis results (dead branches removed); the reported numbers were produced by
the original code, not by this repository. The final model is arm L4,
seed 2 (`v6m-070b33c-l4-seed2-ep40-cos`).

## Layout

| Path | What |
|---|---|
| `src/blst/data/` | Data chain, steps 1-8: scene selection, ARD (Landsat, Sentinel-2 mosaic, ECOSTRESS), static layers (LoD2, DSM, horizon, SVF, imperviousness, vegetation), dynamic layers (shadows, ERA5), feature stacks, training release, patch index |
| `src/blst/model/`, `src/blst/train.py` | U-Net, training task, patches and caches, ablation arms, spatial holdout |
| `src/blst/data/embeddings/`, `src/blst/model/tessera_adapter.py` | TESSERA comparison arm (validation only): the annual 128-channel embedding product on the 10 m grid and a 1x1 adapter in place of the 8 morphology and shadow channels; configs `tessera_arm` and `tessera_arm_spatial_holdout` |
| `src/blst/model/baseline.py`, `random_forest.py`, `src/blst/baselines.py` | Reference arms: naive prior-expand baseline and random-forest residual baseline (one forest per ladder rung L1-L4) |
| `src/blst/data/stadtstruktur/` | Urban-structure evaluation layer (Umweltatlas 06.07/06.08 shares on the 100 m and 1 km grid) and its class review; grouping "proposal B" is the one the analyses use. Not a model input |
| `src/blst/data/eda/` | Training-data EDA (thesis 3.3): distributions, scale, correlations, urban-structure contrasts and eligibility tables of the training release; the 2025 test split stays closed unless `--evaluate-test` is given. Not a model input |
| `src/blst/data/emissivity/` | Read-only diagnostic of how much the Landsat surface temperature target depends on its scene-NDVI emissivity adjustment (product, static ASTER GED v3, uniform and fixed emissivity) |
| `src/blst/evaluate/` | Validation rescore, paired scene bootstrap, holdout and CV tables, epoch curves, per-cell validation exports and the exploratory spatial error analysis |
| `src/blst/product/` | 10 m scene inference (block1000 prior, masked, 160 px tiles) and per-overpass mosaic |
| `configs/` | v6 configs only |
| `cloud/` | Container, entrypoint and a dry-run launcher for Vertex AI (see `cloud/README.md`) |
| `provenance/` | Facts of the archived run: commits, hashes, run table, resolved configs, frozen helper scripts |
| `tests/` | `unit/`, `golden/` (parity with the archived code and recorded hashes), `e2e/` (synthetic CPU run) |

Each step has a command line entry point: `blst-select`, `blst-ard`,
`blst-static`, `blst-dynamic`, `blst-features`, `blst-training-data`,
`blst-train`, `blst-baseline`, `blst-evaluate`, `blst-product`, and for the
analysis layers `blst-stadtstruktur`, `blst-eda` and `blst-emissivity` (`--help` on each).

## From raw data to products

The chain in order. Every command takes a Hydra config name from `configs/` (`--help` shows the
arguments) and reads and writes under `BLST_DATA_ROOT` (see "Data and the cloud run"). The full
chain needs the raw data and credentials listed there; the archived data is not public.

```sh
uv sync                                                      # 1. install (Python 3.12)
blst-select build --config-name full_2017_2026_v4            # 2. scene selection (manifest v4)
blst-ard run --config-name landsat_ecostress_v10             # 3. ARD: Landsat and ECOSTRESS
blst-ard run --config-name sentinel2_mosaic_v10              #    ARD: Sentinel-2 mosaic
blst-static sources --config-name v6                         # 4. static layers: sources
blst-static derived --config-name v6                         #    derived geometry
blst-static lod-vintages --config-name v6                    #    historical LoD vintages
blst-dynamic run --config-name v6                            # 5. shadows and ERA5 scene values
blst-features run --config-name v6                           # 6. 22-channel feature stacks
blst-training-data release --config-name v3                  # 7. training release
blst-training-data patch-index --config-name patch_index_v3  # 8. patch index
blst-train v6_l4_locked seed=2 trainer.max_epochs=40 \
    trainer.lr_schedule.name=cosine                          # 9. training (final model: arm L4)
blst-product scene --checkpoint <best.ckpt> --config-name v6_l4_locked \
    --out <out-dir> --mosaic                                 # 10. 10 m scene products and mosaics
```

Steps 2-8 are the data chain of the "Layout" table; for the 2026 inference scenes use the
`*_inference_2026` configs of steps 2, 5 and 6. Validation and holdout tables come from
`blst-evaluate` and `blst-baseline`.

## Run the tests

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv sync
uv run pytest -q -p no:cacheprovider
```

This runs offline on a CPU. The end-to-end test builds a tiny synthetic Berlin,
runs it through the real stage functions, trains a few steps, evaluates and
writes a 10 m product. Golden tests compare the code with fixtures produced by
the archived code. Tests marked `archive` need local copies of archived run
outputs (`BLST_ARCHIVE`, a folder laid out like the original results folder)
and skip with a message naming what is missing; tests that reproduce
bucket-dependent hashes need `BLST_ARCHIVE_DATA_ROOT`.

## Data and the cloud run

All data paths are relative to one root, set with `BLST_DATA_ROOT` (a local
folder or a `gs://` bucket). The full chain ran on Google Cloud: data steps on
a VM, training and rescoring as Vertex AI custom jobs on one GPU each.
`cloud/launch.py` prints the job specification by default and submits only
with `--submit`. The test year (2025) stays closed: test evaluation runs only
with an explicit opt-in (`evaluate_test=true`) and is off by default, for
`blst-train` and `blst-baseline` alike.

### Data access and credentials

No secret value belongs in the repository, a config or a command line.

- Sentinel-2 and Landsat scenes come from the Microsoft Planetary Computer STAC API; the
  `planetary-computer` package signs the requests, no account setup is needed.
- ECOSTRESS (NASA Earthdata) is read through `earthaccess`, which logs in with your Earthdata
  account (`earthaccess.login()`: environment variables, `~/.netrc` or an interactive prompt; see
  the earthaccess documentation).
- ERA5-Land hourly data is downloaded with `cdsapi` (`src/blst/data/dynamic/era5.py`). It needs a
  free Copernicus Climate Data Store account, the ERA5-Land licence accepted on the CDS site, and
  your personal access token in `~/.cdsapirc` (or the `CDSAPI_URL` and `CDSAPI_KEY` environment
  variables), as described in the CDS API documentation.
- ASTER GED v3 (only the emissivity diagnostic, `blst-emissivity --aster-ged`,
  `src/blst/data/emissivity/aster_ged.py`) needs a NASA Earthdata bearer token in the environment
  variable `EARTHDATA_TOKEN`. The token is sent only in the request header and is never logged.
  Tiles are cached under `.scratch/aster-ged-v3/` (git-ignored).
- TESSERA embeddings (comparison arm only, `src/blst/data/embeddings/tessera.py`) need
  `geotessera>=0.11`, which is not installed by `uv sync`: its `zarr>=3` requirement conflicts with
  the pinned `zarr==2.18.7` of this stack. Install it in a separate environment for the
  acquisition step.

## Relation to the archived run

The thesis results were produced with the archived repository at the commits
listed in `provenance/final_model.json` (training at `070b33c`, spatial
holdout at `3dd308c`/`99a71cf`, cross-validation at `dd6805d`, products at
`e474265`). `provenance/runs.csv` lists every run with its checkpoint hash and
validation score; `provenance/data_steps.csv` lists the data steps with their
configs and commits (some commits are inferred and marked as such).
In `provenance/resolved_configs.json` the 27 matrix runs (`v6m-*`) carry
`evaluate_test=true`: they scored the 2025 test year once, and those values stayed
sealed outside this repository. The frozen scripts under `provenance/vertex-runs/scripts/`
that read the test year say so in their first line; `SHA256SUMS` holds the hashes of
the originals, not of these copies.

What the golden tests show against the original:

- One CPU float32 training step for the L4 and L5 configurations matches
  (loss, gradient norms, updated weights).
- The forward pass of two archived checkpoints matches.
- The evaluation tables rebuild from the archived validation exports.
- The four archived random forests (validation-only run) load through the port and
  predict the stored 10 m residual of the probe patch bit for bit; scoring that patch
  gives the stored per-patch record, for the forests and the naive baseline; the
  train-row selection digest and the composed config match the archived run.
- The urban-structure release (five vintages) and its class review rebuild from the
  archived source blocks: tables identical, two transition tables to 1e-12.
- The spatial error analysis (scene bias, Moran's I, urban-structure groups, per-scene
  table, random-forest stage pair) rebuilds both archived reports byte for byte from the
  archived validation exports.
- The six archived TESSERA runs (temporal and spatial holdout, seeds 0-2): the launcher
  rebuilds their labels and resolved configs, the guards admit them, and their stored
  validation reports, holdout counts and best epochs recompute from the archived
  per-patch exports and epoch curves.
- The training EDA's inventory, exclusion, coverage, class-support and eligibility tables
  rebuild exactly from the archived inputs of the train and validation splits. The tables
  that need a raster scan (LST, features, correlations) have no archived inputs and are
  covered by unit tests only.
- The emissivity diagnostic is checked by its synthetic self-check: the forward model
  inverts a synthetic scene back to its surface temperature within 1e-13 K. Its scene
  run reads Planetary Computer and NASA Earthdata and has no archived table to compare with.

Not compared: mixed-precision training and multi-epoch training on real data.

What a fresh public checkout cannot verify, because the archived data is not
public: most config-hash checks (they skip unless `BLST_ARCHIVE_DATA_ROOT`
is set to the archived `gs://<bucket>`), the SSIM artifact hash and the
spatial-holdout assignment hashes (also behind that variable), and the
full-scene product parity (skipped unless `BLST_FULLSCENE=1`, with the archive
in `BLST_ARCHIVE` and the inputs named in `tests/golden/test_product_archive.py`,
e.g. `BLST_SCALER_JSON`). Three hashes (patch cache key, dynamic v6 configs,
features v6 config) cannot be recomputed locally even with the archive root.
`BLST_OLD_REPO` points to the old repository for the checks that read it.

## License

Code: MIT (see `LICENSE`). Model weights and data products: CC BY 4.0; required source notices in
`publish/ATTRIBUTION.md`.
