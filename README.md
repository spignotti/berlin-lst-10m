# blst: Berlin land surface temperature at 10 m

Code of a master's thesis that downscales Landsat land surface temperature
(LST) over Berlin from a 1 km prior to 10 m with a residual U-Net. The model
gets a 22-channel feature stack (Sentinel-2 spectral bands and indices,
building morphology from LoD2, shadows, ERA5 weather) and predicts a 10 m
correction to the prior; it is trained and scored on the 100 m Landsat
observation.

This repository holds only the final process ("v6"): data chain, training of
the ablation matrix, validation, spatial holdout and cross-validation, and the
Berlin-wide 10 m product. It is a faithful port of the archived working
repository: same numerics, dead branches removed. The final model is arm L4,
seed 2 (`v6m-070b33c-l4-seed2-ep40-cos`).

## Layout

| Path | What |
|---|---|
| `src/blst/data/` | Data chain, steps 1-8: scene selection, ARD (Landsat, Sentinel-2 mosaic, ECOSTRESS), static layers (LoD2, DSM, horizon, SVF, imperviousness, vegetation), dynamic layers (shadows, ERA5), feature stacks, training release, patch index |
| `src/blst/model/`, `src/blst/train.py` | U-Net, training task, patches and caches, ablation arms, spatial holdout |
| `src/blst/evaluate/` | Validation rescore, paired scene bootstrap, holdout and CV tables, epoch curves |
| `src/blst/product/` | 10 m scene inference (block1000 prior, masked, 160 px tiles) and per-overpass mosaic |
| `configs/` | v6 configs only |
| `cloud/` | Container, entrypoint and a dry-run launcher for Vertex AI (see `cloud/README.md`) |
| `provenance/` | Facts of the archived run: commits, hashes, run table, resolved configs, frozen helper scripts |
| `tests/` | `unit/`, `golden/` (parity with the archived code and recorded hashes), `e2e/` (synthetic CPU run) |

Each step has a command line entry point: `blst-select`, `blst-ard`,
`blst-static`, `blst-dynamic`, `blst-features`, `blst-training-data`,
`blst-train`, `blst-evaluate`, `blst-product` (`--help` on each).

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
with an explicit opt-in (`evaluate_test=true`) and is off by default.

## Relation to the archived run

The thesis results were produced with the archived repository at the commits
listed in `provenance/final_model.json` (training at `070b33c`, spatial
holdout at `3dd308c`/`99a71cf`, cross-validation at `dd6805d`, products at
`e474265`). `provenance/runs.csv` lists every run with its checkpoint hash and
validation score; `provenance/data_steps.csv` lists the data steps with their
configs and commits (some commits are inferred and marked as such). The golden
tests show that this code loads the archived checkpoints, takes the same
training step and rebuilds the stored validation, holdout and CV tables.

## License

Not yet chosen.
