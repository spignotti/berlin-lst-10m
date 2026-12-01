# cloud

The thin glue that ran the training jobs on Google Vertex AI. It is kept next to the pipeline for
documentation and is **not executed here**: nothing in this directory runs in the tests except two
offline unit tests: `tests/unit/test_cloud_launch.py` builds job specs and never submits, and
`tests/unit/test_cloud_evidence.py` checks the evidence writer.
`blst` itself does not import any of it.

| File | Purpose |
|---|---|
| `Dockerfile` | Image: python 3.12 slim bookworm (amd64), uv 0.7.2, locked stack from `uv.lock` (torch 2.2.2 wheel brings its CUDA libraries, the driver comes from the Vertex worker), non-root user. Build from the repo root: `docker build -f cloud/Dockerfile .`. Same base and torch/CUDA choices as the archived image; the archived secrets CLI is gone, the job needs no secret. |
| `entrypoint.sh` | `train <config> [overrides]` runs `blst-train`, then `evidence.py`; `rescore [args]` runs `blst-evaluate rescore`. |
| `evidence.py` | Uploads, create-only, the best checkpoint, the epoch curve and the optional validation export, then writes `evidence.json` (epoch curve, summary without test keys, checkpoint hash, sealed-test hash). Only the `full` profile of the archived writer is ported. |
| `launch.py` | Builds the CustomJob spec per run: `matrix`, `holdout`, `cv`, `tessera`, `tessera-spatial-holdout`, `rescore`. |

## Order of a run

1. Build and push the image from a clean commit; note its digest (`...@sha256:<64 hex>`).
2. `uv run python cloud/launch.py matrix --source-sha <40 hex> --image-uri <image@digest>`
   prints the specs as JSON (dry run, the default). Select with `--arm L4 --seed 2`; `cv` also
   takes `--fold 0..4`.
3. `uv sync --group cloud`, then the same command with `--submit` creates the jobs. Placeholders
   are refused; a label whose `evidence.json` already exists is refused.
4. The container trains, uploads and writes `<evidence-prefix>/<label>/evidence.json`.
5. `launch.py rescore ...` re-scores the matrix checkpoints on validation 2024.

## Parameters and environment

Every value is a flag or an environment variable; the defaults are placeholders (`YOUR-...`).

| Flag | Variable | Meaning |
|---|---|---|
| `--image-uri` | `BLST_IMAGE_URI` | image pinned by digest |
| `--service-account` | `BLST_SERVICE_ACCOUNT` | job service account |
| `--project`, `--region` | `BLST_GCP_PROJECT`, `BLST_GCP_REGION` | submit target |
| `--evidence-prefix` | `BLST_EVIDENCE_PREFIX` | where runs write (default `$BLST_DATA_ROOT/vertex-runs`) |
| | `BLST_DATA_ROOT` | bucket root `gs://<bucket>`, also read by the configs |

Inside the container the launcher sets `BLST_RUN_LABEL`, `BLST_SOURCE_SHA`, `BLST_IMAGE_DIGEST`,
`BLST_OUTPUT_ROOT`, `BLST_EVIDENCE_URI`, `BLST_EPOCH_METRICS_URI` and, for holdout and cv,
`BLST_VALIDATION_EXPORT_URI`. Hydra overrides come from `blst.config.launcher_overrides`.

## Archived runs and labels

The label is the run's name in `provenance/runs.csv` and `provenance/resolved_configs.json`:

- matrix: `v6m-<sha7>-<arm>-seed<N>-ep40-cos` (9 arms x seeds 0-2 from `configs/ablation/v6_matrix.yaml`)
- spatial holdout: `v6sh-<sha7>-<arm>-seed<N>-ep40-cos-notest`
- cross-validation: `v6cv-<sha7>-<arm>-cv5-fold<K>-seed0-ep40-cos-notest` (L1 and L4)
- TESSERA: `v6cv-<sha7>-tessera[-temporal]-seed<N>-ep40-cos-notest` (`tessera-spatial-holdout`
  and `tessera`, seeds 0-2, configs `tessera_arm_spatial_holdout` and `tessera_arm`; 20,400 s
  timeout, prebuilt patch cache, per-patch validation export uploaded; output root
  `data/runs/tessera[-spatial-holdout]/<label>/seed-<N>`)

`<sha7>` is the first 7 characters of `--source-sha`. The output root is
`data/runs/<arm config>[-spatial-holdout]/<label>/seed-<N>`, as stored in the resolved configs.

## Test 2025

The test-2025 pass is **off**: every spec carries `evaluate_test=false`. Only
`launch.py matrix --evaluate-test` turns it on (the archived matrix runs scored it once);
`holdout`, `cv` and both TESSERA modes refuse the flag.

## Left out of the archived launcher

Smoke, probe, efficiency and verification modes, run locks and ledgers, budget and exposure
checks, status polling and cancel logic, the secrets-vault login and
early-stopping options (no archived run used them). The frozen per-campaign submit scripts are in
`provenance/vertex-runs/scripts/`.
