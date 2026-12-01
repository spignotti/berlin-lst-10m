---
license: cc-by-4.0
library_name: pytorch
pipeline_tag: image-to-image
tags:
  - land-surface-temperature
  - downscaling
  - landsat
  - sentinel-2
  - remote-sensing
  - geospatial
  - u-net
  - berlin
---

# blst L4 seed 2: Berlin land surface temperature at 10 m

Draft model card. Items marked "to confirm" are not verified.

## What the model does

A residual U-Net. It takes a 22-channel feature stack on the 10 m grid (Sentinel-2 bands and
indices, building and vegetation structure, sky view factor, shadows, ERA5-Land weather) and the
Landsat land surface temperature (LST) averaged to 1 km blocks as a prior. It predicts a 10 m
correction to that prior in Kelvin. The model is trained and scored against the 100 m Landsat
observation: the 10 m prediction is averaged to 100 m for the loss.

Final model of a master's thesis: ablation arm L4 (all 22 channels, masked L1 loss), seed 2,
run `v6m-070b33c-l4-seed2-ep40-cos`.

## Intended use and limits

- Berlin only (EPSG:25833 grid of the Berlin bounding box). No other city or region was used.
- Scenes from May to September only (selection config months 5 to 9).
- The prior comes from Landsat at 1 km. The model refines it; it does not work without it.
- Validated at 100 m only. There is no 10 m ground truth, so the 10 m detail is not validated.
- Static inputs (buildings, terrain, vegetation height, imperviousness) come from fixed vintages
  and do not follow later change in the city. LoD2 building vintages: 2017, 2021, 2022
  (`configs/lod_vintages/v6.yaml`) plus 2024 from the static steps 3-4; each scene year takes the
  vintage given by the carry-forward mapping read in `src/blst/data/dynamic/geometry.py`
  (`year_to_vintage`). The mapping file itself is not in this repository; for 2026 the latest
  vintage, 2024, is inferred, not read from the file (to confirm).
- Not for operational, legal or health decisions.

## Inputs (22 channels)

From `provenance/final_model.json` (`active_channel_names`, same list as
`configs/modeling/v6_l4_locked.yaml`), in this order:

B02, B03, B04, B08, B11, B12, ndvi, ndwi_mcfeeters, ndbi, s2_broadband_albedo,
building_height_mean, building_coverage_ratio, vegetation_height_mean, canopy_cover_fraction,
imperviousness, svf, t2m_scene, ssrd_scene, wind_speed_10m_scene, tp_0_72h, shadow_building,
shadow_vegetation.

Features are scaled with a scaler fitted on the training release (`scaler.json`). Plus one prior
channel (1 km block mean LST in Kelvin).

## Training data and split

Landsat 8/9 Collection 2 Level-2 scenes over Berlin with coupled Sentinel-2 scenes, May to
September, selection config `full_2017_2026_v4`. Split by year:

| Split | Years |
|---|---|
| Train | 2017 to 2023 (5523 patches) |
| Validation | 2024 (1047 patches, 265832 valid 100 m cells) |
| Test | 2025, held out |

Source: `provenance/final_model.json`.

## Training setup

From `provenance/final_model.json` and the locked config `v6_l4_locked`:

- U-Net, base width 32, depth 4; masked L1 loss.
- 40 epochs, cosine schedule with 2 warm-up epochs, eta_min 0, learning rate 0.001,
  weight decay 0, batch size 4, precision 16-mixed, one GPU.
- Seed 2. Checkpoint kept at the best validation 100 m MAE: epoch 35 (1-based).
- Training code commit `070b33c` of the archived working repository.

## Evaluation

Validation 2024, MAE at 100 m in Kelvin. The epoch was chosen on this same metric, so the value is
slightly optimistic.

| Item | Value | File |
|---|---|---|
| L4 seed 2, best epoch 35, validation/mae_100m | 0.3767 K | `provenance/final_model.json` (`best_val_mae_100m_K`), `provenance/runs.csv` |
| L4 seeds 0, 1, 2 | 0.3801, 0.3756, 0.3767 K | `provenance/runs.csv` (`best_val_mae_100m`) |
| L1 seeds 0, 1, 2 (arm without the extra channels) | 0.4118, 0.4064, 0.4143 K | `provenance/runs.csv` |

Test 2025 (24 scenes, 14 overpasses, 1508 patches), evaluated once on 2026-11-20 after model,
seed and epoch were frozen; it was not used for any decision. MAE at 100 m in Kelvin, 95 % paired
scene bootstrap interval (B = 10 000):

| Item | Value | File (archived run outputs) |
|---|---|---|
| L4 seed 2, scene-weighted | 0.420 K [0.377; 0.471] | `analysis/anomalies/level_ci.txt` |
| L4 seed 2, pooled over cells | 0.393 K [0.362; 0.418] | `analysis/anomalies/level_ci.txt` |
| L4 minus naive prior expansion (scene-weighted) | -0.817 K [-0.930; -0.711] | `analysis/test2025-summary.md` |
| L4 minus Random Forest stage 4 (scene-weighted) | -0.634 K [-0.734; -0.547] | `analysis/test2025-summary.md` |

Copied from the thesis results notes; the author checks them against the final thesis text.

## How to use

The checkpoint is a PyTorch Lightning checkpoint of `blst.model.task.RealLSTTask`. It needs the
code in the GitHub repository (`<GITHUB URL>`). Install with `uv sync` (Python 3.12).

```python
from pathlib import Path
from blst.model.task import RealLSTTask

task = RealLSTTask.load_from_checkpoint(
    "best.ckpt", map_location="cpu", strict=True
)
task.eval()
```

Not run: the names `RealLSTTask` (`src/blst/model/task.py`), `load_rescore_task` and
`compose_inference_config` (`src/blst/product/runtime.py`) exist in the repo, but I did not run
this snippet and I did not check that a bare `load_from_checkpoint` works without the SSIM range
artifact path stored in the checkpoint. The tested route is `load_rescore_task` with the locked
config. Scene inference needs the feature stacks and the Landsat prior, which are not in this
repository: the `blst-product scene` command reads them from `BLST_DATA_ROOT`.

## Files in this model repository

| File | Bytes | sha256 |
|---|---|---|
| `best.ckpt` (L4 seed 2) | 377042214 | `e187f3f42b83db175b5219510be7189cd43eee8290c9ade0a863a9fe571a5e2c` |
| `scaler.json` | to fill (file is not on the local disk; download from the bucket) | `843ce452b6f8595d64f96ed1b56f40617279acdb8d3e89c99ed99ab387ed2ca2` |
| SSIM data-range file | to fill | `9d27386d4f44d33d11d1c9662389609473a2e173396bc36c3d4edc81cd00c8dd` (recorded in provenance). The file committed at `configs/modeling/ssim_data_range/v1.yaml` has a different hash (`9c19bb5a...`), so upload the archived file from the bucket, not the committed one. |

Hashes: `provenance/final_model.json`. The upload is checked against these before publishing.

## Licence and attribution

Weights: CC BY 4.0. Code: MIT. Sources and required notices:
`publish/ATTRIBUTION.md` (copy of the block below).

> Landsat Collection 2 Level-2 image courtesy of the U.S. Geological Survey.
> Contains modified Copernicus Sentinel data 2017-2024.
> Contains modified Copernicus Climate Change Service information 2017-2024.
> Berlin geodata: Geoportal Berlin (Datenlizenz Deutschland Zero 2.0).

## Citation

```bibtex
@mastersthesis{pignotti2026,
  author = {Pignotti, Silas},
  title  = {Urban-kontextsensitives Downscaling satellitenbasierter Oberfl{\"a}chentemperaturen mit Deep Learning: Eine Ablationsstudie f{\"u}r Berlin},
  school = {Berliner Hochschule f{\"u}r Technik},
  year   = {2026}
}
```
