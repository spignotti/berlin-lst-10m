# L5: size of the loss terms with the final SSIM range (L = 30.622 K)

Code: Thermal-aware loss from `modeling/metrics.py` (`thermal_objective_batch`, identical at 070b33c and main 4b9bbbe); weights SSIM 0.1, gradient 0.1 (`THERMAL_AWARE_SSIM_WEIGHT`, `THERMAL_AWARE_GRAD_WEIGHT`); L from `configs/modeling/ssim_data_range/v1.yaml`.

## Method
1. Checkpoints: L5 seeds 0–2 (`v6m-070b33c-l5-seed*-ep40-cos`, best.ckpt, read-only from GCS) and L4 seed 2 (local). No training, no W&B, no GCS writes.
2. Validation 2024 patches (1 047) read via the repo's `build_validation_cache` (read-only GCS), 22 channels; forward pass on CPU, pooling to 100 m as in training.
3. Per patch (batch of one) `thermal_objective_batch` with L = 30.622 K: L1 term, 0.1 · (1 − SSIM) term, 0.1 · gradient term; share = term / (sum of the three). No patch was SSIM-unsupported.
4. L4 predictions get the same terms (L4 was trained with plain L1; the thermal terms are only evaluated on them).
5. Training-time numbers are the logged epoch aggregates (`epoch_metrics.json`, support-weighted), not recomputed. Not done: training patches 2017–2023 (the repo cache path refuses the train split; the logged train aggregates cover it); gradient-norm shares (first attempt returned zeros under `inference_mode`, dropped).

## Result: per-patch shares of the L5 loss on validation 2024, % (mean / median / 5–95 %)
| Checkpoint | L1 | SSIM term | Gradient term | pooled SSIM / grad |
|---|---|---|---|---|
| l5-seed0 | 92.26 / 92.17 / 90.86 – 93.85 | 0.90 / 0.80 / 0.37 – 1.78 | 6.84 / 6.90 / 5.29 – 8.20 | 0.90 / 6.66 |
| l5-seed1 | 92.23 / 92.15 / 90.79 – 93.88 | 0.91 / 0.80 / 0.38 – 1.79 | 6.86 / 6.93 / 5.32 – 8.21 | 0.92 / 6.66 |
| l5-seed2 | 92.28 / 92.20 / 90.82 – 93.85 | 0.91 / 0.81 / 0.38 – 1.76 | 6.82 / 6.88 / 5.29 – 8.20 | 0.92 / 6.62 |
| l4-seed2 | 92.23 / 92.16 / 90.86 – 93.87 | 0.91 / 0.81 / 0.38 – 1.73 | 6.86 / 6.94 / 5.21 – 8.23 | 0.92 / 6.66 |

## Logged during training (epoch aggregate of the weighted terms, % of total)
| Seed | train ep 1: SSIM / grad | train ep 40: SSIM / grad | validation ep 40: SSIM / grad |
|---|---|---|---|
| seed0 | 1.81 / 5.80 | 0.55 / 8.18 | 0.91 / 6.63 |
| seed1 | 1.80 / 5.80 | 0.55 / 7.96 | 0.93 / 6.63 |
| seed2 | 1.90 / 5.74 | 0.55 / 8.19 | 0.93 / 6.59 |

Absolute values at epoch 40 (train, seed 0): L1 0.192 K, SSIM term 0.0011, gradient term 0.0172.

## Conclusion
Der SSIM-Term trägt im finalen Setup (L = 30,622 K) im Mittel 0,9 % des L5-Verlusts auf der Validierung 2024 (5–95 %: 0,4–1,8 %) und im Training 1,8 % in Epoche 1, 0,55 % in Epoche 40; das ist klein, aber größer als der im alten Audit mit L = 250 K genannte Anteil (0,03–0,3 %). Der Gradiententerm trägt 6,8 % (Validierung) bzw. 5,8 % (Epoche 1) bis 8,2 % (Epoche 40, Training), der L1-Anteil liegt bei 91–93 %. Die Anteile der L5-Modelle unterscheiden sich kaum von denen der L4-Vorhersagen (SSIM 0,91 %, Gradient 6,9 %); die Seeds sind praktisch gleich.
