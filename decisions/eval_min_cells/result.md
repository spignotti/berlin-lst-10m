# eval_min_cells

**Question.** From how many valid 100 m cells on does an overpass day count in the evaluation? The evaluation averages the error per day with equal weight and the verdicts rest on the paired difference d = MAE(L4) - MAE(L1) per day; a day of a few patches may add more noise than the days differ among themselves.

**Data.** Per-patch evaluation exports of the old run (v6m-070b33c, arms L1 and L4, seeds 0 to 2, `exports/matrix/` for 2024 validation, `test2025/matrix-test/` for 2025 test, under `BLST_THESIS_DATA`). 15 overpass days in 2024 and 14 in 2025. A patch is 16 x 16 cells and has 244 to 256 valid cells. A patch in both scenes of a day counts once (the scene with more valid cells): 1 047 rows become 809 day patches in 2024 and 1 508 become 1 169 in 2025; the cells only in the other scene are lost (at most 344 in 2024, 377 in 2025). Both arms have the same valid cells in every patch.

**Criterion** (fixed before the run, `decisions/README.md`). Per seed, on the contiguous draw with both years together: the smallest k with Noise(k) below the day-to-day spread, as k x 256 cells rounded up to the next 500; the largest of the three seeds' values.

**Outcome.** Unit: the overpass day. Noise and spread in K of d. Large days (at least 10 000 cells): 6 of 15 in 2024, 9 of 14 in 2025, 15 together, with 41 to 261 patches each. 2 000 draws per day and k.

| k (patches) | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Noise, contiguous | 0.061 to 0.064 | 0.047 to 0.051 | 0.037 to 0.040 | **0.029 to 0.031** | 0.024 to 0.026 | 0.018 to 0.020 |
| Noise, random | 0.061 to 0.065 | 0.043 to 0.046 | 0.030 to 0.032 | 0.021 to 0.022 | 0.014 to 0.015 | 0.009 to 0.010 |

Ranges over the three seeds, both years together. Spread of the full-day d over the 15 large days: 0.033, 0.037, 0.033 K (seeds 0, 1, 2); the mean full-day d is -0.036 to -0.041 K. The root mean square of (subsample d - full-day d) differs from the SD by at most 0.0003 K, so subsamples carry no offset.

- **k = 8 for every seed: minimum 2 500 valid cells per day** (8 x 256 = 2 048, rounded up). The margin is small: at k = 8 the noise is 0.029 to 0.031 K against a spread of 0.033 to 0.037 K.
- Each year alone (contiguous): 2024 k = 4 for every seed (1 500 cells); 2025 k = 8, 8 and 32 (seed 2: noise 0.035 at k = 8 and 0.030 at k = 16 against a spread of 0.029). Random draw, both years: k = 8, 4, 4.
- Days below 2 500 cells: 8 of 15 in 2024 (7 052 of 205 455 cells, 3.4 %) and 4 of 14 in 2025 (5 051 of 297 291, 1.7 %).

**Deviations from the README.** None in the method. The 2024 export is the old run's validation year and 2025 its test year; the re-run validates on 2025 and tests on 2026.

**Caveats.**
- Few large days (6 and 9). The spread is measured on large days only; the small days may differ more among themselves than that.
- A subsample of a clear day is not a cloudy day's remnant: the remnant sits next to cloud, on a day that differs as a whole. The contiguous draw imitates the shape, not that.
- At k = 32 the draw takes up to 78 % of the smallest large day (41 patches), so the noise there is low by construction; at k = 8 it is at most 20 %.
- The patch exports carry no cells, so a patch in both scenes keeps one scene's cells. The masks are the old run's.
- The minimum is set on the same 2024 and 2025 results whose verdicts it changes.
