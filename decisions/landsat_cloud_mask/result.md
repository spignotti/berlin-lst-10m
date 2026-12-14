# landsat_cloud_mask

**Question.** How far from a detected cloud is the Landsat surface temperature still depressed, and how many 100 m cells does the documented cloud mask remove that the previous mask kept?

**Data.** 201 paired Landsat 8/9 scenes 2017 to 2023 (22, 30, 26, 26, 14, 35, 48 per year), raw ST_B10 and QA_PIXEL at 30 m from the Planetary Computer. Scale 0.00341802, offset 149, nodata 0 and the QA bit layout were read from the STAC item metadata. The replica of the pipeline flag matches the stored 100 m flag of all 201 scenes in every cell.

**Criterion** (fixed before the run, `decisions/README.md`). The buffer is the smallest multiple of 100 m at which the median anomaly, and that of the following 500 m, is below 10 % of its first-bin (0 to 100 m) value. If the first bin is below 0.2 K: no buffer beyond the mask.

**Outcome.**
- First-bin anomaly: -1.91 K (95 % CI -2.16 to -1.78; 197 scenes). Threshold 0.19 K.
- Median anomaly (K) by distance bin: 0 m -1.91, 100 -1.53, 200 -1.19, 300 -0.92, 400 -0.78, 500 -0.62, 600 -0.52, 700 -0.45, 800 -0.38, 1000 -0.38, 1500 -0.32, 1800 -0.26, 1900 -0.19, 2000 -0.11, 2500 -0.08, 3000 +0.03. The CI first includes 0 at 1800 m.
- The curve first stays below 0.19 K in magnitude from the 2000 m bin on. **Buffer by the criterion: 2000 m.** (Pooled over cells instead of per scene: 2300 m.)
- Cloud-free cells removed by a buffer, pooled (median scene): 100 m 2.0 % (3.0 %), 200 m 7.5 % (11 %), 500 m 20.7 % (33 %), 1000 m 35.3 %, 2000 m 53.7 %.
- Mask comparison. Of the cell-scenes that pass the previous mask without dilation (14.50 million), 238 676 (1.65 %, scene median 1.70 %) carry the dilated-cloud bit in at least one 30 m pixel; none carries the cloud bit. With the pipeline's 2-cell (200 m) dilation, 12.56 million pass and 96 of them (0.001 %) carry the bit. The documented bits keep 310 827 cell-scenes that the previous mask flagged (medium confidence cloud, snow).

**Decision by the criterion.** The 200 m buffer is too small: the anomaly 200 m out is still -1.2 K, 62 % of the first bin. The criterion asks for 2000 m, at the price of over half of the cloud-free cells.

**Supplement, added after the first result (before its own run; paragraph in `decisions/README.md`).** The model learns the deviation of a cell from the mean of the cloud-free cells of its 1 km block (10 x 10 cells, at least 50 cloud-free cells), not the temperature. The same analysis, same bins and thresholds, no scene median; the first result above is unchanged.
- First-bin anomaly -0.53 K (CI -0.57 to -0.48); threshold 0.053 K. **Buffer by the same criterion: 900 m** (pooled over cells: 800 m). From 300 m on the median anomaly is within +0.01 to +0.08 K, with a positive overshoot at 400 to 800 m: near clouds the block mean is itself pulled down, so the residual turns slightly positive.

| Median anomaly (K), bin starting at | 100 m | 200 m | 300 m | 500 m | 1000 m |
|---|---|---|---|---|---|
| First result (temperature) | -1.53 | -1.19 | -0.92 | -0.62 | -0.37 |
| Supplement (block residual) | -0.26 | -0.06 | +0.01 | +0.06 | +0.05 |

| Share of cells removed by a buffer of | 200 m | 300 m | 500 m | 1000 m |
|---|---|---|---|---|
| First result | 7.5 % | 12.3 % | 20.7 % | 35.3 % |
| Supplement (cells with a block residual) | 4.7 % | 8.7 % | 16.9 % | 32.2 % |
Which of the two governs the buffer is for the author to decide (README).

**Deviations and choices not in the README.**
- Distance is measured from the 30 m pixel that contains the cell centre to the nearest cloud pixel centre (up to about 20 m off). A scene counts in a bin with at least 10 cells, a bin needs 20 scenes, bins run to 4 km.
- Scene median: over all cloud-free valid cells of the scene. Cloud-free: no cloud or fill pixel among the 30 m pixels that overlap the cell.
- Temperature: exact area-weighted mean of the 30 m pixels. The stored pipeline target differs from it (see `landsat_area_mean`), by 0.09 K in the median.
- No `figure.png`: matplotlib is not installed and no dependency may be added. The curve with its interval is in `result.json` (`bins_m`, `median_anomaly_K`, `ci95_lo_K`, `ci95_hi_K`).

**Caveats.**
- The reference distance is 2 km, so the criterion cannot return a buffer that is not tied to it: the anomaly is by construction near 0 from 2 km on. The anomaly sits at -0.3 K from 1 to 1.8 km. That part is not a local cloud effect with certainty: cloudy days are cooler as a whole and the scene median moves with them.
- Cells near clouds are not a random sample of the city; the cell's own mean removes only its fixed offset. Only the temperature side is judged.
