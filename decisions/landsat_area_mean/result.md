# landsat_area_mean

**Question.** How much does the 100 m Landsat target depend on how the 30 m pixels are brought to 100 m? (The area mean is chosen by reasoning; this only reports the size of the choice.)

**Data.** 200 of the 201 paired Landsat 8/9 scenes 2017 to 2023 (raw ST_B10 at 30 m, Planetary Computer; one scene has no training-valid cell). 12.5 million training-valid 100 m cells (pipeline flag 0 and stored temperature 150 to 400 K), median 55 510 per scene. Kelvin = DN x 0.00341802 + 149, nodata 0 (read from the STAC item).

**Criterion.** None; sizes are reported. Per scene the median and the 95th percentile of the absolute difference to the area mean, then the median over scenes.

**Outcome** (K; scene median / scene 95th percentile, median over 200 scenes; range of the scene medians in brackets).
| Alternative to the area mean | median | 95th pct | largest cell |
|---|---|---|---|
| Nearest 30 m pixel (contains the cell centre) | 0.144 (0.067 to 0.184) | 0.617 | 14.1 |
| Temperature of the mean radiance, mean of T^4 | 0.0009 (0.0002 to 0.0018) | 0.0077 | 0.58 |

The nearest value is on average 0.003 K below the area mean (no bias); the radiance mean is 0.0009 K above it.

**Decision.** There is no criterion. The aggregation matters for nearest neighbour (0.14 K typical, 0.6 K in 5 % of the cells, up to 14 K in single cells) and not for the radiance mean (below 0.01 K). The area mean stays; a mean of T^4 would change the target by under 0.01 K.

**Controls.**
- GDAL's own average resampling of the same 30 m pixels agrees with the area mean computed here to 9e-6 K (median), 3e-5 K at most (all 200 scenes).
- The pipeline's stored 100 m target differs from the exact area mean by 0.093 K (scene median; 0.041 to 0.152) and 0.400 K (95th percentile), up to 4.0 K in one cell. The stored flag is reproduced exactly (see `landsat_cloud_mask`).

**Deviations and findings.**
- The stored target is not the mean of the 30 m pixels (`overview_check` in `check.py`, every 20th scene in date order, 10 scenes, 753 218 cells). Stored target against the exact 30 m area mean: median 0.096 K, 95th percentile 0.44 K, largest 3.6 K. Stored target against GDAL's average over the 60 m overview of the cloud-optimised file: median 0.0009 K, 95th percentile 0.0016 K, largest 0.0017 K. The pipeline reads the 100 m grid straight from that file and GDAL warps from the overview, so the target is a mean of 2 x 2 means, slightly smoother than the area mean. This is a pipeline property, not a result of this check.
- 18 803 training-valid cells (0.15 %) at the footprint edge have no valid 30 m pixel; they are left out of the comparison.
- The docstring of `landsat_target.py` says every 100 m cell centre lies on a 30 m pixel centre. That holds for every third cell (offsets 0.50, 0.83, 0.17 pixel); "nearest" picks the pixel that contains the centre.

**Caveats.** Differences are those of the thermal band as delivered (30 m, resampled by USGS from 100 m TIRS pixels); real temperature structure below 100 m is smoother than the grid suggests. Only cells that pass the flag are compared. No `figure.png` (not needed).
