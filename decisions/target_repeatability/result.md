# target_repeatability

**Question.** Berlin lies in the overlap of two frames (WRS-2 rows 023 and 024) of the same overpass, so the same measurement exists twice, processed independently. How well does the 100 m Landsat target repeat itself?

**Data.** Raw Landsat 8/9 ST_B10 and QA_PIXEL (30 m, Planetary Computer) of the 160 overpass days May to September 2017 to 2023 with both frames over Berlin (80 on path 192, 80 on path 193; 320 frames). 116 days have at least 100 cells clear in both frames and enter the medians.

**Criterion.** None. The numbers measure what processing alone (resampling, tiling) adds to the target: a floor for its noise, with sensor and retrieval error on top. They are also the reason to merge the two frames into one image.

**Method.** Both frames as exact area means of the 30 m pixels on the 100 m grid (no overviews). Clear in a frame: no pixel with fill, dilated cloud, cirrus, cloud, shadow or snow in the cell, none within 300 m, and 150 to 400 K. Compared on cells clear in both; the block deviation is the cell minus the mean of the cells clear in both in its 1 km block (at least 50 cells).

**Outcome** (median over days of the per-day numbers; north minus south).
| | median abs. | 95th pct abs. | mean signed |
|---|---|---|---|
| Temperature | 0.012 K | 0.209 K | -0.027 K |
| Deviation from the 1 km block mean | 0.021 K | 0.175 K | 0.000 K (by construction) |

Cells inside Berlin per day (median over days): clear in both 15 964, only in the northern frame 1 862, only in the southern 837. Over all 160 days: 2.42 million, 1.42 million, 0.58 million. A typical day has 27 000 cells clear in both on the whole grid.

**Decision.** None by criterion. The two frames agree to about 0.01 to 0.02 K in the typical cell and to about 0.2 K in the 95th percentile, so no model can be asked for less than that, and both frames can be merged into one image per overpass (each frame alone misses cells the other has: 1.4 million only in the northern, 0.6 million only in the southern, against 2.4 million in both).

**Why the frames overlap so widely.** From the STAC footprints (median over days): the two frames are 163 km apart along the track but each extends 196 km along it, so they overlap by 33 km; the 39 km north-south extent of the Berlin grid reaches into that band, and about 47 % of the grid (43 % on path 192, 48 % on path 193) lies inside both footprints.

**Check by hand.** One day (LC08 path 193, 2017-05-01), 1.0 million overlapping 30 m pixels: only 25 % of the digital numbers are identical, the median difference is 1 digital number (0.003 K). The area-mean difference on that day is 0.004 K (median).

**Deviations and choices.** Days with fewer than 100 cells clear in both are left out of the medians (README gives no floor). The STAC search uses the selection step's bounding box and months, platforms Landsat 8 and 9 only, and includes days the selection step rejected. "Inside Berlin": at least half of the cell inside the AOI mask.

**Caveats.** The two frames come from the same sensor pass: the difference measures resampling and processing, not the error against the true surface temperature. The 300 m buffer and the fill bit remove the frame edges, so cells near the frame border are not compared.
