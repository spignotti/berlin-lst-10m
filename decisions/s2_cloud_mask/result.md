# s2_cloud_mask

**Question.** Does the Sentinel-2 scene classification (SCL) leave cloud or cloud shadow in pixels it calls clear, how far around its mask, and does the projected shadow (one cloud base height of 1 000 m) do its job?

**Data.** Planetary Computer, collection `sentinel-2-l2a`, items of the 93 mosaics paired with Landsat 2017-2023 (manifest v4; 2017: 11, 2018: 15, 2019: 13, 2020: 13, 2021: 7, 2022: 15, 2023: 19). Two (2021-08-14, 2023-05-03) have more than 0.5 % of Berlin without a valid donor (the pipeline's coverage gate, the same two as in `pairing_time_gap`): 91 scenes used (11, 15, 13, 13, 6, 15, 18). Mostly 5 tiles per mosaic. B04, B08 at 60 m (648 x 784 pixels, 245 340 inside Berlin), SCL at 20 m. M = classes 0, 1, 3, 8, 9, 10, 11; it covers a median 16 % of Berlin per scene, more than half in 27 scenes.

**Criteria (fixed before the run).** Part 1: buffer = smallest multiple of 100 m from whose bin on, and for the following 500 m (bin k to k + 5, as in `landsat_cloud_mask`), the median over scenes of red is at most +0.0043 and of near infrared at least -0.011. Part 2: projection is dropped if, with that buffer, the darkening stays below 0.011. The wording allows two readings (median over scenes; every scene); both are reported below, neither is called the decision.

**Part 1 (41 scenes with M and a far field).** Median anomaly, 95 % interval over scenes:

| bin start | 0 m | 100 m | 200 m | 300 m | 500 m |
|---|---|---|---|---|---|
| red | 0.0022 (0.0010 to 0.0050) | 0.0012 (0.0001 to 0.0027) | 0.0008 (0.0000 to 0.0022) | 0.0007 (0.0000 to 0.0019) | 0.0005 (-0.0001 to 0.0014) |
| near infrared | 0.0041 (0.0009 to 0.0060) | 0.0036 (0.0007 to 0.0049) | 0.0026 (0.0008 to 0.0048) | 0.0025 (0.0001 to 0.0040) | 0.0017 (0.0000 to 0.0029) |

Both stay inside the limits from the first bin: **buffer 0 m** (bootstrap over scenes: 0 to 100 m; with absolute values also 0). Near M the pixels are slightly brighter, not darker. Share of the pixels M leaves clear that a buffer would remove (all 91 scenes): 100 m 10 %, 200 m 22 %, 300 m 29 %, 400 m 38 %, 500 m 45 %, 600 m 50 %, 700 m 55 %, 800 m 58 %, 900 m 61 %, 1 000 m 64 %.

**Part 2 (18 scenes).** 61 scenes have at least 1 % cloud and 20 % clear; 43 of them are dropped because they have no far field. The floor of 500 pixels at 3 km or more from M is my choice (the README fixes only the 3 km); it probably removes the scenes with large cloud fields. In 16 of 18 scenes the strongest darkening is below the limit (noise; the heights found there mean nothing). Two scenes show a real shadow, both at 2 000 m: 0.017 (2018-05-22) and 0.066 (2022-09-03). Heights of all 18: 250 m 2, 1 000 m 1, 2 000 m 4, 3 000 m 2, 4 000 m 2, 6 000 m 7 (10th/90th percentile 775 and 6 000 m). Per fixed height with the buffer applied the median darkening is -0.002 to -0.0065.
Two readings of the criterion, side by side (limit 0.011):
- Median over scenes of each scene's strongest darkening, buffer applied: -0.0001, below the limit. Consequence: projection dropped, buffer replaces it.
- Every scene, every height: maximum 0.066, above the limit (2 of 18 scenes). Consequence: projection kept for 1 000 to 6 000 m on top of the buffer.
A buffer of 100 to 1 000 m would not catch the two shadow scenes (the shadow lies about 1.3 km from the cloud).

**Present rule (M plus the mask shifted by 1 000 m).** Removes a median 1.5 % (at most 11 %) of the pixels M leaves clear. Under it the median anomaly is -0.0036 (brighter than the far field, so it mostly removes clear pixels); one scene of 18 is darker than the limit (0.0129). Own height within 500 m of 1 000 m: 1 of 18 scenes (6 %), 0 of the 2 shadow scenes. Left after the rule, bin 0 to 500 m: red 0.0016 to 0.0005, near infrared 0.0039 to 0.0015, the same as with M alone.

**Direction.** Illustration, not a test (scene and height chosen for the strongest darkening): scene 2018-05-22, sun azimuth 163 deg clockwise from north, zenith 33 deg, 6 % cloud, 2 000 m: darkening 0.0165 for the mask shifted away from the sun, 0.0043 to 0.0074 in the seven other directions (0.0064 toward the sun). Test at a fixed height for all 18 scenes: away is darker than toward in 11 to 14 of 18 scenes per height (9 expected without direction), median difference +0.001 to +0.004. The pipeline's function is used as is.

**Deviations.**
- 60 m values are 3 x 3 means of GDAL's 20 m overview of the 10 m bands, close to but not equal to the means of the 10 m pixels. Against exact means (T33UUU, 10 x 10 km, one scene) the median error in near infrared is 0.0062 (95th percentile 0.020). Tiles in UTM 32 (T32UQD, first donor over most of Berlin) are put on the grid by nearest neighbour: against T33UUU, same acquisition, median difference 0.0115 near infrared, 0.0034 red. Same mapping in every scene, so mostly cancelled in anomalies.
- Donor at 60 m = first tile in id order with all nine 20 m pixels non-zero; the pipeline decides at 10 m. Cloud dilation of the pipeline is not used by `_s2_flag` and not applied.
- Sun angles: item properties, weighted by donor pixels; up to 3.4 deg azimuth and 0.6 deg zenith away from the pipeline's NOAA formula.
- My choices: at least 5 clear observations per year, far field at least 500 pixels at 3 km or more, at least 30 pixels per bin and 10 scenes per bin. Distance from pixel centre to nearest M centre (the first bin holds only 60 and 85 m). Limits read with sign (cloud lifts red, shadow darkens near infrared).

**Caveats.** The mosaics are the clearest scenes near Landsat overpasses, not all acquisitions; 50 of 91 have no usable far field or no M. Clouds outside the grid are unseen. Residual cloud can sit in a pixel's year median. SCL class 3 is in M, so only shadow the SCL misses shows. Checks: distance equals a KD-tree search, year medians equal a loop, the first-bin median equals a brute-force one, reflectance medians show no step at baseline 04.00 (red 0.060 to 0.067, near infrared 0.233 to 0.264 per year), clearest scene NDVI 1st/50th/99th percentile -0.28 / 0.58 / 0.91. No figure (matplotlib not installed). Status: geprüft, except cloud heights (too few shadow scenes) and the zone 32 mapping beyond the one overlap test.

## Supplement: corridor of possible shadow

**Setup (README, fixed before the run).** 61 scenes (at least 1 % cloud, 20 % clear), all with a reference. Corridor = cloud mask shifted away from the sun for 250 to 6 000 m in steps of 250 m. Reference = median near-infrared anomaly of the clear pixels outside it. Missed shadow = clear pixels in the corridor at least 0.05 below the reference.

**Missed shadow under M alone** (share of the clear pixels of Berlin): median 1.6 %, maximum 50 %; above 0.5 % in 47 of 61 scenes, so M alone does not stay by the 0.5 % rule. The two known shadow scenes: 1.9 % (2018-05-22) and 6.3 % (2022-09-03). False alarm rate (same darkness test outside the corridor): median 0.8 %, maximum 6.5 %. Applying the rate outside to the pixels inside, about 41 % of the missed shadow (summed over scenes) is expected without any shadow.

| rule | cost median | cost maximum | missed shadow removed | water in what it removes |
|---|---|---|---|---|
| (a) M alone | 0 | 0 | 0 % | none removed |
| (b) M + corridor | 35.7 % | 99.4 % | 100 % | 3.4 % |
| (c) corridor below 0.15 | 2.7 % | 24.4 % | 34 % | 34.1 % |
| (d) corridor 0.05 below reference | 1.6 % | 50.1 % | 100 % | 4.1 % |

**Outcome by the criterion** (at least 80 % of the missed shadow removed, median cost at most 5 %): (b) removes all but costs 36 %; (c) removes only 34 % and a third of it is water; (d) passes. Rule (d) replaces M alone.
**Doubts.** (d) removes 100 % of the missed shadow by construction, since it is the definition of it; the criterion tests only the cost. Median cost 1.6 % is mostly what chance darkness would give anyway (0.7 %). In 5 scenes the corridor covers more than 90 % of the clear pixels, so the reference rests on few pixels; the maximum cost of 50 % (2018-07-08, corridor 99 %) is such a scene. Water is my definition (year median near infrared below 0.05, no water layer); the water share of all clear pixels is 4.1 % (median), so (d) takes water in proportion and (c) does not. Missed shadow is judged against images only in `figure.png` (see below).

**Figure** (`figure.png`, made with `uv run --with matplotlib`): for 2022-09-03, 2018-05-22 and 2018-07-08 the near infrared, its anomaly (blue darker, red brighter), M with cloud, corridor outline and sun arrow, and the pixels rule (d) removes. In 2022-09-03 the red pixels lie in a band on the cloud-free side of the cloud field, away from the sun, where dark patches show in the near infrared; in 2018-05-22 only some do, the rest sit on forest, lakes and river banks; in 2018-07-08 (71 % cloud, corridor 99 %) they fill the dark bands between cloud streets, and the reference rests on few pixels.
