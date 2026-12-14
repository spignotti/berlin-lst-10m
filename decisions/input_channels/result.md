# input_channels

**Question.** Which candidate input channels carry the same information as another one?

**Data actually used.** 201 Landsat scenes of 2017-2023 are in the manifest, 197 have a features/v6 stack (4 do not: two overpass days, 2021-08-16 and 2023-05-03); they fall on 100 overpass days. Image channels: the 20 tiles of decisions/svf_radius (same draw, seed 0) at 10 m, building vintage 2022 for all static channels. Static pairs: pooled, 477,660 pixels finite in all 9 static channels. Other image pairs: median over every 10th scene in date order (20 scenes, 104,824 to 477,374 clear pixels each; clear = all 20 image channels finite). Weather: the 100 days, AOI mean of the bilinear field as the pipeline.
Candidates, all obtained: `building_height_std`, `building_height_max` (recomputed from the raw LoD2 2022 archive with the pipeline's accumulator), `vegetation_height_max` (resampled from the official 1 m raster, veghoehe_2020.zip, with the pipeline's average and max resampling; the stored product is no longer in the bucket), `ssrd_antecedent_72h_mean`, `vpd_scene`, `tp_0_24h`, `tp_24_48h`, `tp_48_72h` (recomputed from the raw ERA5-Land files with the pipeline's definitions). The recomputed vegetation mean equals the stored band on all 512,000 pixels (largest difference 0.0 m).

**Criterion (README).** Of two channels with |Pearson| >= 0.95 only one is kept: the mean before the maximum or the spread, the value at the overpass before the antecedent mean, the sum before its parts. Pairs among the 22 in use are reported; measured Sentinel-2 bands stay as measured, derived channels are decided with the author.

**Outcome: candidates** (Pearson, Spearman in brackets, against the channel the rule names).
| Candidate | Against | r | Verdict |
|---|---|---|---|
| building_height_max | building_height_mean | 0.982 (0.998) | redundant, stays removed |
| vegetation_height_max | vegetation_height_mean | 0.883 (0.942) | not redundant (with canopy_cover_fraction 0.826) |
| building_height_std | building_height_mean | 0.312 (0.607) | not redundant (largest partner: max, 0.44) |
| ssrd_antecedent_72h_mean | ssrd_scene | 0.735 (0.71) | not redundant |
| tp_0_24h / tp_24_48h / tp_48_72h | tp_0_72h | 0.68 / 0.63 / 0.77 (0.69 / 0.83 / 0.82) | not redundant |
| vpd_scene | none named | 0.88 with t2m_scene (0.89) | below 0.95; no rule applies |
Spread: `building_height_max` vs mean is 0.9496 to 0.9981 over the 20 tiles (one tile just below 0.95). No pair involving a weather channel reaches 0.95 (largest: vpd with t2m, 0.88).

**Outcome: the 22 in use** (median over 20 scenes, range in brackets).
| Pair | Pearson | Spearman |
|---|---|---|
| ndvi, ndwi_mcfeeters | -0.969 (-0.978 to -0.959) | -0.984 |
| B02, B03 | 0.968 (0.932 to 0.983) | 0.953 |
| B03, B04 | 0.961 (0.929 to 0.976) | 0.950 |
Just below: B02, B04 0.945 (Spearman 0.959). Spearman at or above 0.95 but Pearson far below: building_height_mean with building_coverage_ratio (0.67 / 0.97; most cells are 0, so the relation is monotone, not linear). No shadow pair is near the threshold (provisional anyway). The full matrices are in `result.json`.

**Decision by the criterion.** `building_height_max` is redundant given `building_height_mean`: the removal stands. The other seven candidates are not redundant with the channel the rule names; this check gives no reason for their removal, and none for putting them back (that is a question for the model, not for a correlation). `vegetation_height_max` is not redundant either (0.88 with the mean, range over tiles 0.60 to 0.92). Among the 22: ndvi and ndwi_mcfeeters (both derived) are above the threshold; B02/B03 and B03/B04 are measured bands and stay as measured. Whether ndvi or ndwi_mcfeeters goes is for the author.

**Deviations.** (1) The vegetation raster (805 MB, gdi.berlin.de, licence dl-de/zero-2.0) is not fetched by the script: it must lie in the cache folder under `veghoehe/`, otherwise the script stops with the address. (2) The two building candidates are recomputed for vintage 2022 only, from the LoD2 archive: against the stored 2022 bands the recomputed mean agrees within 1e-3 m on 99.97 % of 145,333 building pixels, but not everywhere (largest difference 21.8 m; 103 pixels have a stored building and none recomputed), so the stored product is not exactly reproduced. (3) Pairs between static channels and the spectral or shadow channels use the 2022 static layers in all scenes, including 2017 to 2021 ones. (4) Weather uses the pipeline's definitions on the raw hourly files. The pipeline's stored `tp_0_72h` is wrong in scenes on day 1 to 3 of a month: in `data/dynamic/era5.py` the assignment at lines 723-726 drops the previous month's rows (the window has 11 to 59 of 72 hours) and `tp_raw[t - 1]` (line 561) differences the first time step against the last one. Largest effect 1.56 mm of 2.6 mm; r over all scenes 0.9992. Against the stored values 13 scenes differ by more than 0.01 mm: 12 of them in the first three days of a month, one (2020-07-21, 0.015 mm) mid-month and not explained. The other three in-use weather channels match the stored values (largest differences 0.003 K, 0.08 W/m2, 0.0014 m/s). The check uses the raw value. (5) Spearman and Pearson share the same pixels per scene (listwise).

**Caveats.** 20 tiles, 20 scenes, 100 days from one city, April to September. The scene range shown for static pairs is the range over tiles. The two frames of an overpass are separate scenes, so the scene sample can hold both. Weather days are about 100 independent values, so r has an uncertainty of roughly 0.1 near 0.7 and about 0.02 near 0.95; nothing in the weather block is near the threshold. Checked: pooled r for the building pair equals scipy's `pearsonr` and `spearmanr`; one spectral pair by hand in every scene; weather vs stored values. Not checked: the 0.015 mm difference on 2020-07-21. No figure (matplotlib is not installed).

## Supplement: modified water index
Question and criterion as stated in the README supplement: (B03 - B11) / (B03 + B11) replaces the McFeeters index if its median |Pearson| with every other channel in use stays below 0.95. Same 20 tiles, 20 scenes and clear pixels as above (`supplement_mndwi` in `result.json`, own function in `check.py`). "Every other channel" means the image channels; the four weather values are one number per scene and are not part of this comparison. Computed as the pipeline computes its indices (`stack.py`): float32 reflectance already in [0, 1], no scaling or clipping, NaN where the denominator is 0 (none occurred).
Outcome (median Pearson over 20 scenes, range, Spearman): largest with ndvi -0.739 (-0.797 to -0.645; -0.737), B08 -0.492, B02 0.473, canopy_cover_fraction -0.460, B03 0.409. With the McFeeters index: 0.827 (0.781 to 0.869; Spearman 0.792). All below 0.95.
**By the criterion the modified water index takes the place of `ndwi_mcfeeters`.** It correlates -0.74 with ndvi, where McFeeters correlated -0.97, so it carries information the vegetation index does not. The channel count stays 22 if the swap is made; it is not made here. The first result's numbers are unchanged.
