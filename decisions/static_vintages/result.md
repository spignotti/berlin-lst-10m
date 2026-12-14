# static_vintages

**Question.** How large is the error of using a static layer for a year it was not made for? (Rule under test, chosen by reasoning: latest vintage not after the scene; else the earliest.)

**Data actually used.** The static bands of the stored feature rasters (10 m, EPSG:25833), one scene per vintage: imperviousness 2016 (scene 2017-05-26) against 2021 (scene 2021-05-05); buildings 2017 (scene 2017-05-26) against 2024 (scene 2024-05-13). Layers are identical in every scene of a vintage (all bands identical for two 2017 scenes; imperviousness identical for a 2020 and a 2021 scene). 100 m cells with at least 95 % of their pixels in Berlin: 88,215. The source rasters are not in the bucket.

**Criterion.** Report the share of 100 m cells changing by more than 10 percentage points (building height: 3 m) and the mean absolute change. No pass/fail threshold.

**Outcome.**
| Layer | cells | share over limit | mean abs. change |
|---|---|---|---|
| Imperviousness 2016 to 2021 | 88,215 | 4.0 % (over 10 pp) | 2.25 pp (mean +0.43 pp) |
| Building coverage 2017 to 2024 | 83,906 | 1.8 % (over 10 pp) | 0.75 pp |
| Building height 2017 to 2024, all cells | 83,906 | 4.9 % (over 3 m) | 0.80 m |
| Building height, cells with buildings in both | 56,331 | 6.0 % (over 3 m) | 1.02 m |
Same imperviousness comparison on 10 m pixels: 9.2 % over 10 pp (aggregation to 100 m lowers it to less than half). Where building coverage changed by at most 2 pp, imperviousness still changes by more than 10 pp in 2.8 % of cells. City means: imperviousness 34.6 to 35.0 %, building coverage 11.7 to 12.1 %.

**Vintages that exist.** Buildings 2017, 2021, 2022, 2024 (building surface model, combined surface model, building horizon and sky view factor follow them). Imperviousness 2016, 2021. Vegetation height 2020 only (vegetation surface model and vegetation horizon follow it). Terrain 2021 only. Used per scene year (from the feature provenance): 2017 to 2019 buildings 2017, imperviousness 2016; 2020 buildings 2017, imperviousness 2021; 2021 buildings 2021; 2022 and 2023 buildings 2022; imperviousness 2021 from 2020 on.

**Decision.** The data do not change the rule; they give the size of the limit: with layers 4 to 7 years out of date, 2 to 6 % of 100 m cells are off by more than the limit, the average cell by about 2 pp or 1 m.

**Imperviousness method.** Both vintages are Umweltatlas class rasters (2.5 m) converted with the same rules in the pipeline (codes 101 and 103 from a 2021 street layer, a 2024 block map and a water mask, code 110 as 100). So those cells do not change by construction, and a method change between the two editions would show up as city change. Whether the two editions themselves differ in classification was not verified.

**Deviations.** (1) Layers read from feature rasters, not from the source rasters. (2) The 2024 vintage comes from the feature raster of a 2024 scene; only static bands were read, no scene data. (3) Cells with a gap in the building source in either vintage (4,309) are left out of the building rows. (4) The pipeline gives scenes of 2020 the imperviousness 2021, which lies after the scene; the rule above would give 2016.

**Caveats.** The 2017 buildings are the 2021 LoD2 buildings that already stood in the LoD1-2017 stock, with 2021 heights: the 2017 to 2024 change is stock change plus 2021 to 2024 height revisions, not a measured 2017 city. Building height is the area-weighted mean height of the building area. No figure (matplotlib is not installed).
