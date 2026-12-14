# scene_min_clear

**Question.** Does the rule "at least 5 % of Berlin clear" ever remove a scene that would have yielded training patches?

**Data.** Raw Landsat QA_PIXEL (30 m, Planetary Computer; bit layout read from the STAC item) of the 195 overpasses 2017 to 2023 that the selection step rejected before pairing: 112 for "insufficient_clear_fraction", 83 earlier for "insufficient_aoi_overlap" (footprint below 5 % of Berlin). Control: the 201 paired scenes. Patch lattice: 16 x 16 cells (1.6 km) at fixed positions on the canonical grid, eligible from 244 of 256 cells. Only the Landsat side of the eligibility (pipeline flag 0) is judged; Sentinel-2 is not.

**Criterion** (`decisions/README.md`). No rejected scene with a patch: the rule is a pure cost filter and becomes "at least one eligible patch". Otherwise numbers are reported and the rule is dropped for the patch rule.

**Outcome.**
- Rule "insufficient_clear_fraction" (112 scenes): 16 have at least one eligible patch (220 patches); 14 of them have patches inside the city (109 patches; 1 to 35 per scene). 13 of the 14 are clear far above 5 %: true clear share of Berlin 6 to 38 % (day mosaic). One (LC08_L2SP_192024_20220625) has 4.3 % and 3 patches.
- Of the 92 rejected scenes whose day is truly below 5 % clear, 3 have patches (1 inside the city).
- Earlier "insufficient_aoi_overlap" gate (83 scenes): 34 have patches (431), none inside the city; they lie in the bounding box outside the boundary.
- Control: of 201 paired scenes, 178 have a Landsat-side patch (169 inside the city).

**Why the rule rejects scenes that are clear (finding in `src/blst/data/select/anchors.py`, line 401).** `qa = qa_ds["qa_pixel"].values[0]` follows `select_time_slice`, which has already dropped the time dimension. `values[0]` is therefore the first grid row, the northernmost one: a 1-D array that `aoi & l8_clear` broadcasts over the whole area. The gate measures the clear state of the northern edge, not the clear share of Berlin. Numerical evidence on the 201 paired scenes: computed this way the clear share matches the stored `aoi_clear_frac` within 0.02 for 185 scenes (median difference 0.002); computed correctly (2-D day mosaic) it matches for 41. All 112 rejected scenes are below 5 % in the first-row version; only 92 are truly below 5 %.

**Decision by the criterion.** Some rejected scenes have eligible patches, so the 5 % rule is dropped in favour of the patch rule. This holds with and without the clear-share error above.

**Deviations and choices.** The day mosaic takes the first overpass that has a non-fill pixel (the odc fusion order was not checked). "Inside the city": at least half of the cells at least half inside the AOI mask. Eligibility ignores the Sentinel-2 side, so patches that exist here may fail there; the count is an upper bound. The ST range check is left out (no ST read).

**Caveats.** The first-row reading rests on code reading plus the numerical match; 16 paired scenes differ by more than 0.02, cause not traced. Nothing was tried with Sentinel-2 data. No `figure.png`.
