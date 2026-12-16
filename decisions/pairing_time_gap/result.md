# pairing_time_gap

**Question.** Does the time between the Landsat and the Sentinel-2 image matter within a few days, and should the nearest or the clearest image win?

**Data.** 64 Sentinel-2 images paired with the overpasses 2017 to 2023. 45 pairs of the same year lie at most 16 days apart, 44 have at least 5 000 common clear cells.

**Criterion** (`decisions/README.md`). NDVI difference = a + b x days; a gap of g days is harmless if b x g < a.

**Outcome.**

| | a | b per day |
|---|---|---|
| NDVI | 0.030 (0.006 to 0.055) | -0.0004 (-0.0029 to 0.0026) |
| Red | 0.008 | -0.0002 |
| Near infrared | 0.018 | -0.0002 |

No growth with time is visible: 1 to 5 days are harmless, and in 97 % of the bootstrap draws at least 3 days are. Of the 142 paired scenes 77 have their partner within 1 day, 127 within 2, all within 3.

**Decision.** The limit stays at 3 days and the clearest image wins over the nearest.

**Limits.** Few pairs and a wide interval for b. Only images the pairing chose are compared, and only 3 pairs lie within 3 days, so a is an extrapolation.
