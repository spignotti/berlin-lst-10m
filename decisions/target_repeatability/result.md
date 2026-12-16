# target_repeatability

**Question.** How well does the Landsat target repeat itself where two scenes of one overpass cover the same cells?

**Data.** 141 days 2017 to 2023 with two scenes over Berlin, 105 with at least 100 cells clear in both.

**Criterion.** None.

**Outcome.** Difference between the two scenes, median over days:

| | median | 95th percentile | mean (north minus south) |
|---|---|---|---|
| Temperature | 0.009 K | 0.134 K | -0.019 K |
| Deviation from the 1 km block mean | 0.014 K | 0.139 K | 0 |

Over all days 2.47 million cells are clear in both scenes, 1.38 million only in the northern and 0.56 million only in the southern one.

**Decision.** The scenes of an overpass are merged into one image: they agree closely, and each has cells the other lacks.

**Limit.** Both scenes come from one measurement. The difference is the noise of processing, not the error against the true surface temperature.
