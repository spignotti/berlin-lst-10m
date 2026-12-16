# weather_scalars

**Question.** Do the vapour pressure deficit at the overpass and the mean radiation of the 72 h before it explain how strongly the thermal pattern of Berlin shows on a day, beyond air temperature, radiation, wind and precipitation of 48 h?

**Data.** 142 Landsat scenes 2017 to 2023, 140 with at least 5 000 clear cells, on 72 days. ERA5-Land as Berlin mean.

**Criterion** (`decisions/README.md`). A value joins if the 95 % interval (over days) of the gain in R² over the four values excludes zero and the gain is at least 0.02.

**Outcome.** R², each year predicted from the others (95 % interval over days):

| model | R² | gain over the four values |
|---|---|---|
| four values | 0.613 (0.408 to 0.740) | |
| + vapour pressure deficit | 0.568 (0.344 to 0.708) | -0.044 (-0.081 to -0.019) |
| + mean radiation of 72 h | 0.719 (0.537 to 0.833) | +0.106 (-0.006 to +0.241) |
| + both | 0.699 (0.514 to 0.815) | +0.086 (-0.023 to +0.219) |

**Decision.** Both stay out; the weather group keeps its four values. The vapour pressure deficit makes the prediction worse: it is mostly air temperature (r = 0.88). The mean radiation of 72 h misses the criterion narrowly: its gain is large, but its interval includes zero.

**Limits.** The decision on the radiation is close. The first run, on 93 days of the earlier selection, gave nearly the same gain (+0.120) with an interval that excluded zero (+0.040 to +0.217). With 72 days in seven years the check cannot show that the value is useless, only that its use is not shown.
