# precipitation_window

**Question.** Over how many hours before the overpass should precipitation be summed?

**Data.** 142 Landsat scenes 2017 to 2023, 140 with at least 5 000 clear cells, on 72 days.

**Criterion** (`decisions/README.md`). The window with the highest R² if the 95 % interval of its lead over the second best excludes zero, otherwise 48 h.

**Outcome.** R², each year predicted from the others (95 % interval over scenes):

| no precipitation | 12 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|
| 0.631 (0.502 to 0.720) | 0.619 | 0.619 | 0.613 | 0.625 |

Best 72 h, second 12 h: lead 0.006 (-0.018 to 0.030), which includes zero.

**Decision.** 48 h by the fallback of the criterion. This is a convention, not a finding: no window beats the model without precipitation, and 48 h is the lowest of the four.

**Limits.** 72 days in seven years, few of them with rain: 35 of 140 scenes have at least 1 mm in 48 h. The two scenes of a day are not independent; over whole days the interval is wider (-0.027 to 0.042).
