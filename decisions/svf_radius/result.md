# svf_radius

**Question.** What search radius does the sky view factor need?

**Data.** 20 random tiles of 1.6 km inside Berlin, 512 000 pixels, buildings of 2022.

**Criterion** (`decisions/README.md`). The smallest of 50, 100 and 200 m that agrees with the doubled radius at a correlation of at least 0.99 and a median difference of at most 0.02.

**Outcome.**

| | correlation | median difference | tiles that pass |
|---|---|---|---|
| 50 against 100 m | 0.9957 | 0.0044 | 19 of 20 |
| 100 against 200 m | 0.9983 | 0.0019 | 20 of 20 |
| 200 against 400 m | 0.9996 | 0.0004 | 20 of 20 |

**Decision (author).** 100 m. The criterion is met by 50 m on the pooled pixels, but only 100 m passes on every tile.

**Limit.** The check shows that the radius suffices, not that the sky view factor is right.
