# holdout_block_size

**Question.** Over what distance are neighbouring 100 m cells of one overpass alike, compared with the blocks the spatial holdout keeps out of training?

**Data.** The Landsat target of the 73 overpasses 2017 to 2023. 66 have at least 20 000 valid cells in Berlin and enter (median 57 900 cells).

**Criterion** (`decisions/README.md`). On the median range of the learning quantity, a cell minus the mean of its 1 km block. Up to 1 600 m: no buffer is needed.

**Outcome.**

| | median range | 95 % interval | overpasses without a range within 10 km |
|---|---|---|---|
| Learning quantity | 500 m | 400 to 500 m | 0 of 66 |
| Temperature (decides nothing) | above 10 km | above 10 km | 60 of 66 |

65 of 66 overpasses have a range of at most 1 600 m; the longest is 5 800 m (2020-08-29). The curve of the learning quantity overshoots the sill by 7 % at 700 m, as expected when block means are removed.

**Decision.** By the criterion no buffer is needed. The criterion cannot set the block size itself: removing the 1 km mean caps the range (a synthetic field with a range of 3 500 m gives 1 300 to 1 500 m for its block residual). The size is set by the author with `fold_geometry`.

**Limits.** The temperature itself has no range within 10 km. Leakage through inputs that are smooth over kilometres is not measured.
