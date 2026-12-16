# fold_geometry

**Question.** What does the block size of the spatial folds mean on the patch positions: how many blocks, how even the five folds, how far held-out cells lie from trained area, how many training positions touch a held-out block?

**Data.** 285 of the 696 patch positions carry at least one patch. Geometry only, no temperature and no model error.

**Criterion.** None; the author sets the size.

**Outcome.**

| block | blocks (complete) | positions per fold | held-out cells up to 500 m from trained area | 500 to 1 600 m | 1 600 m or more | training positions next to a held-out block, per fold |
|---|---|---|---|---|---|---|
| 4.8 km | 45 (14) | 52 to 62 | 29.5 % | 47.4 % | 23.1 % | 28 to 38 % |
| 6.4 km | 28 (5) | 53 to 62 | 23.0 % | 39.8 % | 37.2 % | 17 to 25 % |
| 8.0 km | 21 (1) | 47 to 66 | 20.5 % | 35.7 % | 43.9 % | 15 to 26 % |
| 9.6 km | 17 (1) | 49 to 68 | 15.9 % | 30.8 % | 53.4 % | 11 to 19 % |

**Decision (author).** Blocks of 6.4 km (4 x 4 positions), no buffer in training; the evaluation reports the error by distance to trained area.

**Limit.** The block grid has one fixed origin.
