# fold_geometry

**Question.** What does the block size of the spatial folds mean on the patch positions: how many blocks, how even the five folds, how far held-out cells lie from trained area, and what a buffer of one position around held-out blocks would cost?

**Data.** The 263 patch positions of the old run's patch index (`configs/modeling/spatial_holdout/v1.json`: row, column, training patches per position). Geometry only: no Landsat value, no model error. The positions of the re-run can differ; the count is repeated on them.

**No criterion.** The block size is set by the author. `holdout_block_size` showed that a variogram of the learning quantity cannot decide it. This count shows what each size means.

**Method.** A block is k x k positions (k = 3, 4, 5, 6). Blocks are sorted by their number of training patches (descending) and each goes to the fold with the fewest training patches so far, as in the old five-fold assignment. For each fold: distance from every held-out 100 m cell to the nearest cell of a trained position; a training position counts as "next to a held-out block" if one of its 8 neighbours is held out.

**Outcome.**
| block | blocks | complete | blocks per fold | positions per fold | held-out cells up to 500 m from trained area | 500 to 1 600 m | 1 600 m or more | training positions next to a held-out block, per fold |
|---|---|---|---|---|---|---|---|---|
| 4.8 km | 45 | 14 | 9, 9, 9, 9, 9 | 49, 54, 54, 54, 52 | 30.8 % | 47.6 % | 21.6 % | 32 to 34 % |
| 6.4 km | 27 | 5 | 5, 6, 5, 6, 5 | 63, 51, 50, 54, 45 | 21.5 % | 38.9 % | 39.6 % | 17 to 26 % |
| 8.0 km | 20 | 2 | 4, 4, 4, 4, 4 | 49, 52, 45, 63, 54 | 17.7 % | 32.6 % | 49.7 % | 14 to 25 % |
| 9.6 km | 17 | 1 | 3, 3, 4, 4, 3 | 46, 49, 55, 70, 43 | 17.3 % | 32.4 % | 50.4 % | 12 to 26 % |

Share of held-out cells at 1 600 m or more, per fold: 4.8 km 17 to 25 %, 6.4 km 33 to 48 %, 8.0 km 41 to 59 %.

**Decision (author, 2026-12-12).** Blocks of 6.4 km (4 x 4 positions), no buffer in training; the evaluation reports the error by distance to trained area.

**Not counted.** How evenly the urban structure types fall on the five folds; the block grid has one fixed origin.
