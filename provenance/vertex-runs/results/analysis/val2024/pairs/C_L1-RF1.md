# Paired scene bootstrap: L1 vs random_forest_stage1

Split: validation; metric: mae_100m (lower_is_better); retained scenes: 27.

Replicated reference: random_forest_stage1 is a single-run reference (seed 0, run 021eb70b); it is replicated and paired with each L1 seed [0, 1, 2]. Its seed SD is 0 by construction.

## Seed summaries (pooled overall metrics, not the primary estimand)

| arm | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |
| --- | --- | --- | --- | --- | --- |
| L1 | 0.4118 | 0.4064 | 0.4143 | 0.4108 | 0.0040 |
| random_forest_stage1 | 1.2232 | 1.2232 | 1.2232 | 1.2232 | 0.0000 |

## Paired scene difference (A - B)

Point estimate: -0.7319; 95% percentile CI [-0.8211, -0.6483] (B=10000, rng_seed=0, unit=scene).

Scenes where L1 is better: 100.0%; ties: 0.0%; scenes where random_forest_stage1 is better: 0.0%.

## Per-seed differences (A - B)

- seed 0: -0.8114
- seed 1: -0.8168
- seed 2: -0.8089

Sign consistency: 3/3 same sign (0 tied).

## Dropped scenes

None.

## Sensitivity: overpass as resampling unit (not the frozen rule)

Sensitivity, not the frozen rule: scenes of one platform, path and date (adjacent rows of one overpass) are resampled together as one unit. The frozen rule resamples scenes.

Scene-equal point estimate -0.7319; 95% percentile CI [-0.8333, -0.6292] over 15 overpasses (27 scenes; B=10000, rng_seed=0).
