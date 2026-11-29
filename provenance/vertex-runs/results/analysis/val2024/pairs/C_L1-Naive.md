# Paired scene bootstrap: L1 vs naive_prior_expand

Split: validation; metric: mae_100m (lower_is_better); retained scenes: 27.

Replicated reference: naive_prior_expand is a single-run reference (seed 0, run 4bcaa36f); it is replicated and paired with each L1 seed [0, 1, 2]. Its seed SD is 0 by construction.

## Seed summaries (pooled overall metrics, not the primary estimand)

| arm | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |
| --- | --- | --- | --- | --- | --- |
| L1 | 0.4118 | 0.4064 | 0.4143 | 0.4108 | 0.0040 |
| naive_prior_expand | 1.5380 | 1.5380 | 1.5380 | 1.5380 | 0.0000 |

## Paired scene difference (A - B)

Point estimate: -0.9934; 95% percentile CI [-1.1156, -0.8881] (B=10000, rng_seed=0, unit=scene).

Scenes where L1 is better: 100.0%; ties: 0.0%; scenes where naive_prior_expand is better: 0.0%.

## Per-seed differences (A - B)

- seed 0: -1.1262
- seed 1: -1.1315
- seed 2: -1.1236

Sign consistency: 3/3 same sign (0 tied).

## Dropped scenes

None.

## Sensitivity: overpass as resampling unit (not the frozen rule)

Sensitivity, not the frozen rule: scenes of one platform, path and date (adjacent rows of one overpass) are resampled together as one unit. The frozen rule resamples scenes.

Scene-equal point estimate -0.9934; 95% percentile CI [-1.1135, -0.8666] over 15 overpasses (27 scenes; B=10000, rng_seed=0).
