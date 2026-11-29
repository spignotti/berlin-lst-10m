# Spatial holdout cross-validation (cv5, L1 and L4, seed 0)

Split: validation; metric: mae_100m in K, scene-equal. Intervals: 95% percentile, paired scene bootstrap (B=10000, rng_seed=0).

## Folds

| fold | blocks | anchors | train patches | validation patches | evaluated |
| --- | --- | --- | --- | --- | --- |
| cv5-fold0 | 9 | 49 | 1100 | 199 | yes |
| cv5-fold1 | 9 | 54 | 1107 | 201 | yes |
| cv5-fold2 | 9 | 54 | 1100 | 204 | yes |
| cv5-fold3 | 9 | 54 | 1111 | 213 | yes |
| cv5-fold4 | 9 | 52 | 1105 | 230 | yes |

## K and G over the folds (unseen anchors of each fold)

| quantity | folds | mean | min | max |
| --- | --- | --- | --- | --- |
| K = L4 - L1 | 5 | -0.0950 | -0.1162 | -0.0780 |
| G L1 | 5 | 0.4990 | 0.4644 | 0.5277 |
| G L4 | 5 | 0.4261 | 0.4049 | 0.4687 |

## Out of fold

Every validation patch (1047) scored by the fold model that did not train on its anchor.

| quantity | value | scenes |
| --- | --- | --- |
| MAE L1 | 0.9465 [0.8871, 1.0112] | 27 |
| MAE L4 | 0.8530 [0.7989, 0.9175] | 27 |
| K_cv = L4 - L1 | -0.0935 [-0.1115, -0.0753] | 27 |
| G_cv L1 (out of fold - matrix) | 0.4786 [0.4213, 0.5374] | 27 |
| G_cv L4 (out of fold - matrix) | 0.4062 [0.3559, 0.4621] | 27 |

# Fold cv5-fold0

Split: validation; metric: mae_100m in K, scene-equal. Intervals: 95% percentile, paired scene bootstrap (B=10000, rng_seed=0). n = scenes with a patch on the stratum / patches.

### MAE by stratum

| model | seeds | seen | unseen | unseen_interior | unseen_edge |
| --- | --- | --- | --- | --- | --- |
| matrix/L1 | 0 | 0.4611 [0.4228, 0.5024] (n=27/848) | 0.4129 [0.3430, 0.4959] (n=12/199) | 0.4485 [0.3560, 0.5361] (n=10/32) | 0.3963 [0.3229, 0.4868] (n=11/167) |
| matrix/L4 | 0 | 0.4381 [0.3981, 0.4799] (n=27/848) | 0.4000 [0.3395, 0.4718] (n=12/199) | 0.4208 [0.3548, 0.4846] (n=10/32) | 0.3828 [0.3208, 0.4621] (n=11/167) |
| holdout/L1 | 0 | 0.4734 [0.4361, 0.5127] (n=27/848) | 0.9196 [0.8464, 0.9936] (n=12/199) | 0.9285 [0.7907, 1.0610] (n=10/32) | 0.9329 [0.8548, 1.0081] (n=11/167) |
| holdout/L4 | 0 | 0.4487 [0.4046, 0.4965] (n=27/848) | 0.8292 [0.7778, 0.8809] (n=12/199) | 0.8321 [0.7160, 0.9488] (n=10/32) | 0.8378 [0.7822, 0.8910] (n=11/167) |

### Unseen minus seen, same model (scenes with both)

| model | difference | scenes |
| --- | --- | --- |
| matrix/L1 | 0.0176 [-0.0354, 0.0859] | 12 |
| matrix/L4 | 0.0291 [-0.0194, 0.0936] | 12 |
| holdout/L1 | 0.5141 [0.4454, 0.5823] | 12 |
| holdout/L4 | 0.4580 [0.4075, 0.5066] | 12 |

### L4 minus L1, matrix models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0230 [-0.0413, -0.0044] | 27 |
| unseen | -0.0129 [-0.0369, 0.0122] | 12 |
| unseen_interior | -0.0277 [-0.0643, 0.0114] | 10 |
| unseen_edge | -0.0135 [-0.0387, 0.0132] | 11 |

### L4 minus L1, holdout models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0246 [-0.0441, -0.0040] | 27 |
| unseen | -0.0903 [-0.1164, -0.0640] | 12 |
| unseen_interior | -0.0964 [-0.1348, -0.0642] | 10 |
| unseen_edge | -0.0951 [-0.1232, -0.0669] | 11 |

### G: holdout model minus matrix model, unseen anchors

| arm | stratum | G | scenes |
| --- | --- | --- | --- |
| L1 | unseen | 0.5067 [0.4067, 0.6020] | 12 |
| L1 | unseen_interior | 0.4800 [0.3816, 0.5688] | 10 |
| L1 | unseen_edge | 0.5366 [0.4441, 0.6276] | 11 |
| L4 | unseen | 0.4293 [0.3547, 0.4921] | 12 |
| L4 | unseen_interior | 0.4114 [0.3148, 0.5078] | 10 |
| L4 | unseen_edge | 0.4550 [0.3905, 0.5083] | 11 |

### G decomposition (exploratory)

Exploratory, not part of the frozen rule. G_unseen mixes two effects: unseen ground, and 21 % fewer training patches with a refit scaler. G_seen (holdout minus matrix model on the seen anchors, same arm, seed and scene rule) carries only the second, so the difference-in-differences G_unseen - G_seen, over the scenes that have both strata, approximates the unseen-ground part. Limit: the matrix checkpoint was selected on all validation anchors, the holdout checkpoint on the seen anchors only, so G_seen also carries that difference in selection.

| arm | quantity | stratum | difference | scenes |
| --- | --- | --- | --- | --- |
| L1 | G_seen | seen | 0.0123 [0.0055, 0.0192] | 27 |
| L1 | G_unseen, scenes with both | unseen | 0.5067 [0.4067, 0.6020] | 12 |
| L1 | G_seen, scenes with both | seen | 0.0102 [0.0050, 0.0149] | 12 |
| L1 | G_unseen - G_seen | unseen-seen | 0.4965 [0.3972, 0.5907] | 12 |
| L4 | G_seen | seen | 0.0106 [0.0028, 0.0194] | 27 |
| L4 | G_unseen, scenes with both | unseen | 0.4293 [0.3547, 0.4921] | 12 |
| L4 | G_seen, scenes with both | seen | 0.0004 [-0.0043, 0.0056] | 12 |
| L4 | G_unseen - G_seen | unseen-seen | 0.4289 [0.3538, 0.4931] | 12 |

### K: holdout L4 minus holdout L1, unseen anchors

| stratum | K | scenes |
| --- | --- | --- |
| unseen | -0.0903 [-0.1164, -0.0640] | 12 |
| unseen_interior | -0.0964 [-0.1348, -0.0642] | 10 |
| unseen_edge | -0.0951 [-0.1232, -0.0669] | 11 |

### Paired differences A - B, holdout models

Criteria (decision rule of the matrix): a = interval excludes 0, b = same sign in all seeds, c = |difference| >= 2 x the larger seed SD; n/a without seeds 0, 1, 2.

| pairing | family | stratum | difference | scenes | a | b | c |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L4-L1 | K | seen | -0.0246 [-0.0441, -0.0040] | 27 | n/a | n/a | n/a |
| L4-L1 | K | unseen | -0.0903 [-0.1164, -0.0640] | 12 | n/a | n/a | n/a |
| L4-L1 | K | unseen_interior | -0.0964 [-0.1348, -0.0642] | 10 | n/a | n/a | n/a |
| L4-L1 | K | unseen_edge | -0.0951 [-0.1232, -0.0669] | 11 | n/a | n/a | n/a |

### Skipped

- matrix L2-L1 (A): skipped, no export of L2
- matrix L3-L2 (A): skipped, no export of L3, L2
- matrix L4-L3 (A): skipped, no export of L3
- matrix L5-L4 (A): skipped, no export of L5
- matrix LOO-M-L4 (B): skipped, no export of LOO-M
- matrix LOO-S-L4 (B): skipped, no export of LOO-S
- matrix L3-L4 (B): skipped, no export of L3
- matrix NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- matrix NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX
- holdout L2-L1 (A): skipped, no export of L2
- holdout L3-L2 (A): skipped, no export of L3, L2
- holdout L4-L3 (A): skipped, no export of L3
- holdout L5-L4 (A): skipped, no export of L5
- holdout LOO-M-L4 (B): skipped, no export of LOO-M
- holdout LOO-S-L4 (B): skipped, no export of LOO-S
- holdout L3-L4 (B): skipped, no export of L3
- holdout NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- holdout NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX

### Stage-2 trigger

stage 2 (seeds 1 and 2) only if an interval of G or K excludes 0 or |point| >= 0.03 K.

- G_L1: interval excludes 0: True; |point| >= threshold: True
- G_L4: interval excludes 0: True; |point| >= threshold: True
- K: interval excludes 0: True; |point| >= threshold: True

Triggered: True.

# Fold cv5-fold1

Split: validation; metric: mae_100m in K, scene-equal. Intervals: 95% percentile, paired scene bootstrap (B=10000, rng_seed=0). n = scenes with a patch on the stratum / patches.

### MAE by stratum

| model | seeds | seen | unseen | unseen_interior | unseen_edge |
| --- | --- | --- | --- | --- | --- |
| matrix/L1 | 0 | 0.4640 [0.4226, 0.5077] (n=27/846) | 0.4496 [0.4130, 0.4859] (n=14/201) | 0.4158 [0.3570, 0.4753] (n=10/37) | 0.4490 [0.4079, 0.4885] (n=14/164) |
| matrix/L4 | 0 | 0.4451 [0.4028, 0.4879] (n=27/846) | 0.4168 [0.3857, 0.4488] (n=14/201) | 0.3829 [0.3303, 0.4396] (n=10/37) | 0.4172 [0.3851, 0.4504] (n=14/164) |
| holdout/L1 | 0 | 0.4703 [0.4312, 0.5101] (n=27/846) | 0.9140 [0.8480, 0.9792] (n=14/201) | 0.9230 [0.8157, 1.0227] (n=10/37) | 0.9049 [0.8377, 0.9731] (n=14/164) |
| holdout/L4 | 0 | 0.4593 [0.4150, 0.5037] (n=27/846) | 0.8218 [0.7619, 0.8781] (n=14/201) | 0.8511 [0.7498, 0.9410] (n=10/37) | 0.8097 [0.7495, 0.8676] (n=14/164) |

### Unseen minus seen, same model (scenes with both)

| model | difference | scenes |
| --- | --- | --- |
| matrix/L1 | 0.0371 [0.0085, 0.0631] | 14 |
| matrix/L4 | 0.0191 [-0.0149, 0.0490] | 14 |
| holdout/L1 | 0.4895 [0.4304, 0.5415] | 14 |
| holdout/L4 | 0.4123 [0.3454, 0.4678] | 14 |

### L4 minus L1, matrix models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0188 [-0.0377, 0.0001] | 27 |
| unseen | -0.0328 [-0.0470, -0.0197] | 14 |
| unseen_interior | -0.0328 [-0.0503, -0.0184] | 10 |
| unseen_edge | -0.0318 [-0.0481, -0.0164] | 14 |

### L4 minus L1, holdout models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0111 [-0.0332, 0.0114] | 27 |
| unseen | -0.0923 [-0.1220, -0.0651] | 14 |
| unseen_interior | -0.0719 [-0.0906, -0.0503] | 10 |
| unseen_edge | -0.0952 [-0.1261, -0.0659] | 14 |

### G: holdout model minus matrix model, unseen anchors

| arm | stratum | G | scenes |
| --- | --- | --- | --- |
| L1 | unseen | 0.4644 [0.4101, 0.5157] | 14 |
| L1 | unseen_interior | 0.5073 [0.4352, 0.5783] | 10 |
| L1 | unseen_edge | 0.4559 [0.3998, 0.5087] | 14 |
| L4 | unseen | 0.4049 [0.3610, 0.4434] | 14 |
| L4 | unseen_interior | 0.4682 [0.3993, 0.5326] | 10 |
| L4 | unseen_edge | 0.3924 [0.3482, 0.4316] | 14 |

### G decomposition (exploratory)

Exploratory, not part of the frozen rule. G_unseen mixes two effects: unseen ground, and 21 % fewer training patches with a refit scaler. G_seen (holdout minus matrix model on the seen anchors, same arm, seed and scene rule) carries only the second, so the difference-in-differences G_unseen - G_seen, over the scenes that have both strata, approximates the unseen-ground part. Limit: the matrix checkpoint was selected on all validation anchors, the holdout checkpoint on the seen anchors only, so G_seen also carries that difference in selection.

| arm | quantity | stratum | difference | scenes |
| --- | --- | --- | --- | --- |
| L1 | G_seen | seen | 0.0064 [-0.0073, 0.0181] | 27 |
| L1 | G_unseen, scenes with both | unseen | 0.4644 [0.4101, 0.5157] | 14 |
| L1 | G_seen, scenes with both | seen | 0.0120 [0.0043, 0.0222] | 14 |
| L1 | G_unseen - G_seen | unseen-seen | 0.4524 [0.4028, 0.4983] | 14 |
| L4 | G_seen | seen | 0.0141 [0.0074, 0.0212] | 27 |
| L4 | G_unseen, scenes with both | unseen | 0.4049 [0.3610, 0.4434] | 14 |
| L4 | G_seen, scenes with both | seen | 0.0118 [0.0043, 0.0205] | 14 |
| L4 | G_unseen - G_seen | unseen-seen | 0.3932 [0.3473, 0.4348] | 14 |

### K: holdout L4 minus holdout L1, unseen anchors

| stratum | K | scenes |
| --- | --- | --- |
| unseen | -0.0923 [-0.1220, -0.0651] | 14 |
| unseen_interior | -0.0719 [-0.0906, -0.0503] | 10 |
| unseen_edge | -0.0952 [-0.1261, -0.0659] | 14 |

### Paired differences A - B, holdout models

Criteria (decision rule of the matrix): a = interval excludes 0, b = same sign in all seeds, c = |difference| >= 2 x the larger seed SD; n/a without seeds 0, 1, 2.

| pairing | family | stratum | difference | scenes | a | b | c |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L4-L1 | K | seen | -0.0111 [-0.0332, 0.0114] | 27 | n/a | n/a | n/a |
| L4-L1 | K | unseen | -0.0923 [-0.1220, -0.0651] | 14 | n/a | n/a | n/a |
| L4-L1 | K | unseen_interior | -0.0719 [-0.0906, -0.0503] | 10 | n/a | n/a | n/a |
| L4-L1 | K | unseen_edge | -0.0952 [-0.1261, -0.0659] | 14 | n/a | n/a | n/a |

### Skipped

- matrix L2-L1 (A): skipped, no export of L2
- matrix L3-L2 (A): skipped, no export of L3, L2
- matrix L4-L3 (A): skipped, no export of L3
- matrix L5-L4 (A): skipped, no export of L5
- matrix LOO-M-L4 (B): skipped, no export of LOO-M
- matrix LOO-S-L4 (B): skipped, no export of LOO-S
- matrix L3-L4 (B): skipped, no export of L3
- matrix NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- matrix NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX
- holdout L2-L1 (A): skipped, no export of L2
- holdout L3-L2 (A): skipped, no export of L3, L2
- holdout L4-L3 (A): skipped, no export of L3
- holdout L5-L4 (A): skipped, no export of L5
- holdout LOO-M-L4 (B): skipped, no export of LOO-M
- holdout LOO-S-L4 (B): skipped, no export of LOO-S
- holdout L3-L4 (B): skipped, no export of L3
- holdout NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- holdout NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX

### Stage-2 trigger

stage 2 (seeds 1 and 2) only if an interval of G or K excludes 0 or |point| >= 0.03 K.

- G_L1: interval excludes 0: True; |point| >= threshold: True
- G_L4: interval excludes 0: True; |point| >= threshold: True
- K: interval excludes 0: True; |point| >= threshold: True

Triggered: True.

# Fold cv5-fold2

Split: validation; metric: mae_100m in K, scene-equal. Intervals: 95% percentile, paired scene bootstrap (B=10000, rng_seed=0). n = scenes with a patch on the stratum / patches.

### MAE by stratum

| model | seeds | seen | unseen | unseen_interior | unseen_edge |
| --- | --- | --- | --- | --- | --- |
| matrix/L1 | 0 | 0.4405 [0.4111, 0.4709] (n=26/843) | 0.5079 [0.4152, 0.6195] (n=16/204) | 0.4792 [0.3827, 0.5885] (n=9/31) | 0.4797 [0.3902, 0.5965] (n=15/173) |
| matrix/L4 | 0 | 0.4209 [0.3836, 0.4575] (n=26/843) | 0.4889 [0.4019, 0.6031] (n=16/204) | 0.4241 [0.3617, 0.4858] (n=9/31) | 0.4779 [0.3881, 0.6008] (n=15/173) |
| holdout/L1 | 0 | 0.4462 [0.4163, 0.4760] (n=26/843) | 1.0356 [0.9223, 1.1645] (n=16/204) | 1.0056 [0.8815, 1.1547] (n=9/31) | 1.0402 [0.9179, 1.1750] (n=15/173) |
| holdout/L4 | 0 | 0.4346 [0.3986, 0.4724] (n=26/843) | 0.9576 [0.8408, 1.0991] (n=16/204) | 0.9466 [0.8466, 1.0617] (n=9/31) | 0.9506 [0.8208, 1.1012] (n=15/173) |

### Unseen minus seen, same model (scenes with both)

| model | difference | scenes |
| --- | --- | --- |
| matrix/L1 | 0.0941 [0.0209, 0.1970] | 15 |
| matrix/L4 | 0.0833 [0.0089, 0.2100] | 15 |
| holdout/L1 | 0.5893 [0.4852, 0.7178] | 15 |
| holdout/L4 | 0.5144 [0.3922, 0.6645] | 15 |

### L4 minus L1, matrix models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0196 [-0.0441, 0.0074] | 26 |
| unseen | -0.0190 [-0.0554, 0.0129] | 16 |
| unseen_interior | -0.0552 [-0.1119, -0.0107] | 9 |
| unseen_edge | -0.0019 [-0.0289, 0.0228] | 15 |

### L4 minus L1, holdout models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0116 [-0.0285, 0.0078] | 26 |
| unseen | -0.0780 [-0.1116, -0.0465] | 16 |
| unseen_interior | -0.0590 [-0.1025, -0.0178] | 9 |
| unseen_edge | -0.0896 [-0.1222, -0.0577] | 15 |

### G: holdout model minus matrix model, unseen anchors

| arm | stratum | G | scenes |
| --- | --- | --- | --- |
| L1 | unseen | 0.5277 [0.4309, 0.6189] | 16 |
| L1 | unseen_interior | 0.5264 [0.3592, 0.6847] | 9 |
| L1 | unseen_edge | 0.5604 [0.4785, 0.6413] | 15 |
| L4 | unseen | 0.4687 [0.3823, 0.5545] | 16 |
| L4 | unseen_interior | 0.5226 [0.4318, 0.6187] | 9 |
| L4 | unseen_edge | 0.4727 [0.3784, 0.5642] | 15 |

### G decomposition (exploratory)

Exploratory, not part of the frozen rule. G_unseen mixes two effects: unseen ground, and 21 % fewer training patches with a refit scaler. G_seen (holdout minus matrix model on the seen anchors, same arm, seed and scene rule) carries only the second, so the difference-in-differences G_unseen - G_seen, over the scenes that have both strata, approximates the unseen-ground part. Limit: the matrix checkpoint was selected on all validation anchors, the holdout checkpoint on the seen anchors only, so G_seen also carries that difference in selection.

| arm | quantity | stratum | difference | scenes |
| --- | --- | --- | --- | --- |
| L1 | G_seen | seen | 0.0057 [-0.0071, 0.0195] | 26 |
| L1 | G_unseen, scenes with both | unseen | 0.5044 [0.4107, 0.5901] | 15 |
| L1 | G_seen, scenes with both | seen | 0.0091 [-0.0100, 0.0305] | 15 |
| L1 | G_unseen - G_seen | unseen-seen | 0.4953 [0.4018, 0.5839] | 15 |
| L4 | G_seen | seen | 0.0138 [0.0033, 0.0252] | 26 |
| L4 | G_unseen, scenes with both | unseen | 0.4439 [0.3622, 0.5197] | 15 |
| L4 | G_seen, scenes with both | seen | 0.0127 [-0.0001, 0.0282] | 15 |
| L4 | G_unseen - G_seen | unseen-seen | 0.4312 [0.3453, 0.5109] | 15 |

### K: holdout L4 minus holdout L1, unseen anchors

| stratum | K | scenes |
| --- | --- | --- |
| unseen | -0.0780 [-0.1116, -0.0465] | 16 |
| unseen_interior | -0.0590 [-0.1025, -0.0178] | 9 |
| unseen_edge | -0.0896 [-0.1222, -0.0577] | 15 |

### Paired differences A - B, holdout models

Criteria (decision rule of the matrix): a = interval excludes 0, b = same sign in all seeds, c = |difference| >= 2 x the larger seed SD; n/a without seeds 0, 1, 2.

| pairing | family | stratum | difference | scenes | a | b | c |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L4-L1 | K | seen | -0.0116 [-0.0285, 0.0078] | 26 | n/a | n/a | n/a |
| L4-L1 | K | unseen | -0.0780 [-0.1116, -0.0465] | 16 | n/a | n/a | n/a |
| L4-L1 | K | unseen_interior | -0.0590 [-0.1025, -0.0178] | 9 | n/a | n/a | n/a |
| L4-L1 | K | unseen_edge | -0.0896 [-0.1222, -0.0577] | 15 | n/a | n/a | n/a |

### Skipped

- matrix L2-L1 (A): skipped, no export of L2
- matrix L3-L2 (A): skipped, no export of L3, L2
- matrix L4-L3 (A): skipped, no export of L3
- matrix L5-L4 (A): skipped, no export of L5
- matrix LOO-M-L4 (B): skipped, no export of LOO-M
- matrix LOO-S-L4 (B): skipped, no export of LOO-S
- matrix L3-L4 (B): skipped, no export of L3
- matrix NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- matrix NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX
- holdout L2-L1 (A): skipped, no export of L2
- holdout L3-L2 (A): skipped, no export of L3, L2
- holdout L4-L3 (A): skipped, no export of L3
- holdout L5-L4 (A): skipped, no export of L5
- holdout LOO-M-L4 (B): skipped, no export of LOO-M
- holdout LOO-S-L4 (B): skipped, no export of LOO-S
- holdout L3-L4 (B): skipped, no export of L3
- holdout NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- holdout NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX

### Stage-2 trigger

stage 2 (seeds 1 and 2) only if an interval of G or K excludes 0 or |point| >= 0.03 K.

- G_L1: interval excludes 0: True; |point| >= threshold: True
- G_L4: interval excludes 0: True; |point| >= threshold: True
- K: interval excludes 0: True; |point| >= threshold: True

Triggered: True.

# Fold cv5-fold3

Split: validation; metric: mae_100m in K, scene-equal. Intervals: 95% percentile, paired scene bootstrap (B=10000, rng_seed=0). n = scenes with a patch on the stratum / patches.

### MAE by stratum

| model | seeds | seen | unseen | unseen_interior | unseen_edge |
| --- | --- | --- | --- | --- | --- |
| matrix/L1 | 0 | 0.4679 [0.4262, 0.5138] (n=27/834) | 0.4559 [0.3964, 0.5149] (n=17/213) | 0.3934 [0.3401, 0.4526] (n=9/33) | 0.4598 [0.3977, 0.5217] (n=17/180) |
| matrix/L4 | 0 | 0.4438 [0.4040, 0.4851] (n=27/834) | 0.4233 [0.3704, 0.4770] (n=17/213) | 0.3676 [0.3134, 0.4238] (n=9/33) | 0.4236 [0.3705, 0.4772] (n=17/180) |
| holdout/L1 | 0 | 0.4832 [0.4360, 0.5355] (n=27/834) | 0.9581 [0.8577, 1.0628] (n=17/213) | 1.0181 [0.9283, 1.1143] (n=9/33) | 0.9501 [0.8494, 1.0547] (n=17/180) |
| holdout/L4 | 0 | 0.4500 [0.4113, 0.4899] (n=27/834) | 0.8419 [0.7607, 0.9241] (n=17/213) | 0.8800 [0.7969, 0.9656] (n=9/33) | 0.8360 [0.7549, 0.9185] (n=17/180) |

### Unseen minus seen, same model (scenes with both)

| model | difference | scenes |
| --- | --- | --- |
| matrix/L1 | 0.0236 [-0.0250, 0.0733] | 17 |
| matrix/L4 | 0.0254 [-0.0068, 0.0586] | 17 |
| holdout/L1 | 0.5097 [0.3879, 0.6176] | 17 |
| holdout/L4 | 0.4421 [0.3583, 0.5215] | 17 |

### L4 minus L1, matrix models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0241 [-0.0474, -0.0023] | 27 |
| unseen | -0.0326 [-0.0479, -0.0175] | 17 |
| unseen_interior | -0.0258 [-0.0675, 0.0255] | 9 |
| unseen_edge | -0.0362 [-0.0556, -0.0172] | 17 |

### L4 minus L1, holdout models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0332 [-0.0615, -0.0078] | 27 |
| unseen | -0.1162 [-0.1498, -0.0839] | 17 |
| unseen_interior | -0.1381 [-0.1765, -0.0958] | 9 |
| unseen_edge | -0.1140 [-0.1477, -0.0815] | 17 |

### G: holdout model minus matrix model, unseen anchors

| arm | stratum | G | scenes |
| --- | --- | --- | --- |
| L1 | unseen | 0.5022 [0.4165, 0.5829] | 17 |
| L1 | unseen_interior | 0.6247 [0.5622, 0.6878] | 9 |
| L1 | unseen_edge | 0.4902 [0.4013, 0.5739] | 17 |
| L4 | unseen | 0.4186 [0.3560, 0.4785] | 17 |
| L4 | unseen_interior | 0.5124 [0.4448, 0.5728] | 9 |
| L4 | unseen_edge | 0.4124 [0.3493, 0.4728] | 17 |

### G decomposition (exploratory)

Exploratory, not part of the frozen rule. G_unseen mixes two effects: unseen ground, and 21 % fewer training patches with a refit scaler. G_seen (holdout minus matrix model on the seen anchors, same arm, seed and scene rule) carries only the second, so the difference-in-differences G_unseen - G_seen, over the scenes that have both strata, approximates the unseen-ground part. Limit: the matrix checkpoint was selected on all validation anchors, the holdout checkpoint on the seen anchors only, so G_seen also carries that difference in selection.

| arm | quantity | stratum | difference | scenes |
| --- | --- | --- | --- | --- |
| L1 | G_seen | seen | 0.0154 [0.0022, 0.0293] | 27 |
| L1 | G_unseen, scenes with both | unseen | 0.5022 [0.4165, 0.5829] | 17 |
| L1 | G_seen, scenes with both | seen | 0.0160 [0.0068, 0.0249] | 17 |
| L1 | G_unseen - G_seen | unseen-seen | 0.4861 [0.3954, 0.5688] | 17 |
| L4 | G_seen | seen | 0.0062 [-0.0047, 0.0167] | 27 |
| L4 | G_unseen, scenes with both | unseen | 0.4186 [0.3560, 0.4785] | 17 |
| L4 | G_seen, scenes with both | seen | 0.0018 [-0.0084, 0.0124] | 17 |
| L4 | G_unseen - G_seen | unseen-seen | 0.4168 [0.3463, 0.4850] | 17 |

### K: holdout L4 minus holdout L1, unseen anchors

| stratum | K | scenes |
| --- | --- | --- |
| unseen | -0.1162 [-0.1498, -0.0839] | 17 |
| unseen_interior | -0.1381 [-0.1765, -0.0958] | 9 |
| unseen_edge | -0.1140 [-0.1477, -0.0815] | 17 |

### Paired differences A - B, holdout models

Criteria (decision rule of the matrix): a = interval excludes 0, b = same sign in all seeds, c = |difference| >= 2 x the larger seed SD; n/a without seeds 0, 1, 2.

| pairing | family | stratum | difference | scenes | a | b | c |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L4-L1 | K | seen | -0.0332 [-0.0615, -0.0078] | 27 | n/a | n/a | n/a |
| L4-L1 | K | unseen | -0.1162 [-0.1498, -0.0839] | 17 | n/a | n/a | n/a |
| L4-L1 | K | unseen_interior | -0.1381 [-0.1765, -0.0958] | 9 | n/a | n/a | n/a |
| L4-L1 | K | unseen_edge | -0.1140 [-0.1477, -0.0815] | 17 | n/a | n/a | n/a |

### Skipped

- matrix L2-L1 (A): skipped, no export of L2
- matrix L3-L2 (A): skipped, no export of L3, L2
- matrix L4-L3 (A): skipped, no export of L3
- matrix L5-L4 (A): skipped, no export of L5
- matrix LOO-M-L4 (B): skipped, no export of LOO-M
- matrix LOO-S-L4 (B): skipped, no export of LOO-S
- matrix L3-L4 (B): skipped, no export of L3
- matrix NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- matrix NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX
- holdout L2-L1 (A): skipped, no export of L2
- holdout L3-L2 (A): skipped, no export of L3, L2
- holdout L4-L3 (A): skipped, no export of L3
- holdout L5-L4 (A): skipped, no export of L5
- holdout LOO-M-L4 (B): skipped, no export of LOO-M
- holdout LOO-S-L4 (B): skipped, no export of LOO-S
- holdout L3-L4 (B): skipped, no export of L3
- holdout NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- holdout NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX

### Stage-2 trigger

stage 2 (seeds 1 and 2) only if an interval of G or K excludes 0 or |point| >= 0.03 K.

- G_L1: interval excludes 0: True; |point| >= threshold: True
- G_L4: interval excludes 0: True; |point| >= threshold: True
- K: interval excludes 0: True; |point| >= threshold: True

Triggered: True.

# Fold cv5-fold4

Split: validation; metric: mae_100m in K, scene-equal. Intervals: 95% percentile, paired scene bootstrap (B=10000, rng_seed=0). n = scenes with a patch on the stratum / patches.

### MAE by stratum

| model | seeds | seen | unseen | unseen_interior | unseen_edge |
| --- | --- | --- | --- | --- | --- |
| matrix/L1 | 0 | 0.5206 [0.4585, 0.5920] (n=25/817) | 0.4011 [0.3701, 0.4305] (n=22/230) | 0.3095 [0.2680, 0.3556] (n=8/27) | 0.4028 [0.3720, 0.4319] (n=22/203) |
| matrix/L4 | 0 | 0.4980 [0.4356, 0.5733] (n=25/817) | 0.3877 [0.3472, 0.4307] (n=22/230) | 0.2839 [0.2565, 0.3109] (n=8/27) | 0.3897 [0.3493, 0.4326] (n=22/203) |
| holdout/L1 | 0 | 0.5240 [0.4617, 0.5958] (n=25/817) | 0.8951 [0.8444, 0.9438] (n=22/230) | 0.7336 [0.6592, 0.8176] (n=8/27) | 0.9041 [0.8512, 0.9546] (n=22/203) |
| holdout/L4 | 0 | 0.4991 [0.4398, 0.5680] (n=25/817) | 0.7968 [0.7567, 0.8358] (n=22/230) | 0.6728 [0.6080, 0.7446] (n=8/27) | 0.8048 [0.7626, 0.8474] (n=22/203) |

### Unseen minus seen, same model (scenes with both)

| model | difference | scenes |
| --- | --- | --- |
| matrix/L1 | -0.1210 [-0.1941, -0.0632] | 20 |
| matrix/L4 | -0.1078 [-0.2064, -0.0420] | 20 |
| holdout/L1 | 0.3650 [0.2815, 0.4490] | 20 |
| holdout/L4 | 0.2950 [0.2014, 0.3794] | 20 |

### L4 minus L1, matrix models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0226 [-0.0386, -0.0069] | 25 |
| unseen | -0.0134 [-0.0421, 0.0177] | 22 |
| unseen_interior | -0.0256 [-0.0522, -0.0030] | 8 |
| unseen_edge | -0.0131 [-0.0417, 0.0179] | 22 |

### L4 minus L1, holdout models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0249 [-0.0402, -0.0098] | 25 |
| unseen | -0.0983 [-0.1229, -0.0748] | 22 |
| unseen_interior | -0.0608 [-0.0935, -0.0211] | 8 |
| unseen_edge | -0.0994 [-0.1240, -0.0758] | 22 |

### G: holdout model minus matrix model, unseen anchors

| arm | stratum | G | scenes |
| --- | --- | --- | --- |
| L1 | unseen | 0.4940 [0.4480, 0.5406] | 22 |
| L1 | unseen_interior | 0.4241 [0.3865, 0.4698] | 8 |
| L1 | unseen_edge | 0.5013 [0.4523, 0.5514] | 22 |
| L4 | unseen | 0.4091 [0.3582, 0.4622] | 22 |
| L4 | unseen_interior | 0.3889 [0.3406, 0.4430] | 8 |
| L4 | unseen_edge | 0.4151 [0.3613, 0.4719] | 22 |

### G decomposition (exploratory)

Exploratory, not part of the frozen rule. G_unseen mixes two effects: unseen ground, and 21 % fewer training patches with a refit scaler. G_seen (holdout minus matrix model on the seen anchors, same arm, seed and scene rule) carries only the second, so the difference-in-differences G_unseen - G_seen, over the scenes that have both strata, approximates the unseen-ground part. Limit: the matrix checkpoint was selected on all validation anchors, the holdout checkpoint on the seen anchors only, so G_seen also carries that difference in selection.

| arm | quantity | stratum | difference | scenes |
| --- | --- | --- | --- | --- |
| L1 | G_seen | seen | 0.0034 [-0.0051, 0.0125] | 25 |
| L1 | G_unseen, scenes with both | unseen | 0.4890 [0.4437, 0.5350] | 20 |
| L1 | G_seen, scenes with both | seen | 0.0030 [-0.0059, 0.0121] | 20 |
| L1 | G_unseen - G_seen | unseen-seen | 0.4861 [0.4396, 0.5334] | 20 |
| L4 | G_seen | seen | 0.0011 [-0.0080, 0.0096] | 25 |
| L4 | G_unseen, scenes with both | unseen | 0.4047 [0.3543, 0.4576] | 20 |
| L4 | G_seen, scenes with both | seen | 0.0018 [-0.0095, 0.0124] | 20 |
| L4 | G_unseen - G_seen | unseen-seen | 0.4029 [0.3514, 0.4556] | 20 |

### K: holdout L4 minus holdout L1, unseen anchors

| stratum | K | scenes |
| --- | --- | --- |
| unseen | -0.0983 [-0.1229, -0.0748] | 22 |
| unseen_interior | -0.0608 [-0.0935, -0.0211] | 8 |
| unseen_edge | -0.0994 [-0.1240, -0.0758] | 22 |

### Paired differences A - B, holdout models

Criteria (decision rule of the matrix): a = interval excludes 0, b = same sign in all seeds, c = |difference| >= 2 x the larger seed SD; n/a without seeds 0, 1, 2.

| pairing | family | stratum | difference | scenes | a | b | c |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L4-L1 | K | seen | -0.0249 [-0.0402, -0.0098] | 25 | n/a | n/a | n/a |
| L4-L1 | K | unseen | -0.0983 [-0.1229, -0.0748] | 22 | n/a | n/a | n/a |
| L4-L1 | K | unseen_interior | -0.0608 [-0.0935, -0.0211] | 8 | n/a | n/a | n/a |
| L4-L1 | K | unseen_edge | -0.0994 [-0.1240, -0.0758] | 22 | n/a | n/a | n/a |

### Skipped

- matrix L2-L1 (A): skipped, no export of L2
- matrix L3-L2 (A): skipped, no export of L3, L2
- matrix L4-L3 (A): skipped, no export of L3
- matrix L5-L4 (A): skipped, no export of L5
- matrix LOO-M-L4 (B): skipped, no export of LOO-M
- matrix LOO-S-L4 (B): skipped, no export of LOO-S
- matrix L3-L4 (B): skipped, no export of L3
- matrix NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- matrix NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX
- holdout L2-L1 (A): skipped, no export of L2
- holdout L3-L2 (A): skipped, no export of L3, L2
- holdout L4-L3 (A): skipped, no export of L3
- holdout L5-L4 (A): skipped, no export of L5
- holdout LOO-M-L4 (B): skipped, no export of LOO-M
- holdout LOO-S-L4 (B): skipped, no export of LOO-S
- holdout L3-L4 (B): skipped, no export of L3
- holdout NO-NDVI-NDWI-L4 (B): skipped, no export of NO-NDVI-NDWI
- holdout NO-RED-NIR-IDX-L4 (B): skipped, no export of NO-RED-NIR-IDX

### Stage-2 trigger

stage 2 (seeds 1 and 2) only if an interval of G or K excludes 0 or |point| >= 0.03 K.

- G_L1: interval excludes 0: True; |point| >= threshold: True
- G_L4: interval excludes 0: True; |point| >= threshold: True
- K: interval excludes 0: True; |point| >= threshold: True

Triggered: True.
