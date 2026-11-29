# Spatial error analysis, validation: L4 minus L1

Exploratory family: not part of the pre-declared comparison families A-C. Intervals are unadjusted 95 % percentile intervals; no verdict is derived from them.

Runs: `v6m-070b33c-l1-seed0-ep40-cos`, `v6m-070b33c-l1-seed1-ep40-cos`, `v6m-070b33c-l1-seed2-ep40-cos`, `v6m-070b33c-l4-seed0-ep40-cos`, `v6m-070b33c-l4-seed1-ep40-cos`, `v6m-070b33c-l4-seed2-ep40-cos`.

## Pooled against scene-equal

| estimator | MAE A | MAE B | A - B | 95 % | % of B |
| --- | --- | --- | --- | --- | --- |
| scene-equal | 0.448 | 0.465 | -0.018 | [-0.035, +0.000] | -3.8 |
| cell-pooled | 0.377 | 0.411 | -0.033 | [-0.059, -0.005] | -8.1 |

A = L4, B = L1. Both intervals resample scenes (percentile).

Gap (pooled minus scene-equal): -0.0158 K. L4 is better in 70% of 27 scenes.

Sensitivity, not the frozen rule: scenes of one platform, path and date (adjacent rows of one overpass) are resampled together as one unit. The frozen rule resamples scenes.

| estimator | units | A - B | 95 % |
| --- | --- | --- | --- |
| scene-equal | 15 | -0.018 | [-0.040, +0.008] |
| cell-pooled | 15 | -0.033 | [-0.064, +0.001] |

| season | scenes | cell share | scene-equal A - B | pooled A - B | gap part |
| --- | --- | --- | --- | --- | --- |
| JJA | 19 | 0.61 | -0.023 | -0.047 | -0.0127 |
| MAM | 5 | 0.33 | -0.007 | -0.011 | -0.0025 |
| SON | 3 | 0.05 | +0.000 | -0.010 | -0.0006 |

Correlation of the scene difference with scene properties:

| property | n | Pearson | Spearman |
| --- | --- | --- | --- |
| n_cells | 27 | -0.21 | -0.03 |
| mae_b | 27 | -0.19 | -0.20 |
| scene_mean_lst_k | 27 | -0.48 | -0.52 |
| scene_std_lst_k | 27 | +0.14 | +0.02 |

| scene | date | season | patches | cells | cell share | MAE A | MAE B | A - B | gap part | scene mean LST (K) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LC09_L2SP_193023_20240512_02_T1 | 2024-05-12 | MAM | 102 | 25902 | 0.097 | 0.329 | 0.314 | +0.015 | +0.0009 | 300.45 |
| LC08_L2SP_192023_20240513_02_T1 | 2024-05-13 | MAM | 134 | 34105 | 0.128 | 0.293 | 0.317 | -0.025 | -0.0023 | 304.38 |
| LC08_L2SP_192024_20240513_02_T1 | 2024-05-13 | MAM | 106 | 26831 | 0.101 | 0.309 | 0.329 | -0.020 | -0.0013 | 304.20 |
| LC08_L2SP_193023_20240520_02_T1 | 2024-05-20 | MAM | 4 | 1012 | 0.004 | 0.469 | 0.464 | +0.005 | -0.0002 | 302.16 |
| LC08_L2SP_193024_20240520_02_T1 | 2024-05-20 | MAM | 4 | 1013 | 0.004 | 0.494 | 0.502 | -0.008 | +0.0003 | 302.02 |
| LC09_L2SP_192023_20240606_02_T1 | 2024-06-06 | JJA | 2 | 499 | 0.002 | 0.539 | 0.564 | -0.025 | +0.0009 | 301.47 |
| LC09_L2SP_192024_20240606_02_T1 | 2024-06-06 | JJA | 1 | 254 | 0.001 | 0.405 | 0.414 | -0.009 | +0.0003 | 301.30 |
| LC09_L2SP_193023_20240629_02_T1 | 2024-06-29 | JJA | 228 | 58095 | 0.219 | 0.453 | 0.535 | -0.081 | -0.0148 | 307.98 |
| LC09_L2SP_193024_20240629_02_T1 | 2024-06-29 | JJA | 117 | 29802 | 0.112 | 0.417 | 0.496 | -0.080 | -0.0060 | 307.50 |
| LC08_L2SP_193023_20240707_02_T1 | 2024-07-07 | JJA | 2 | 492 | 0.002 | 0.597 | 0.512 | +0.085 | -0.0030 | 297.81 |
| LC08_L2SP_193024_20240707_02_T1 | 2024-07-07 | JJA | 2 | 492 | 0.002 | 0.608 | 0.515 | +0.093 | -0.0033 | 296.99 |
| LC09_L2SP_192023_20240708_02_T1 | 2024-07-08 | JJA | 2 | 512 | 0.002 | 0.508 | 0.502 | +0.006 | -0.0002 | 307.45 |
| LC09_L2SP_192024_20240708_02_T1 | 2024-07-08 | JJA | 4 | 1023 | 0.004 | 0.484 | 0.485 | -0.001 | +0.0000 | 307.06 |
| LC09_L2SP_193023_20240715_02_T1 | 2024-07-15 | JJA | 4 | 1003 | 0.004 | 0.480 | 0.527 | -0.047 | +0.0016 | 307.78 |
| LC09_L2SP_193024_20240715_02_T1 | 2024-07-15 | JJA | 3 | 751 | 0.003 | 0.497 | 0.527 | -0.030 | +0.0010 | 308.28 |
| LC08_L2SP_193023_20240723_02_T1 | 2024-07-23 | JJA | 172 | 43695 | 0.164 | 0.389 | 0.389 | -0.001 | -0.0001 | 307.05 |
| LC08_L2SP_193024_20240723_02_T1 | 2024-07-23 | JJA | 23 | 5785 | 0.022 | 0.363 | 0.359 | +0.004 | -0.0001 | 306.79 |
| LC09_L2SP_192023_20240724_02_T1 | 2024-07-24 | JJA | 2 | 511 | 0.002 | 0.563 | 0.680 | -0.117 | +0.0041 | 301.60 |
| LC09_L2SP_192024_20240724_02_T1 | 2024-07-24 | JJA | 6 | 1514 | 0.006 | 0.397 | 0.477 | -0.081 | +0.0025 | 301.47 |
| LC08_L2SP_192023_20240801_02_T1 | 2024-08-01 | JJA | 1 | 246 | 0.001 | 0.294 | 0.377 | -0.083 | +0.0030 | 308.95 |
| LC08_L2SP_192024_20240801_02_T1 | 2024-08-01 | JJA | 2 | 493 | 0.002 | 0.323 | 0.364 | -0.041 | +0.0014 | 308.97 |
| LC09_L2SP_193023_20240816_02_T1 | 2024-08-16 | JJA | 13 | 3272 | 0.012 | 0.440 | 0.405 | +0.035 | -0.0009 | 306.44 |
| LC08_L2SP_193023_20240824_02_T1 | 2024-08-24 | JJA | 57 | 14354 | 0.054 | 0.299 | 0.334 | -0.035 | -0.0006 | 307.46 |
| LC08_L2SP_193024_20240824_02_T1 | 2024-08-24 | JJA | 2 | 496 | 0.002 | 0.738 | 0.773 | -0.035 | +0.0012 | 306.10 |
| LC09_L2SP_193023_20240901_02_T1 | 2024-09-01 | SON | 49 | 12417 | 0.047 | 0.347 | 0.360 | -0.014 | -0.0001 | 300.02 |
| LC09_L2SP_193024_20240901_02_T1 | 2024-09-01 | SON | 1 | 248 | 0.001 | 0.546 | 0.562 | -0.016 | +0.0006 | 299.64 |
| LC08_L2SP_192023_20240902_02_T1 | 2024-09-02 | SON | 4 | 1015 | 0.004 | 0.508 | 0.478 | +0.031 | -0.0010 | 300.66 |

## Single-run reference pair: random_forest_stage4 minus random_forest_stage1

| estimator | MAE A | MAE B | A - B | 95 % | % of B |
| --- | --- | --- | --- | --- | --- |
| scene-equal | 1.117 | 1.197 | -0.080 | [-0.147, -0.022] | -6.7 |
| cell-pooled | 1.167 | 1.223 | -0.056 | [-0.100, -0.020] | -4.6 |

A = random_forest_stage4, B = random_forest_stage1. Both intervals resample scenes (percentile).

single run per arm: no seed spread exists, the interval covers scenes only. random_forest_stage4 is better in 78% of 27 scenes.

## Scene bias and centred residuals

| arm | bias | abs. bias | SD of bias | MAE | centred MAE | RMSE | centred RMSE | bias share of pooled MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | -0.020 | 0.047 | 0.062 | 0.465 | 0.462 | 0.632 | 0.628 | 0.00 |
| L4 | -0.030 | 0.049 | 0.065 | 0.448 | 0.445 | 0.603 | 0.599 | 0.00 |

Scene-equal means in K over the scenes; seeds are averaged first.

## Stadtstruktur groups (proposal B), exploratory

Vintage 2024. 265830 of 265832 evaluated cells carry a group; assigned area share 0.86.

| arm | group | role | scenes | eff. cells | MAE | bias | centred bias | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | agriculture | comparison | 13 | 10210 | 0.750 | +0.061 | +0.049 | 1.000 |
| L1 | allotment | comparison | 11 | 11529 | 0.331 | +0.017 | +0.024 | 0.440 |
| L1 | commercial_industrial | comparison | 17 | 19746 | 0.553 | -0.030 | -0.013 | 0.734 |
| L1 | core_area | boundary | 6 | 1193 | 0.370 | -0.043 | -0.030 | 0.478 |
| L1 | dense_closed_block | comparison | 14 | 16778 | 0.390 | -0.066 | -0.036 | 0.505 |
| L1 | fallow | comparison | 13 | 5929 | 0.455 | +0.047 | +0.056 | 0.604 |
| L1 | forest | comparison | 16 | 25344 | 0.375 | +0.080 | +0.100 | 0.499 |
| L1 | heterogeneous_infill | boundary | 7 | 1268 | 0.299 | +0.027 | +0.035 | 0.385 |
| L1 | interwar_block_and_row | comparison | 11 | 6149 | 0.330 | +0.011 | +0.028 | 0.432 |
| L1 | low_rise_residential | comparison | 21 | 48312 | 0.359 | -0.067 | -0.042 | 0.481 |
| L1 | mixed_shed_block | boundary | 7 | 806 | 0.369 | -0.090 | -0.081 | 0.478 |
| L1 | park_cemetery | comparison | 13 | 16843 | 0.495 | +0.034 | +0.047 | 0.641 |
| L1 | postwar_open_and_highrise | comparison | 18 | 21430 | 0.387 | -0.003 | +0.024 | 0.514 |
| L1 | public_and_special | heterogeneous | 17 | 17541 | 0.460 | -0.059 | -0.027 | 0.606 |
| L1 | sport_open | boundary | 10 | 4884 | 0.516 | -0.134 | -0.124 | 0.691 |
| L1 | transport_mapped | comparison | 11 | 7389 | 0.397 | -0.064 | -0.047 | 0.526 |
| L1 | utilities | boundary | 8 | 2135 | 0.540 | +0.018 | +0.022 | 0.719 |
| L1 | water | exclusion | 11 | 8924 | 0.514 | -0.059 | -0.053 | 0.686 |
| L4 | agriculture | comparison | 13 | 10210 | 0.715 | +0.004 | +0.018 | 0.949 |
| L4 | allotment | comparison | 11 | 11529 | 0.320 | +0.025 | +0.040 | 0.427 |
| L4 | commercial_industrial | comparison | 17 | 19746 | 0.539 | -0.093 | -0.067 | 0.710 |
| L4 | core_area | boundary | 6 | 1193 | 0.348 | -0.048 | -0.035 | 0.448 |
| L4 | dense_closed_block | comparison | 14 | 16778 | 0.371 | -0.070 | -0.040 | 0.481 |
| L4 | fallow | comparison | 13 | 5929 | 0.430 | +0.014 | +0.019 | 0.566 |
| L4 | forest | comparison | 16 | 25344 | 0.361 | +0.099 | +0.141 | 0.472 |
| L4 | heterogeneous_infill | boundary | 7 | 1268 | 0.286 | +0.013 | +0.025 | 0.368 |
| L4 | interwar_block_and_row | comparison | 11 | 6149 | 0.317 | +0.004 | +0.024 | 0.413 |
| L4 | low_rise_residential | comparison | 21 | 48312 | 0.357 | -0.070 | -0.035 | 0.471 |
| L4 | mixed_shed_block | boundary | 7 | 806 | 0.337 | -0.091 | -0.079 | 0.432 |
| L4 | park_cemetery | comparison | 13 | 16843 | 0.443 | +0.100 | +0.106 | 0.566 |
| L4 | postwar_open_and_highrise | comparison | 18 | 21430 | 0.384 | -0.015 | +0.019 | 0.491 |
| L4 | public_and_special | heterogeneous | 17 | 17541 | 0.436 | -0.043 | -0.019 | 0.574 |
| L4 | sport_open | boundary | 10 | 4884 | 0.533 | -0.156 | -0.143 | 0.704 |
| L4 | transport_mapped | comparison | 11 | 7389 | 0.384 | -0.090 | -0.070 | 0.515 |
| L4 | utilities | boundary | 8 | 2135 | 0.509 | -0.085 | -0.072 | 0.680 |
| L4 | water | exclusion | 11 | 8924 | 0.442 | +0.010 | +0.031 | 0.585 |

Paired MAE difference L4 minus L1 per group (exploratory, unadjusted 95 %):

| group | scenes | A - B | 95 % | % of B | A better |
| --- | --- | --- | --- | --- | --- |
| agriculture | 13 | -0.035 | [-0.067, +0.002] | -4.7 | 0.85 |
| allotment | 11 | -0.011 | [-0.029, +0.009] | -3.3 | 0.82 |
| commercial_industrial | 17 | -0.014 | [-0.045, +0.014] | -2.6 | 0.59 |
| core_area | 6 | -0.022 | n/a | -5.9 | 0.67 |
| dense_closed_block | 14 | -0.020 | [-0.036, -0.005] | -5.1 | 0.64 |
| fallow | 13 | -0.025 | [-0.052, +0.008] | -5.4 | 0.85 |
| forest | 16 | -0.014 | [-0.042, +0.014] | -3.7 | 0.56 |
| heterogeneous_infill | 7 | -0.012 | n/a | -4.1 | 0.43 |
| interwar_block_and_row | 11 | -0.013 | [-0.030, +0.004] | -3.8 | 0.73 |
| low_rise_residential | 21 | -0.002 | [-0.022, +0.019] | -0.7 | 0.62 |
| mixed_shed_block | 7 | -0.032 | n/a | -8.8 | 0.71 |
| park_cemetery | 13 | -0.053 | [-0.084, -0.021] | -10.6 | 0.77 |
| postwar_open_and_highrise | 18 | -0.003 | [-0.032, +0.026] | -0.8 | 0.61 |
| public_and_special | 17 | -0.025 | [-0.048, -0.002] | -5.3 | 0.65 |
| sport_open | 10 | +0.016 | [-0.022, +0.056] | +3.1 | 0.50 |
| transport_mapped | 11 | -0.013 | [-0.043, +0.024] | -3.2 | 0.73 |
| utilities | 8 | -0.030 | n/a | -5.6 | 0.62 |
| water | 11 | -0.072 | [-0.098, -0.041] | -13.9 | 0.91 |

## Moran's I of the centred residuals

Neighbourhood queen, weights row.

| arm | scenes | mean | median | min | max |
| --- | --- | --- | --- | --- | --- |
| L1 | 27 | 0.654 | 0.653 | 0.544 | 0.805 |
| L4 | 27 | 0.660 | 0.656 | 0.481 | 0.802 |
