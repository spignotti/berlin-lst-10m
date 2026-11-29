# Spatial holdout evaluation

Split: validation; metric: mae_100m in K, scene-equal. Intervals: 95% percentile, paired scene bootstrap (B=10000, rng_seed=0). n = scenes with a patch on the stratum / patches.

## MAE by stratum

| model | seeds | seen | unseen | unseen_interior | unseen_edge |
| --- | --- | --- | --- | --- | --- |
| matrix/L1 | 0,1,2 | 0.4657 [0.4244, 0.5111] (n=27/848) | 0.4430 [0.3732, 0.5122] (n=12/199) | 0.3763 [0.3249, 0.4313] (n=8/47) | 0.4490 [0.3764, 0.5202] (n=12/152) |
| matrix/L2 | 0,1,2 | 0.4566 [0.4116, 0.5048] (n=27/848) | 0.4326 [0.3668, 0.4979] (n=12/199) | 0.3597 [0.3163, 0.4080] (n=8/47) | 0.4414 [0.3715, 0.5097] (n=12/152) |
| matrix/L3 | 0,1,2 | 0.4604 [0.4148, 0.5112] (n=27/848) | 0.4339 [0.3670, 0.4998] (n=12/199) | 0.3595 [0.3125, 0.4110] (n=8/47) | 0.4435 [0.3725, 0.5130] (n=12/152) |
| matrix/L4 | 0,1,2 | 0.4459 [0.4046, 0.4886] (n=27/848) | 0.4111 [0.3517, 0.4701] (n=12/199) | 0.3340 [0.2926, 0.3780] (n=8/47) | 0.4211 [0.3582, 0.4829] (n=12/152) |
| matrix/L5 | 0,1,2 | 0.4505 [0.4059, 0.4970] (n=27/848) | 0.4114 [0.3502, 0.4731] (n=12/199) | 0.3349 [0.2922, 0.3782] (n=8/47) | 0.4206 [0.3571, 0.4841] (n=12/152) |
| matrix/LOO-M | 0,1,2 | 0.4540 [0.4161, 0.4946] (n=27/848) | 0.4250 [0.3610, 0.4889] (n=12/199) | 0.3459 [0.3034, 0.3898] (n=8/47) | 0.4367 [0.3672, 0.5052] (n=12/152) |
| matrix/LOO-S | 0,1,2 | 0.4485 [0.4094, 0.4892] (n=27/848) | 0.4164 [0.3579, 0.4747] (n=12/199) | 0.3410 [0.3025, 0.3790] (n=8/47) | 0.4263 [0.3646, 0.4874] (n=12/152) |
| matrix/NO-NDVI-NDWI | 0,1,2 | 0.4463 [0.4035, 0.4909] (n=27/848) | 0.4119 [0.3522, 0.4713] (n=12/199) | 0.3392 [0.2971, 0.3814] (n=8/47) | 0.4201 [0.3582, 0.4812] (n=12/152) |
| matrix/NO-RED-NIR-IDX | 0,1,2 | 0.4522 [0.4146, 0.4917] (n=27/848) | 0.4160 [0.3593, 0.4710] (n=12/199) | 0.3460 [0.3025, 0.3895] (n=8/47) | 0.4282 [0.3648, 0.4902] (n=12/152) |
| matrix/TESSERA | 0,1,2 | 0.4454 [0.4079, 0.4847] (n=27/848) | 0.4123 [0.3589, 0.4648] (n=12/199) | 0.3470 [0.3137, 0.3786] (n=8/47) | 0.4197 [0.3639, 0.4740] (n=12/152) |
| holdout/L1 | 0,1,2 | 0.4663 [0.4241, 0.5125] (n=27/848) | 0.9677 [0.8573, 1.0812] (n=12/199) | 1.0426 [0.9339, 1.1541] (n=8/47) | 0.9739 [0.8552, 1.0975] (n=12/152) |
| holdout/L2 | 0,1,2 | 0.4631 [0.4113, 0.5219] (n=27/848) | 0.9177 [0.8147, 1.0246] (n=12/199) | 0.9571 [0.8587, 1.0573] (n=8/47) | 0.9306 [0.8169, 1.0528] (n=12/152) |
| holdout/L3 | 0,1,2 | 0.4614 [0.4132, 0.5151] (n=27/848) | 0.9185 [0.8135, 1.0284] (n=12/199) | 0.9646 [0.8606, 1.0680] (n=8/47) | 0.9305 [0.8160, 1.0531] (n=12/152) |
| holdout/L4 | 0,1,2 | 0.4551 [0.4121, 0.5004] (n=27/848) | 0.8612 [0.7689, 0.9553] (n=12/199) | 0.9021 [0.8063, 0.9951] (n=8/47) | 0.8716 [0.7710, 0.9786] (n=12/152) |
| holdout/L5 | 0,1,2 | 0.4529 [0.4098, 0.4977] (n=27/848) | 0.8736 [0.7820, 0.9691] (n=12/199) | 0.9195 [0.8201, 1.0138] (n=8/47) | 0.8833 [0.7813, 0.9947] (n=12/152) |
| holdout/LOO-M | 0,1,2 | 0.4604 [0.4215, 0.5012] (n=27/848) | 0.9105 [0.8096, 1.0136] (n=12/199) | 0.9857 [0.8770, 1.0898] (n=8/47) | 0.9155 [0.8072, 1.0299] (n=12/152) |
| holdout/LOO-S | 0,1,2 | 0.4514 [0.4098, 0.4951] (n=27/848) | 0.8959 [0.8055, 0.9891] (n=12/199) | 0.9220 [0.8275, 1.0143] (n=8/47) | 0.9095 [0.8088, 1.0192] (n=12/152) |
| holdout/NO-NDVI-NDWI | 0,1,2 | 0.4578 [0.4135, 0.5051] (n=27/848) | 0.8716 [0.7817, 0.9648] (n=12/199) | 0.9004 [0.8068, 0.9910] (n=8/47) | 0.8854 [0.7840, 0.9962] (n=12/152) |
| holdout/NO-RED-NIR-IDX | 0,1,2 | 0.4591 [0.4197, 0.5011] (n=27/848) | 0.8985 [0.8046, 0.9933] (n=12/199) | 0.9165 [0.8250, 1.0050] (n=8/47) | 0.9161 [0.8078, 1.0322] (n=12/152) |
| holdout/TESSERA | 0,1,2 | 0.4505 [0.4097, 0.4945] (n=27/848) | 0.8389 [0.7515, 0.9282] (n=12/199) | 0.9197 [0.8171, 1.0200] (n=8/47) | 0.8358 [0.7476, 0.9274] (n=12/152) |

## Unseen minus seen, same model (scenes with both)

| model | difference | scenes |
| --- | --- | --- |
| matrix/L1 | 0.0258 [-0.0291, 0.0788] | 12 |
| matrix/L2 | 0.0251 [-0.0281, 0.0770] | 12 |
| matrix/L3 | 0.0264 [-0.0327, 0.0809] | 12 |
| matrix/L4 | 0.0321 [-0.0053, 0.0772] | 12 |
| matrix/L5 | 0.0356 [-0.0032, 0.0833] | 12 |
| matrix/LOO-M | 0.0414 [-0.0020, 0.0932] | 12 |
| matrix/LOO-S | 0.0369 [0.0009, 0.0813] | 12 |
| matrix/NO-NDVI-NDWI | 0.0350 [-0.0017, 0.0798] | 12 |
| matrix/NO-RED-NIR-IDX | 0.0338 [-0.0039, 0.0772] | 12 |
| matrix/TESSERA | 0.0378 [0.0013, 0.0806] | 12 |
| holdout/L1 | 0.5505 [0.4196, 0.6677] | 12 |
| holdout/L2 | 0.5128 [0.3893, 0.6258] | 12 |
| holdout/L3 | 0.5086 [0.3698, 0.6317] | 12 |
| holdout/L4 | 0.4789 [0.3761, 0.5743] | 12 |
| holdout/L5 | 0.4882 [0.3846, 0.5854] | 12 |
| holdout/LOO-M | 0.5165 [0.4103, 0.6172] | 12 |
| holdout/LOO-S | 0.5129 [0.4134, 0.6061] | 12 |
| holdout/NO-NDVI-NDWI | 0.4908 [0.3930, 0.5836] | 12 |
| holdout/NO-RED-NIR-IDX | 0.5115 [0.4086, 0.6072] | 12 |
| holdout/TESSERA | 0.4560 [0.3618, 0.5459] | 12 |

## L4 minus L1, matrix models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0199 [-0.0412, 0.0002] | 27 |
| unseen | -0.0320 [-0.0532, -0.0138] | 12 |
| unseen_interior | -0.0423 [-0.0769, -0.0101] | 8 |
| unseen_edge | -0.0279 [-0.0500, -0.0086] | 12 |

## L4 minus L1, holdout models

| stratum | difference | scenes |
| --- | --- | --- |
| seen | -0.0112 [-0.0302, 0.0093] | 27 |
| unseen | -0.1064 [-0.1332, -0.0828] | 12 |
| unseen_interior | -0.1405 [-0.1704, -0.1158] | 8 |
| unseen_edge | -0.1023 [-0.1288, -0.0796] | 12 |

## G: holdout model minus matrix model, unseen anchors

| arm | stratum | G | scenes |
| --- | --- | --- | --- |
| L1 | unseen | 0.5247 [0.4087, 0.6285] | 12 |
| L1 | unseen_interior | 0.6663 [0.6003, 0.7285] | 8 |
| L1 | unseen_edge | 0.5248 [0.4074, 0.6321] | 12 |
| L2 | unseen | 0.4851 [0.3813, 0.5803] | 12 |
| L2 | unseen_interior | 0.5975 [0.5384, 0.6560] | 8 |
| L2 | unseen_edge | 0.4891 [0.3818, 0.5902] | 12 |
| L3 | unseen | 0.4846 [0.3759, 0.5833] | 12 |
| L3 | unseen_interior | 0.6051 [0.5438, 0.6632] | 8 |
| L3 | unseen_edge | 0.4871 [0.3762, 0.5894] | 12 |
| L4 | unseen | 0.4502 [0.3513, 0.5401] | 12 |
| L4 | unseen_interior | 0.5682 [0.5042, 0.6337] | 8 |
| L4 | unseen_edge | 0.4505 [0.3511, 0.5419] | 12 |
| L5 | unseen | 0.4622 [0.3667, 0.5511] | 12 |
| L5 | unseen_interior | 0.5846 [0.5218, 0.6489] | 8 |
| L5 | unseen_edge | 0.4627 [0.3643, 0.5573] | 12 |
| LOO-M | unseen | 0.4855 [0.3741, 0.5849] | 12 |
| LOO-M | unseen_interior | 0.6398 [0.5693, 0.7067] | 8 |
| LOO-M | unseen_edge | 0.4788 [0.3702, 0.5767] | 12 |
| LOO-S | unseen | 0.4795 [0.3845, 0.5676] | 12 |
| LOO-S | unseen_interior | 0.5811 [0.5203, 0.6402] | 8 |
| LOO-S | unseen_edge | 0.4832 [0.3845, 0.5762] | 12 |
| NO-NDVI-NDWI | unseen | 0.4597 [0.3632, 0.5489] | 12 |
| NO-NDVI-NDWI | unseen_interior | 0.5612 [0.5038, 0.6172] | 8 |
| NO-NDVI-NDWI | unseen_edge | 0.4653 [0.3640, 0.5625] | 12 |
| NO-RED-NIR-IDX | unseen | 0.4825 [0.3891, 0.5663] | 12 |
| NO-RED-NIR-IDX | unseen_interior | 0.5705 [0.5176, 0.6214] | 8 |
| NO-RED-NIR-IDX | unseen_edge | 0.4879 [0.3911, 0.5770] | 12 |

## G decomposition (exploratory)

Exploratory, not part of the frozen rule. G_unseen mixes two effects: unseen ground, and 21 % fewer training patches with a refit scaler. G_seen (holdout minus matrix model on the seen anchors, same arm, seed and scene rule) carries only the second, so the difference-in-differences G_unseen - G_seen, over the scenes that have both strata, approximates the unseen-ground part. Limit: the matrix checkpoint was selected on all validation anchors, the holdout checkpoint on the seen anchors only, so G_seen also carries that difference in selection.

| arm | quantity | stratum | difference | scenes |
| --- | --- | --- | --- | --- |
| L1 | G_seen | seen | 0.0006 [-0.0067, 0.0078] | 27 |
| L1 | G_unseen, scenes with both | unseen | 0.5247 [0.4087, 0.6285] | 12 |
| L1 | G_seen, scenes with both | seen | -0.0001 [-0.0093, 0.0066] | 12 |
| L1 | G_unseen - G_seen | unseen-seen | 0.5247 [0.4143, 0.6248] | 12 |
| L2 | G_seen | seen | 0.0065 [-0.0052, 0.0222] | 27 |
| L2 | G_unseen, scenes with both | unseen | 0.4851 [0.3813, 0.5803] | 12 |
| L2 | G_seen, scenes with both | seen | -0.0026 [-0.0071, 0.0018] | 12 |
| L2 | G_unseen - G_seen | unseen-seen | 0.4877 [0.3862, 0.5822] | 12 |
| L3 | G_seen | seen | 0.0010 [-0.0043, 0.0064] | 27 |
| L3 | G_unseen, scenes with both | unseen | 0.4846 [0.3759, 0.5833] | 12 |
| L3 | G_seen, scenes with both | seen | 0.0024 [-0.0014, 0.0058] | 12 |
| L3 | G_unseen - G_seen | unseen-seen | 0.4822 [0.3715, 0.5830] | 12 |
| L4 | G_seen | seen | 0.0092 [0.0031, 0.0155] | 27 |
| L4 | G_unseen, scenes with both | unseen | 0.4502 [0.3513, 0.5401] | 12 |
| L4 | G_seen, scenes with both | seen | 0.0034 [-0.0043, 0.0106] | 12 |
| L4 | G_unseen - G_seen | unseen-seen | 0.4468 [0.3462, 0.5373] | 12 |
| L5 | G_seen | seen | 0.0024 [-0.0040, 0.0090] | 27 |
| L5 | G_unseen, scenes with both | unseen | 0.4622 [0.3667, 0.5511] | 12 |
| L5 | G_seen, scenes with both | seen | 0.0095 [0.0033, 0.0187] | 12 |
| L5 | G_unseen - G_seen | unseen-seen | 0.4526 [0.3518, 0.5450] | 12 |
| LOO-M | G_seen | seen | 0.0064 [0.0007, 0.0126] | 27 |
| LOO-M | G_unseen, scenes with both | unseen | 0.4855 [0.3741, 0.5849] | 12 |
| LOO-M | G_seen, scenes with both | seen | 0.0104 [0.0023, 0.0213] | 12 |
| LOO-M | G_unseen - G_seen | unseen-seen | 0.4751 [0.3595, 0.5771] | 12 |
| LOO-S | G_seen | seen | 0.0029 [-0.0019, 0.0077] | 27 |
| LOO-S | G_unseen, scenes with both | unseen | 0.4795 [0.3845, 0.5676] | 12 |
| LOO-S | G_seen, scenes with both | seen | 0.0036 [-0.0035, 0.0117] | 12 |
| LOO-S | G_unseen - G_seen | unseen-seen | 0.4759 [0.3773, 0.5655] | 12 |
| NO-NDVI-NDWI | G_seen | seen | 0.0115 [0.0050, 0.0187] | 27 |
| NO-NDVI-NDWI | G_unseen, scenes with both | unseen | 0.4597 [0.3632, 0.5489] | 12 |
| NO-NDVI-NDWI | G_seen, scenes with both | seen | 0.0039 [-0.0003, 0.0077] | 12 |
| NO-NDVI-NDWI | G_unseen - G_seen | unseen-seen | 0.4558 [0.3578, 0.5456] | 12 |
| NO-RED-NIR-IDX | G_seen | seen | 0.0068 [0.0021, 0.0117] | 27 |
| NO-RED-NIR-IDX | G_unseen, scenes with both | unseen | 0.4825 [0.3891, 0.5663] | 12 |
| NO-RED-NIR-IDX | G_seen, scenes with both | seen | 0.0047 [0.0006, 0.0092] | 12 |
| NO-RED-NIR-IDX | G_unseen - G_seen | unseen-seen | 0.4777 [0.3831, 0.5634] | 12 |

## TESSERA, on patch-set intersections

every comparison is computed on the intersection of the patch sets of all compared runs; 'intersection' names the patches and scenes each side lost

| quantity | stratum | difference | scenes | patches | A lost (patches, scenes) | B lost (patches, scenes) | a | b | c |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_TESSERA | unseen | 0.4266 [0.3365, 0.5105] | 12 | 199 | 0, 0 | 0, 0 | yes | yes | yes |
| TESSERA_minus_L4_holdout | unseen | -0.0223 [-0.0337, -0.0109] | 12 | 199 | 0, 0 | 0, 0 | yes | yes | no |
| TESSERA_minus_L4_matrix | all | 0.0006 [-0.0117, 0.0144] | 27 | 1047 | 0, 0 | 0, 0 | no | yes | no |

## K: holdout L4 minus holdout L1, unseen anchors

| stratum | K | scenes |
| --- | --- | --- |
| unseen | -0.1064 [-0.1332, -0.0828] | 12 |
| unseen_interior | -0.1405 [-0.1704, -0.1158] | 8 |
| unseen_edge | -0.1023 [-0.1288, -0.0796] | 12 |

## Paired differences A - B, matrix models

Criteria (decision rule of the matrix): a = interval excludes 0, b = same sign in all seeds, c = |difference| >= 2 x the larger seed SD; n/a without seeds 0, 1, 2.

| pairing | family | stratum | difference | scenes | a | b | c |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L2-L1 | A | seen | -0.0091 [-0.0196, 0.0002] | 27 | no | yes | yes |
| L2-L1 | A | unseen | -0.0104 [-0.0168, -0.0046] | 12 | yes | yes | yes |
| L2-L1 | A | unseen_interior | -0.0166 [-0.0328, -0.0025] | 8 | yes | yes | no |
| L2-L1 | A | unseen_edge | -0.0076 [-0.0155, 0.0006] | 12 | no | yes | no |
| L3-L2 | A | seen | 0.0038 [-0.0025, 0.0106] | 27 | no | yes | no |
| L3-L2 | A | unseen | 0.0013 [-0.0015, 0.0042] | 12 | no | no | no |
| L3-L2 | A | unseen_interior | -0.0001 [-0.0048, 0.0043] | 8 | no | no | no |
| L3-L2 | A | unseen_edge | 0.0020 [-0.0009, 0.0051] | 12 | no | no | no |
| L4-L3 | A | seen | -0.0145 [-0.0360, 0.0045] | 27 | no | yes | yes |
| L4-L3 | A | unseen | -0.0229 [-0.0393, -0.0086] | 12 | yes | yes | yes |
| L4-L3 | A | unseen_interior | -0.0256 [-0.0497, -0.0039] | 8 | yes | yes | yes |
| L4-L3 | A | unseen_edge | -0.0224 [-0.0386, -0.0080] | 12 | yes | yes | yes |
| L5-L4 | A | seen | 0.0046 [-0.0013, 0.0115] | 27 | no | no | yes |
| L5-L4 | A | unseen | 0.0004 [-0.0051, 0.0063] | 12 | no | no | no |
| L5-L4 | A | unseen_interior | 0.0009 [-0.0054, 0.0092] | 8 | no | no | no |
| L5-L4 | A | unseen_edge | -0.0005 [-0.0067, 0.0059] | 12 | no | no | no |
| LOO-M-L4 | B | seen | 0.0082 [-0.0077, 0.0275] | 27 | no | yes | no |
| LOO-M-L4 | B | unseen | 0.0140 [0.0075, 0.0207] | 12 | yes | yes | yes |
| LOO-M-L4 | B | unseen_interior | 0.0119 [0.0001, 0.0256] | 8 | yes | yes | yes |
| LOO-M-L4 | B | unseen_edge | 0.0156 [0.0075, 0.0244] | 12 | yes | yes | yes |
| LOO-S-L4 | B | seen | 0.0026 [-0.0031, 0.0083] | 27 | no | no | no |
| LOO-S-L4 | B | unseen | 0.0054 [-0.0003, 0.0113] | 12 | no | yes | no |
| LOO-S-L4 | B | unseen_interior | 0.0070 [-0.0033, 0.0203] | 8 | no | yes | no |
| LOO-S-L4 | B | unseen_edge | 0.0052 [-0.0004, 0.0114] | 12 | no | yes | no |
| L3-L4 | B | seen | 0.0145 [-0.0045, 0.0360] | 27 | no | yes | yes |
| L3-L4 | B | unseen | 0.0229 [0.0086, 0.0393] | 12 | yes | yes | yes |
| L3-L4 | B | unseen_interior | 0.0256 [0.0039, 0.0497] | 8 | yes | yes | yes |
| L3-L4 | B | unseen_edge | 0.0224 [0.0080, 0.0386] | 12 | yes | yes | yes |
| NO-NDVI-NDWI-L4 | B | seen | 0.0005 [-0.0040, 0.0063] | 27 | no | yes | no |
| NO-NDVI-NDWI-L4 | B | unseen | 0.0009 [-0.0038, 0.0054] | 12 | no | no | no |
| NO-NDVI-NDWI-L4 | B | unseen_interior | 0.0053 [-0.0006, 0.0148] | 8 | no | no | no |
| NO-NDVI-NDWI-L4 | B | unseen_edge | -0.0010 [-0.0082, 0.0048] | 12 | no | yes | no |
| NO-RED-NIR-IDX-L4 | B | seen | 0.0064 [-0.0023, 0.0160] | 27 | no | yes | yes |
| NO-RED-NIR-IDX-L4 | B | unseen | 0.0050 [-0.0058, 0.0168] | 12 | no | yes | no |
| NO-RED-NIR-IDX-L4 | B | unseen_interior | 0.0121 [0.0015, 0.0252] | 8 | yes | yes | yes |
| NO-RED-NIR-IDX-L4 | B | unseen_edge | 0.0071 [-0.0059, 0.0222] | 12 | no | yes | no |

## Paired differences A - B, holdout models

Criteria (decision rule of the matrix): a = interval excludes 0, b = same sign in all seeds, c = |difference| >= 2 x the larger seed SD; n/a without seeds 0, 1, 2.

| pairing | family | stratum | difference | scenes | a | b | c |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L2-L1 | A | seen | -0.0032 [-0.0177, 0.0126] | 27 | no | yes | no |
| L2-L1 | A | unseen | -0.0500 [-0.0657, -0.0335] | 12 | yes | yes | yes |
| L2-L1 | A | unseen_interior | -0.0854 [-0.1077, -0.0637] | 8 | yes | yes | yes |
| L2-L1 | A | unseen_edge | -0.0433 [-0.0584, -0.0272] | 12 | yes | yes | yes |
| L3-L2 | A | seen | -0.0017 [-0.0120, 0.0077] | 27 | no | no | no |
| L3-L2 | A | unseen | 0.0008 [-0.0086, 0.0089] | 12 | no | yes | no |
| L3-L2 | A | unseen_interior | 0.0075 [-0.0029, 0.0147] | 8 | no | no | no |
| L3-L2 | A | unseen_edge | -0.0000 [-0.0092, 0.0079] | 12 | no | yes | no |
| L4-L3 | A | seen | -0.0063 [-0.0296, 0.0160] | 27 | no | yes | no |
| L4-L3 | A | unseen | -0.0573 [-0.0759, -0.0410] | 12 | yes | yes | yes |
| L4-L3 | A | unseen_interior | -0.0625 [-0.0777, -0.0497] | 8 | yes | yes | yes |
| L4-L3 | A | unseen_edge | -0.0590 [-0.0787, -0.0416] | 12 | yes | yes | yes |
| L5-L4 | A | seen | -0.0022 [-0.0070, 0.0031] | 27 | no | no | no |
| L5-L4 | A | unseen | 0.0124 [0.0011, 0.0257] | 12 | yes | no | no |
| L5-L4 | A | unseen_interior | 0.0174 [0.0084, 0.0274] | 8 | yes | no | no |
| L5-L4 | A | unseen_edge | 0.0117 [-0.0021, 0.0271] | 12 | no | no | no |
| LOO-M-L4 | B | seen | 0.0053 [-0.0095, 0.0211] | 27 | no | yes | no |
| LOO-M-L4 | B | unseen | 0.0493 [0.0379, 0.0612] | 12 | yes | yes | yes |
| LOO-M-L4 | B | unseen_interior | 0.0836 [0.0676, 0.1000] | 8 | yes | yes | yes |
| LOO-M-L4 | B | unseen_edge | 0.0439 [0.0340, 0.0544] | 12 | yes | yes | yes |
| LOO-S-L4 | B | seen | -0.0037 [-0.0073, -0.0001] | 27 | yes | no | no |
| LOO-S-L4 | B | unseen | 0.0347 [0.0278, 0.0432] | 12 | yes | yes | yes |
| LOO-S-L4 | B | unseen_interior | 0.0199 [0.0145, 0.0246] | 8 | yes | no | no |
| LOO-S-L4 | B | unseen_edge | 0.0380 [0.0298, 0.0471] | 12 | yes | yes | yes |
| L3-L4 | B | seen | 0.0063 [-0.0160, 0.0296] | 27 | no | yes | no |
| L3-L4 | B | unseen | 0.0573 [0.0410, 0.0759] | 12 | yes | yes | yes |
| L3-L4 | B | unseen_interior | 0.0625 [0.0497, 0.0777] | 8 | yes | yes | yes |
| L3-L4 | B | unseen_edge | 0.0590 [0.0416, 0.0787] | 12 | yes | yes | yes |
| NO-NDVI-NDWI-L4 | B | seen | 0.0027 [-0.0023, 0.0087] | 27 | no | no | no |
| NO-NDVI-NDWI-L4 | B | unseen | 0.0104 [0.0046, 0.0169] | 12 | yes | no | no |
| NO-NDVI-NDWI-L4 | B | unseen_interior | -0.0017 [-0.0088, 0.0056] | 8 | no | no | no |
| NO-NDVI-NDWI-L4 | B | unseen_edge | 0.0138 [0.0054, 0.0234] | 12 | yes | no | no |
| NO-RED-NIR-IDX-L4 | B | seen | 0.0040 [-0.0043, 0.0137] | 27 | no | yes | no |
| NO-RED-NIR-IDX-L4 | B | unseen | 0.0373 [0.0275, 0.0458] | 12 | yes | yes | no |
| NO-RED-NIR-IDX-L4 | B | unseen_interior | 0.0144 [-0.0201, 0.0448] | 8 | no | yes | no |
| NO-RED-NIR-IDX-L4 | B | unseen_edge | 0.0446 [0.0332, 0.0561] | 12 | yes | yes | yes |
| L4-L1 | K | seen | -0.0112 [-0.0302, 0.0093] | 27 | no | yes | yes |
| L4-L1 | K | unseen | -0.1064 [-0.1332, -0.0828] | 12 | yes | yes | yes |
| L4-L1 | K | unseen_interior | -0.1405 [-0.1704, -0.1158] | 8 | yes | yes | yes |
| L4-L1 | K | unseen_edge | -0.1023 [-0.1288, -0.0796] | 12 | yes | yes | yes |

## Baselines on the strata (exploratory)

Exploratory, not part of the frozen rule. The baseline was trained on all anchors, the held-out ones included; the holdout U-Net has not seen them. The difference therefore favours the baseline on the unseen anchors and is not a like-for-like model comparison.

| baseline | seen | unseen | unseen_interior | unseen_edge |
| --- | --- | --- | --- | --- |
| naive_prior_expand | 1.4633 [1.3512, 1.5950] (n=27/848) | 1.4540 [1.2643, 1.6446] (n=12/199) | 1.6112 [1.4041, 1.7985] (n=8/47) | 1.4602 [1.2628, 1.6615] (n=12/152) |
| random_forest_stage1 | 1.2005 [1.1066, 1.3066] (n=27/848) | 1.1507 [1.0462, 1.2610] (n=12/199) | 1.2340 [1.0842, 1.3822] (n=8/47) | 1.1485 [1.0390, 1.2673] (n=12/152) |
| random_forest_stage4 | 1.1159 [1.0444, 1.1884] (n=27/848) | 1.1264 [1.0243, 1.2323] (n=12/199) | 1.1893 [1.0770, 1.3003] (n=8/47) | 1.1101 [1.0031, 1.2196] (n=12/152) |

Holdout U-Net minus baseline (paired scene bootstrap; the baseline run is paired with every seed of the U-Net arm).

| pairing | stratum | difference | scenes |
| --- | --- | --- | --- |
| holdout L1 - naive_prior_expand | unseen | -0.4863 [-0.5702, -0.3961] | 12 |
| holdout L1 - naive_prior_expand | unseen_interior | -0.5687 [-0.6588, -0.4633] | 8 |
| holdout L1 - naive_prior_expand | unseen_edge | -0.4863 [-0.5716, -0.3964] | 12 |
| holdout L4 - naive_prior_expand | unseen | -0.5928 [-0.6997, -0.4829] | 12 |
| holdout L4 - naive_prior_expand | unseen_interior | -0.7091 [-0.8238, -0.5859] | 8 |
| holdout L4 - naive_prior_expand | unseen_edge | -0.5886 [-0.6953, -0.4812] | 12 |
| holdout L1 - random_forest_stage1 | unseen | -0.1830 [-0.2254, -0.1418] | 12 |
| holdout L1 - random_forest_stage1 | unseen_interior | -0.1914 [-0.2646, -0.1341] | 8 |
| holdout L1 - random_forest_stage1 | unseen_edge | -0.1746 [-0.2192, -0.1308] | 12 |
| holdout L4 - random_forest_stage4 | unseen | -0.2652 [-0.3710, -0.1918] | 12 |
| holdout L4 - random_forest_stage4 | unseen_interior | -0.2872 [-0.3285, -0.2460] | 8 |
| holdout L4 - random_forest_stage4 | unseen_edge | -0.2385 [-0.3532, -0.1535] | 12 |

## Stage-2 trigger

stage 2 (seeds 1 and 2) only if an interval of G or K excludes 0 or |point| >= 0.03 K.

- G_L1: interval excludes 0: True; |point| >= threshold: True
- G_L4: interval excludes 0: True; |point| >= threshold: True
- K: interval excludes 0: True; |point| >= threshold: True

Triggered: True.
