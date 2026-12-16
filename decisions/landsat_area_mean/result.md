# landsat_area_mean

**Question.** How much does the 100 m target depend on how the 30 m pixels are brought to 100 m?

**Data.** 142 Landsat scenes of the overpasses 2017 to 2023, 6.0 million valid cells in Berlin.

**Criterion.** None; the area mean is chosen by reasoning, the check reports the size of the choice.

**Outcome.** Absolute difference to the area mean in K, median over scenes:

| | scene median | scene 95th percentile | largest cell |
|---|---|---|---|
| Nearest 30 m pixel | 0.137 | 0.582 | 14.1 |
| Temperature of the mean radiance | 0.0008 | 0.0072 | 0.58 |

**Decision.** The area mean stays. Against the nearest pixel the choice matters, against the mean radiance it does not.

**Limit.** The thermal band is delivered at 30 m but measured at 100 m; real structure is smoother than the 30 m grid suggests.
