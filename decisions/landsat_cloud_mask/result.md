# landsat_cloud_mask

**Question.** How far from a detected cloud is the surface temperature still depressed, and how many cells does the documented cloud mask remove that the mask of an earlier version kept?

**Data.** 142 Landsat scenes of the 73 overpasses 2017 to 2023, cells inside Berlin.

**Criterion** (`decisions/README.md`). The smallest multiple of 100 m from which on the median anomaly stays below 10 % of its value in the first 100 m for 500 m.

**Outcome.** Median anomaly in K by distance to the cloud:

| from | 0 m | 100 m | 200 m | 300 m | 500 m | 1 000 m | criterion |
|---|---|---|---|---|---|---|---|
| Temperature | -1.85 | -1.48 | -1.01 | -0.94 | -0.69 | -0.37 | 2 100 m |
| Deviation from the 1 km block mean | -0.43 | -0.22 | -0.07 | -0.01 | +0.04 | +0.03 | 800 m |

A buffer removes this share of the cloud-free cells:

| buffer | 200 m | 300 m | 500 m | 1 000 m | 2 000 m |
|---|---|---|---|---|---|
| Temperature | 5.5 % | 9.4 % | 16.8 % | 32.1 % | 53.7 % |
| Deviation from the block mean | 3.9 % | 7.2 % | 14.5 % | 30.2 % | |

Of the cells that pass the mask of the earlier version, 1.0 % carry the dilated-cloud bit.

**Decision (author).** 300 m. The deviation from the block mean is what the model learns, and its depression ends there (-0.01 K). What the criterion still sees up to 800 m is a positive overshoot of at most 0.06 K: near a cloud the block mean itself is lowered.

**Limits.** The reference is cells at least 2 km from any cloud, so the anomaly is near 0 from there on by construction. Whether the temperature at 1 km is lowered by the cloud or cloudy parts of a scene are cooler as a whole is not separated.
