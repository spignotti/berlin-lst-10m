# shadow_radius

**Question.** How far must the horizon be searched so that every relevant shadow is found?

**Data actually used.** Combined 10 m surface model of building vintage 2022 (vegetation 2020, terrain 2021) minus terrain; 8,919,794 10 m cells inside Berlin (2,609 cells without surface model dropped, 4,475 slightly negative heights set to 0). The terrain raster is not in the bucket: terrain is the building surface model wherever the LoD source has no building (73 % of cells) and the nearest such cell elsewhere. Check: terrain-derived building height minus the stored mean building height has median +0.19 m. Sun elevation: 201 paired Landsat scenes 2017 to 2023 (manifest v4). The shadow code was not used. Sensitivity: building vintage 2017.

**Criterion.** Radius = smallest multiple of 50 m at least as long as the shadow (height / tan elevation) of the 99.9th percentile of object height at the lowest sun elevation.

**Outcome.**
- Sun elevation: lowest 32.7 deg (scene of 2020-09-30), median 54.0 deg, highest 58.9 deg.
- Object height, all cells: p99 31.8 m, p99.9 44.7 m, maximum 250.4 m. Cells with an object (at least 2.5 m, 7,149,979 cells): p99 32.5 m, p99.9 47.3 m.
- Shadow length at the lowest sun: p99 49 m, p99.9 70 m (73 m for object cells), maximum 389 m. At the median sun: p99.9 33 m.
- Cells whose shadow at the lowest sun exceeds 200 m (height above 128.6 m): 45 cells, 0.0005 % of all cells (counted a second way: 45).
- Vintage 2017: p99.9 43.3 m, 67 m shadow, 29 cells over 200 m. Same radius.

**Decision.** By the criterion the radius is 100 m (70 m rounded up to the next multiple of 50 m; also 100 m with the object-cell percentile and with vintage 2017). The value in use, 200 m, is twice what the criterion needs; it additionally covers all but 45 cells of the 8.9 million.

**Deviations.** Object height is derived (terrain estimate above), not read from a terrain raster. The percentile is over all cells inside Berlin, not only over object cells; both are given.

**Caveats.** Vegetation height in the source stops at 35.0 m, so tall trees are capped. Each 10 m cell holds the maximum height in it, which lengthens shadows slightly. The lowest sun is one scene (the criterion takes the minimum). Terrain under buildings is estimated; the error is a few tenths of a metre. A shadow is treated as a straight line from the object top at one elevation; the real shadow code was not tested. No figure (matplotlib is not installed).
