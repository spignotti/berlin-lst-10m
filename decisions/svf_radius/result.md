# svf_radius

**Question.** What search radius does the sky view factor need?

**Data actually used.** Combined 10 m surface model (building vintage 2022, vegetation 2020, terrain 2021). Of the 24 x 29 lattice tiles of 160 px, 272 lie fully inside Berlin (all have the 400 m margin inside the raster); 20 drawn with numpy default_rng(0) (row-major pool, choice without replacement). Each computed on tile plus 400 m margin (no missing values in any margin), compared on the inner tile: 512,000 pixels. Function: the pipeline's `prepare_svf` (xarray-spatial, 16 directions) with radius 50, 100, 200, 400 m.

**Criterion.** Smallest radius among 50, 100, 200 m whose sky view factor agrees with the doubled radius at Pearson at least 0.99 and median absolute difference at most 0.02, judged on the pooled pixels.

**Outcome.**
| Pair | Pearson (pooled) | median abs. diff | per tile: Pearson min / median | per tile: median abs. diff max | tiles passing |
|---|---|---|---|---|---|
| 50 vs 100 m | 0.9955 | 0.0044 | 0.988 / 0.997 | 0.0100 | 19 of 20 |
| 100 vs 200 m | 0.9982 | 0.0019 | 0.993 / 0.999 | 0.0062 | 20 of 20 |
| 200 vs 400 m | 0.9995 | 0.0004 | 0.995 / 1.000 | 0.0024 | 20 of 20 |
Mean sky view factor: 0.832 (50 m), 0.821 (100 m), 0.816 (200 m), 0.813 (400 m).

**Stored layer.** Radius 100 m on the same tiles against the stored sky view layer (vintage 2022): Pearson 1.0, maximum absolute difference 0.0. They are identical, as expected: the stored layer is the same function on the same surface model with radius 100 m. It confirms that tile plus margin reproduces the full-city run, not the algorithm itself.

**Decision.** By the criterion the radius is 50 m (it qualifies pooled; one tile of 20 falls below r = 0.99). The value in use, 100 m, also qualifies, with a larger margin: 100 against 200 m passes on every tile.

**Deviations.** `prepare_svf` is called on a local copy of each tile window (written to the cache folder), not on the published layer; the agreement is judged pooled, a choice made before the run since the criterion does not say how to combine tiles.

**Caveats.** 20 tiles, one vintage. The check shows convergence of the same algorithm, not accuracy against a real sky view. The mean falls by 0.019 from 50 to 400 m, so small differences remain at all radii; agreement is high because most pixels are open. 16 directions sample the horizon coarsely. No figure (matplotlib is not installed).
