# shadow_radius

**Question.** How far must the horizon be searched so that every relevant shadow is found?

**Data.** Height above ground of buildings and vegetation, 8.9 million 10 m cells in Berlin, and the sun elevation of the 73 overpasses 2017 to 2023 (33.5 to 58.4 degrees).

**Criterion** (`decisions/README.md`). The smallest multiple of 50 m at least as long as the shadow of the 99.9th percentile of object height at the lowest sun.

**Outcome.** The percentile is 44.6 m, its shadow 67 m, so the criterion asks for 100 m. The same holds for the buildings of 2017 and for cells with an object only. 26 cells cast a shadow longer than 200 m.

**Decision (author).** 200 m, twice what the criterion asks for; it covers all but these 26 cells.

**Limit.** Vegetation height ends at 35 m in the source.
