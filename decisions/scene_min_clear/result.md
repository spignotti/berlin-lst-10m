# scene_min_clear

**Question.** Does a rule "at least 5 % of Berlin clear" remove scenes that would have given training patches?

**Data.** 365 Landsat scenes on 224 days 2017 to 2023. The rule would reject 144: 75 for their clear share, 69 because they cover too little of Berlin.

**Criterion** (`decisions/README.md`). If no rejected scene has an eligible patch, the rule only saves work. Otherwise it is dropped for the patch rule.

**Outcome.** One rejected scene has eligible patches inside Berlin (2022-06-25, 3 patches at 4.3 % clear). Of the 221 scenes the rule keeps, 187 have patches inside Berlin.

**Decision.** The rule is dropped; an overpass stays if it gives at least one patch.

**Limit.** Only the Landsat side is judged; a patch can still fail on the Sentinel-2 side.
