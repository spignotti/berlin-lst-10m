# static_vintages

**Question.** How large is the error of using a static layer for a year it was not made for?

**Data.** Imperviousness 2016 against 2021 and buildings 2017 against 2024, on 88 051 cells with at least 95 % of their area in Berlin.

**Criterion.** None; the rule (the latest vintage not after the scene, otherwise the earliest) is chosen by reasoning.

**Outcome.**

| | cells that change | by more than | mean absolute change |
|---|---|---|---|
| Imperviousness 2016 to 2021 | 4.0 % | 10 points | 2.2 points |
| Building cover 2017 to 2024 | 1.8 % | 10 points | 0.7 points |
| Building height 2017 to 2024 | 4.7 % | 3 m | 0.8 m |

**Decision.** The rule stays; the numbers are the size of its error.

**Limit.** The buildings of 2017 are the buildings of 2021 that already stood in 2017, with the heights of 2021.
