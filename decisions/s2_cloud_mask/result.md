# s2_cloud_mask

**Question.** Does the Sentinel-2 scene classification leave cloud or cloud shadow in pixels it calls clear, how far around its mask, and how is missed shadow found?

**Data.** 63 of the 64 Sentinel-2 images paired with the overpasses 2017 to 2023 at 60 m; one covers Berlin incompletely and is left out.

**Criterion** (`decisions/README.md`). A buffer is needed as far as the median anomaly near the mask exceeds 0.0043 in red or falls below -0.011 in near infrared. A shadow rule must remove at least 80 % of the missed shadow and cost at most 5 % of the clear pixels in the median scene.

**Outcome: buffer.** Both anomalies stay within the limits from the first 100 m on (36 scenes: red 0.0022, near infrared 0.0038). No buffer.

**Outcome: one shifted mask.** The median over 17 scenes stays below the limit (0.002), one scene lies far above it (0.067). A single cloud height does not describe the shadows: the strongest darkening falls on heights from 250 to 6 000 m.

**Outcome: shadow rule.** 34 scenes with cloud and enough clear area. Above 0.5 % of the clear pixels are missed shadow in 23 of them (median 0.9 %, at most 17 %).

| mask plus | cost, median scene | cost, worst scene | missed shadow removed |
|---|---|---|---|
| nothing | 0 | 0 | 0 |
| the whole zone of possible shadow | 28.3 % | 96.9 % | 100 % |
| pixels in the zone below 0.15 in near infrared | 2.1 % | 14.3 % | 33 % |
| pixels in the zone at least 0.05 darker than usual | 0.9 % | 17.0 % | 100 % |

**Decision.** No buffer. A pixel is masked as shadow if it lies where a cloud's shadow can fall and is at least 0.05 darker in near infrared than usual.

**Limits.** The chosen rule removes all missed shadow by definition, so the criterion only tests its cost. About 35 % of what it removes would be expected without any shadow.
