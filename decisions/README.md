# Decisions

Checks behind the fixed values of the pipeline. The pipeline itself decides
nothing: it runs with the values in `config/full.yaml`. Where a value was chosen from
the data, the analysis that chose it lives here, one folder per decision:

```
decisions/<name>/check.py     the analysis, runnable on its own
decisions/<name>/result.json  the numbers it produced
decisions/<name>/result.md    question, data, criterion, outcome, decision
```

Run a check with `uv run python decisions/<name>/check.py` (settings from
`config/full.yaml`, other files with `--config`; it reads the data tree of the
pipeline and fetches public sources through `blst.sources`).

Rules for every check:

- The criterion is written down here and in the script header before the
  script runs.
- Only the years 2017 to 2023 are read, all of them training years (the
  pipeline trains on 2017 to 2024, validates on 2025 and tests on 2026).
  Nothing is decided from a validation or test year.
- No check looks at a model's error. A choice that can only be judged by the
  model's error is an arm of the experiment, not a check.
- A check reports what it found even when the outcome does not favour the
  value used so far.
- The criteria were written before the first run of each check, which read an
  earlier selection of the overpasses. The stored results are the repetition on
  the overpasses of this pipeline; numbers quoted in a supplement below are
  those of the first run.
- A check stores no data of its own. If it decides how a source is processed,
  it queries the public source directly, so it can be repeated without the
  project's data; if it concerns a later step, it reads the output of the
  pipeline step before it.

## The checks

### landsat_cloud_mask
Question: how far from a detected cloud is the surface temperature still
depressed, and how many cells does the documented cloud mask remove that the
previous mask kept?

Data: raw Landsat Collection 2 Level-2 scenes (ST_B10, QA_PIXEL, 30 m) of all
paired scenes 2017 to 2023 over Berlin.

Method: "cloud" is any pixel with the QA_PIXEL bit for dilated cloud, cirrus,
cloud or cloud shadow. For every 100 m cell without such a pixel: distance to
the nearest cloud pixel, and temperature anomaly = (cell minus scene median)
minus the cell's own mean of that difference over all scenes in which the
cell lies at least 2 km from any cloud (at least 5 such scenes). Per scene the
median anomaly per 100 m distance bin, then the median over scenes with a 95 %
bootstrap interval over scenes.

Criterion: the buffer is the smallest multiple of 100 m at which the median
anomaly has fallen below 10 % of its value in the first bin (0 to 100 m) and
stays below it for the following 500 m. If the anomaly in the first bin is
smaller than 0.2 K in magnitude, no buffer beyond the mask is needed. The
share of clear cells each candidate buffer removes is reported with it.

The bits themselves follow the product documentation and need no criterion;
the check only reports how many 100 m cells that passed the previous mask
(cloud confidence medium or high, cloud shadow, cirrus, snow) carry the cloud
or dilated-cloud bit.

Supplement, added after the first result and before its own run. The first
result gives a buffer of 2 000 m, which would remove about half of the clear
cells. The model does not learn the temperature itself but the deviation of a
100 m cell from the mean of its 1 km block, so a depression that is smooth over
a kilometre is carried by the block mean and does not reach the learning
target. The supplement repeats the analysis for that deviation: residual =
cell minus the mean of the clear cells of its 1 km block (blocks with at least
50 clear cells); anomaly = residual minus the cell's own mean residual over
the scenes in which it lies at least 2 km from any cloud. Criterion, same form
as above: the smallest multiple of 100 m at which the median anomaly of the
residual has fallen below 10 % of its value in the first bin and stays below
it for the following 500 m; if the first bin is smaller than 0.2 K in
magnitude, no buffer beyond the mask is needed. Both results are reported side
by side; which of the two governs the buffer is decided with the author and
stated in the thesis.

### landsat_area_mean
Question: how much does the 100 m target depend on how the 30 m pixels are
brought to 100 m?

The area mean is chosen by reasoning: the target and the 10 x 10 mean of the
prediction must be the same quantity. The check only reports the size of the
choice, on the same scenes as above: per 100 m cell the area mean of the
temperature, the nearest-neighbour value, and the temperature of the mean
radiance (mean of T^4). Reported: median and 95th percentile of the absolute
differences per scene, and their median over scenes.

### pairing_time_gap
Question: does the time between the Landsat and the Sentinel-2 image matter
within a few days, and should the nearest or the clearest Sentinel-2 image win?

Data: the Sentinel-2 mosaics of the paired scenes 2017 to 2023, read at about
100 m. All pairs of mosaics of the same year at most 16 days apart; per pair
the median absolute difference of NDVI, red and near infrared over pixels
clear in both.

Method: a line through difference against days apart, difference = a + b x
days. The intercept a is what two images differ by without any time passing
(atmospheric correction, viewing geometry); b is the change per day.

Criterion: a gap of g days is harmless if b x g is smaller than a, for NDVI.
The limit is the largest whole number of days up to 5 that is harmless. If the
present limit of 3 days is harmless, the clearest image keeps winning over the
nearest; if not, the limit drops to the largest harmless gap. Also reported:
how many paired scenes each limit from 1 to 5 days leaves.

### scene_min_clear
Question: does the rule "at least 5 % of Berlin clear" ever remove a scene
that would have yielded training patches?

Data: raw Landsat QA_PIXEL of the 2017 to 2023 overpasses that failed this
rule, and the patch lattice (1.6 km, 95 % valid cells).

Criterion: if no rejected scene has a patch that passes the lattice rule on
the Landsat side, the rule is a pure cost filter and is replaced by "at least
one eligible patch". If some do, their number and clear share are reported
and the rule is dropped in favour of the patch rule.

### precipitation_window
Question: over how many hours before the overpass should precipitation be
summed?

Data: Landsat 100 m temperatures of the scenes 2017 to 2023 with at least
5 000 clear cells, ERA5-Land hourly precipitation, air temperature, radiation
and wind over Berlin.

Method: residual = cell minus the mean of its 1 km block. The pattern is the
mean residual of each cell over the scenes of the training years, recomputed
in every leave-one-year-out fold (a held-out year never shapes its own
pattern). Per scene the amplitude is the
slope of its residuals on the pattern: how strongly the usual thermal pattern
of the city shows on that day. Per window (12, 24, 48, 72 h) a linear model of
the amplitude on air temperature, radiation, wind and log(1 + precipitation
sum), scored by leave-one-year-out R^2.

Criterion: the window with the highest R^2 is taken if the 95 % bootstrap
interval (over scenes) of its difference to the second best excludes zero.
Otherwise 48 h, the upper end of what comparable studies use. Reported
alongside: the R^2 of the model without precipitation.

### static_vintages
Question: how much does the city change between two vintages of a static
layer, that is, how large is the error of using a layer for a year it was not
made for?

The rule is chosen by reasoning: the latest vintage that does not lie after
the scene; where no earlier vintage exists, the earliest one. The check
reports the size of the limit where two vintages exist: imperviousness 2016
against 2021 and buildings 2017 against 2024, as the share of 100 m cells
whose value changes by more than 10 percentage points (building height: more
than 3 m), and the mean absolute change.

### shadow_radius
Question: how far must the horizon be searched so that every relevant shadow
is found?

Data: the surface height above ground (buildings and vegetation) at 10 m and
the sun elevations of the scenes 2017 to 2023.

Criterion: the radius is the smallest multiple of 50 m that is at least as
long as the shadow of the 99.9th percentile of object height at the lowest
sun elevation of these scenes (height divided by the tangent of the
elevation).

### svf_radius
Question: what search radius does the sky view factor need?

Data: the 10 m surface model on a fixed random sample (seed 0) of 20 tiles of
1.6 km that lie fully inside Berlin, each computed with a margin of 400 m.

Criterion: the smallest radius among 50, 100 and 200 m whose sky view factor
agrees with that of the doubled radius with a Pearson correlation of at least
0.99 and a median absolute difference of at most 0.02.

### target_repeatability
Question: how well does the Landsat target repeat itself? Berlin lies in the
overlap of two frames of the same overpass, so the same measurement exists
twice, processed independently.

Data: raw Landsat scenes (ST_B10, QA_PIXEL, 30 m) of all overpass days 2017 to
2023 that have two frames over Berlin.

Method: both frames as exact area means of the 30 m pixels on the 100 m grid.
On cells that are clear in both (documented mask, 300 m buffer): the absolute
difference of the temperature, and of the deviation from the 1 km block mean
(the quantity the model learns). Per day median and 95th percentile and the
mean signed difference; then the median over days. Also per day: how many
cells are clear in both frames, only in the northern, only in the southern.

No criterion. The numbers measure what processing alone adds to the target
(a floor for its noise, with sensor and retrieval error on top) and are
the reason to merge the two frames of an overpass into one image.

### input_channels
Question: which candidate input channels carry the same information as
another one?

Data: the 22 channels in use and the 8 candidates that were removed
(building height standard deviation and maximum, vegetation height maximum,
mean radiation of the previous 72 h, vapour pressure deficit, and the three
24 h precipitation windows), for the scenes 2017 to 2023. Static and spectral
channels on the 10 m pixels of a fixed random sample (seed 0) of 20 tiles of
1.6 km inside Berlin; weather channels as one value per overpass day.

Criterion: of two channels with a Pearson correlation of at least 0.95 in
magnitude only one is kept: the mean before the maximum or the spread, the
value at the overpass before the antecedent mean, the sum before its parts.
Pairs above the threshold among the 22 channels in use are reported too; the
measured Sentinel-2 bands are kept as measured, and whether a derived channel
of such a pair stays is decided with the author.

Supplement to `input_channels`, stated after its first result and before its
own run. The first result: the vegetation index and the water index after
McFeeters (green against near infrared) correlate at -0.97; by the criterion
only the vegetation index stays. Question: does the modified water index
(green against shortwave infrared, (B03 - B11) / (B03 + B11)), which the
Berlin study of land surface temperature uses, carry information of its own?
Same tiles, scenes and clear pixels as the first result. Criterion: it takes
the place of the McFeeters index if its Pearson correlation with every other
channel then in use stays below 0.95 in magnitude (median over scenes);
otherwise no water index is used.

### s2_cloud_mask
Question: does the Sentinel-2 scene classification leave cloud or cloud shadow
in pixels it calls clear, how far around its mask, and does the projected
cloud shadow (so far one cloud base height of 1 000 m) do its job?

Data: the Sentinel-2 L2A items of the paired scenes 2017 to 2023 from the
Planetary Computer (B04, B08, SCL, sun angles), read at 60 m over Berlin.
Mask M = scene classification classes 0, 1, 3, 8, 9, 10, 11. Anomaly of a
pixel = reflectance minus the pixel's median over all its clear observations
of the same year; per scene the anomaly is taken relative to the median
anomaly of the pixels at least 3 km from M.

Part 1, distance: median anomaly of red and of near infrared per 100 m bin of
distance to M, per scene, then the median over scenes with a 95 % bootstrap
interval over scenes. Criterion: the buffer around M is the smallest multiple
of 100 m from which on both medians stay, for the following 500 m, below half
of what two clear images of the same place differ by without any time passing
(red 0.0043, near infrared 0.011; half of the intercepts of
`pairing_time_gap`). Red above the limit means cloud left over, near infrared
below it means shadow left over.

Part 2, direction: for every scene with at least 1 % cloud (classes 8, 9) and
at least 20 % clear pixels, the cloud mask is shifted away from the sun by
height x tan(sun zenith) for heights of 250, 500, 750, 1 000, 1 500, 2 000,
3 000, 4 000 and 6 000 m. Per height the median near-infrared anomaly of the
pixels under the shifted mask that M leaves clear; the height with the
strongest darkening is the scene's cloud height. Criterion: if, with the
buffer of part 1 applied, the darkening under every shifted mask stays below
the near-infrared limit, the projection is dropped and the buffer replaces
it. Otherwise shadows are projected for every height between the 10th and the
90th percentile of the scenes' cloud heights, and the buffer applies on top.

Supplement to `s2_cloud_mask`, stated after the first result and before its
own run. The first result: no residue next to the mask (buffer 0 m), and the
one shifted mask at 1 000 m does not catch the shadows the scene
classification misses; these occur in 2 of 18 scenes, about 1.3 km from the
cloud. The part 2 criterion was worded so that two readings are possible
(median over scenes: drop the projection; every scene: keep it for 1 000 to
6 000 m). Both are reported. The supplement tests the rule that
shadow-matching algorithms of the Fmask type use: a pixel is shadow if it lies
where a cloud's shadow can fall and is dark.

Scenes: all with at least 1 % cloud (classes 8, 9) and at least 20 % of
Berlin left clear by M, with or without a far field. Corridor: the union of
the cloud mask shifted away from the sun for cloud heights from 250 to 6 000 m
in steps of 250 m. Reference of a scene: the median anomaly of the pixels M
leaves clear outside the corridor. Missed shadow: pixels M leaves clear,
inside the corridor, with a near-infrared anomaly at least 0.05 below the
reference. Reported per scene and over scenes: the share of the clear pixels
of Berlin that are missed shadow, and the same share outside the corridor
(the false-alarm rate of that darkness test).

Rules compared: (a) M alone; (b) M plus the whole corridor; (c) M plus the
pixels in the corridor with a near-infrared reflectance below 0.15, a fixed
threshold that needs no reference image; (d) M plus the pixels in the corridor
whose near-infrared anomaly is at least 0.05 below the reference. Per rule:
the share of clear pixels it removes (median and maximum over scenes), the
share of the missed shadow it removes, and the share of what it removes that
is water (permanently dark).

Criterion: a rule replaces M alone if it removes at least 80 % of the missed
shadow summed over scenes and costs at most 5 % of the clear pixels in the
median scene. Of the rules that pass, the one that needs the least wins:
(c) before (d) before (b). If the missed shadow under M alone is below 0.5 %
of the clear pixels in every scene, M alone stays and the limit is reported.

### weather_scalars
Question: the weather group holds one value per driver and overpass (air
temperature, radiation, wind, precipitation). Do two further values explain
how strongly the city's thermal pattern shows on a day: the vapour pressure
deficit at the overpass (air humidity, a driver not yet in the group) and the
mean radiation of the 72 h before?

Data and method: as in `precipitation_window` (same scenes, same amplitude,
same folds, leave-one-year-out R^2, weather from the raw ERA5-Land files),
with the unit of resampling changed to the overpass day. Base model: air
temperature, radiation, wind and log(1 + precipitation of 48 h). Candidates:
base plus vapour pressure deficit; base plus the 72 h mean radiation; base
plus both.

Criterion: a candidate value joins the weather group if the 95 % bootstrap
interval (over overpass days) of the gain in R^2 over the base model excludes
zero and the gain is at least 0.02. Otherwise the group stays at four values:
with about 100 independent days every further value per scene makes it easier
for a network to tell the days apart instead of learning a relation.

Counter-check of every value that joins, stated after the first result and
deciding nothing: the gain within each held-out year and with each year left
out, the share of the gain that comes from the five days that reduce the
squared error most, and the gain without those days (fixed predictions with
its day interval, and refitted).

### holdout_block_size

Question: over what distance are neighbouring 100 m cells of one overpass
still alike, compared with the 4.8 km blocks (3 x 3 patches of 1.6 km) that
the spatial holdout keeps out of training without a buffer?

Data: the 100 m Landsat target of the overpasses 2017 to 2023 in the
overpass table (the Landsat stage's mask, buffer and area mean, frames of a
day merged), cells inside Berlin. Days with fewer than 20 000 such cells are
left out.

Two quantities per day:

- the learning quantity: a cell minus the mean of its 1 km block
  (`block_residual`, at least 50 clear cells in the block);
- the temperature minus the day's mean over the used cells.

Method: empirical semivariogram per day over all cell pairs (exact), in
100 m bins up to 10 km. The sill is the variance of the quantity
over the day's used cells. The range of a day is the lower edge of the first
bin from which the semivariance stays at or above 95 % of the sill for that
bin and the following 500 m; if that never happens within 10 km, the day has
no range within 10 km. Reported: the median range over days with a 95 %
interval (resampling days), the share of days without a range within 10 km,
the share of days with a range of at most 1 600 m, the day with the longest
range, and the median curve. The script tests itself on smoothed noise
against the range expected for the field and for its block residual.

Reasoning fixed before the run: the model gets the 1 km block mean of every
block as an input, in the holdout as in the application, so what must not
leak from training cells into held-out cells is the learning quantity. Its
range decides. The range of the temperature is reported as the conservative
reading (Roberts et al. 2017 name the raw data as the fallback when model
residuals cannot be used) and decides nothing.

Criterion, on the median range of the learning quantity:

- at most 1 600 m (one patch): blocks of 4.8 km without a buffer stay. The
  middle patch of a block is then farther from every training cell than the
  range. The evaluation reports cells nearer than the range to the block
  edge apart from the interior.
- above 1 600 m and below 2 400 m: an interior remains but is smaller than a
  patch. A buffer of one patch (1 600 m) around every held-out block is
  taken out of training.
- 2 400 m or more: no cell of a 4.8 km block is farther than the range from
  training. Larger blocks or a named limit; the author decides.

### fold_geometry

Question: what the block size of the spatial folds means on the patch
positions (number of blocks, evenness of the five folds, distance of held-out
cells to trained area, cost of a buffer of one position). Geometry only. No
criterion: `holdout_block_size` showed that a variogram of the learning
quantity cannot decide the size (removing the 1 km block mean caps the range),
so the size is set by the author and this count shows what each size means.
It reads the patch positions and the patch index of the patches stage and uses
the pipeline's fold assignment and distance classes.

### Evaluation and series checks

The two checks below break two of the rules above, on purpose: they read the
run's results of 2025 and 2026, and `eval_min_cells` reads model errors.
They fix how results are aggregated (which days count in the evaluation, which
days and cells count in the map series), not a value of the pipeline, and they
can only be judged on such results. Both read the run's outputs in the data
tree. The unit is the overpass day (the frames of a day are merged).

### eval_min_cells
Question: from how many valid 100 m cells on does an overpass day count in the
evaluation? The evaluation averages the error per day with equal weight, and
the verdicts rest on the paired difference L4 minus L1 per day. A day of two or
three patches may add more noise than the days differ among themselves.

Data: the cell tables of the comparison runs L1 and L4 of the check year
(2025; the 2026 tables arise only once the evaluation at 2025 is fixed). Each
fold run is one model; L1 and L4 of a fold share their cells. A patch is the
16 x 16 cells of a patch position.

Method: per day and arm MAE = sum of absolute errors / sum of valid cells;
d = MAE(L4) - MAE(L1), same fold run. Large day: at least 10 000 valid cells. From
every large day, 2 000 draws of k patches for k = 1, 2, 4, 8, 16, 32, in two
ways: at random without replacement, and contiguous (a random patch plus its
k - 1 nearest patches by position, ties broken at random). Noise(k) =
square root of the mean over large days of the variance over draws of
(subsample d - full-day d). Spread = standard deviation of the full-day d over
the large days.

Criterion: for each model, on the contiguous draw with the check years
together, the smallest k with Noise(k) below the spread, as cells k x 256
rounded up to the next 500. The minimum is the largest of the models' values. If k = 1
meets it, no minimum beyond one patch is needed; if no k up to 32 does, that is
reported with the curve. Reported alongside: the random draw, each year alone,
the number of large days, and how many days of each year fall below the
minimum.

### series_min_coverage
Question: each value of the map series is the deviation of a cell from the
mean of all valid cells of that day. (a) Which share of the city must be valid
for that mean to stand for the city? (b) How many days does a cell need in a
year for its yearly mean deviation to be stable?

Data: the 10 m maps of the map model L4 of the overpasses 2025 and 2026,
averaged to the 100 m grid; a 100 m cell is valid when all its 100 pixels are
finite. City: the 100 m cells whose centre lies inside Berlin, as the series stage takes
them. Validity patterns: one per overpass 2017 to 2026, from the map where one
exists, otherwise from its validity mask (`valid/<overpass>.tif`). The joint
day level is the series stage's own (`blst.maps.series`).

Method (a): reference days are map days with at least 75 % of the city valid.
Each reference day gets the pattern of every other day, intersected with its
own valid cells; share = cells left / cells of the city. Bias = mean of the
cells left - mean of all valid cells of the reference day; relative bias =
|bias| / spatial standard deviation of the reference day over its valid cells.
The unit is the combination (reference day x pattern), binned by share in steps
of 5 points.

Criterion (a): the minimum share is the lower edge of the lowest bin from which
on, in that bin and every higher bin with at least 20 combinations, the 95th
percentile of the relative bias is below 0.10. Reported per bin: median and
95th percentile of the bias in K and relative, the number of combinations; and
the number of reference days.

Method (b): per year, the map days whose share passes (a) (25 % if (a) gives
no share). Deviation of a cell on a day = cell - mean of the day's valid city
cells. For n = 2, 3, 4, 5, 6, 8 (up to the number of days): 500 draws of n days
at random; in each draw a cell valid on all n days gets its mean deviation over
them. Noise(n) = square root of the mean over cells of the variance over the
draws in which the cell counts (cells that count in at least 2 draws). Signal =
spatial standard deviation of each cell's mean deviation over the year's days
on which it is valid (cells valid on at least half of the days).

Criterion (b): per year, the smallest n with Noise(n) at most half the signal;
the minimum is the larger of the two years. The draws overlap with the full
set of days, and only two years carry the result; both are stated with it.

Supplement to `series_min_coverage`, stated after its first result and before
its own run. The first result: on partly cloudy days the mean of the valid
cells is biased (the cells a cloud pattern leaves are 0.3 to 0.5 K warmer than
the city mean), so only days with at least 75 % of the city valid would count,
two or three a year. The meaning stays (a cell's deviation from the city mean
of its day), but the day level is estimated jointly with the usual value of
each place, so that which cells a cloud leaves no longer shifts it.

Joint day level: the two-way additive model T(cell, day) = a(cell) + d(day) +
e, fitted by least squares on all valid cell-days of the set (exact solve of
the normal equations). The set is all map days of both years together: a(cell)
is the usual value of the place over the period the series averages, and a fit
per year would rest it on about 20 days, half of them nearly empty. Cells of
the city valid on at least 3 days of the set enter the fit; a cell with one or
two valid days adds noise to its own a(cell) and almost nothing to d(day). The
constraint is that a(cell) averages to zero over these cells, so d(day) is the
model's mean of the day over them, an estimate of the city mean. Deviation of a
cell on a day = T - d(day), for every valid city cell.

Method (a), joint: the same reference days and patterns as (a). For each
combination the reference day is masked with the pattern, all other days of
the set are kept as they are, the model is refitted with the cell set fixed
from the unmasked data, and bias = d(reference day) - mean of all valid cells
of the unmasked reference day; relative bias = |bias| / spatial standard
deviation of the reference day. Same bins. Reported alongside, deciding
nothing: per reference day the bias of the unmasked fit (the floor, since the
reference day itself misses 5 to 23 % of the city), the shift d(masked) -
d(unmasked), and (a) with one fit per year instead of both years together.

Criterion (a), joint: as (a), the lower edge of the lowest bin from which on,
in that bin and every higher bin with at least 20 combinations, the 95th
percentile of the relative bias is below 0.10. Reported per bin for both
estimators: median and 95th percentile of the bias in K and relative, the
number of combinations.

Method and criterion (b), joint: as (b), with the deviations of the joint fit
and the days whose share passes (a), joint (25 % if it gives no share).
