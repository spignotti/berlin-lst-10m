# Berlin land surface temperature at 10 m

Code of a master's thesis at Berliner Hochschule für Technik. A residual U-Net sharpens
Landsat land surface temperature over Berlin with Sentinel-2 reflectance, urban structure,
shadow and weather. It is trained on pseudo-pairs (1 km to 100 m), judged at 100 m only, and
applied to the 100 m image to obtain maps at 10 m. The thesis describes the method; this
repository is the chain that produces every number and map in it.

## Run

```bash
./setup.sh
```

asks what you want to do, prepares it and names the one command that runs it. No command
takes an option; what is open is asked.

| Command | What it does |
|---|---|
| `uv run blst demo` | the whole chain on a small part of Berlin, ten to fifteen minutes on a laptop |
| `uv run blst maps` | the maps of one summer from the published models, without training |
| `uv run blst full` | the run of the thesis, part by part |
| `uv run blst overview` | a finished run again, from its records |

While a run works, every stage says what it does, what it reads, which rule a check in
`decisions/` fixed and what came out. The last stage tidies up: downloads and intermediate
files go, the products stay. The run ends with the errors of the methods. A run can be
stopped (Ctrl-C) and started again with the same command; it goes on where it stopped.

### Demo

The demo runs every stage on real data of inner Berlin (four summers, June and July),
offline from `data-demo/raw/`, with training cut to two epochs and two folds. It shows what
the chain does and what it writes; its numbers say nothing about the method. The fine
reference of the last check is synthetic. What stays: the tables and what every stage
counted, in `data-demo/results/`, and the season-mean maps at 10 m in
`data-demo/maps/<model>/series/` (GeoTIFF; after two epochs they show the format of the
product, not its content).

The demo data (0.9 GB) is published with the data release of the thesis; until then the
author hands it over on request, to be unpacked to `data-demo/raw/`.

### Maps of a summer

`uv run blst maps` asks for the year and runs the data stages, the maps, the series and the
map checks with the trained models of the thesis (`config/use.yaml`): nothing is trained, a
laptop is enough, a GPU is used if there is one. Landsat, Sentinel-2 and ERA5-Land of the
year are fetched like in the full run; building, vegetation and imperviousness layers take
the latest vintage Berlin has published (`static.vintages`, to be extended when a new one
appears). The map checks say how far the year's maps agree with Landsat at 100 m, how stable
they are over the seeds and whether they show steps at the tile borders; without a fine
reference there is no error at 10 m. What stays: `data-<year>/maps/` and
`data-<year>/results/`. The models are published with the thesis; until then the command
says so and stops before it fetches anything.

### The full run

`uv run blst full` shows which parts are done and asks before it starts the next:

| Part | What it does |
|---|---|
| data | fetches the sources and cuts the training patches |
| development | trains the development runs; its tables decide the `training` block of `config/full.yaml` |
| comparison | trains one network per variant and fold and the random forests, evaluates the check year |
| test | repeats the evaluation with the test year, once |
| maps | trains the map models, writes the maps, their series and checks |

With the Google Cloud project that `./setup.sh` prepares, training and the random forests run
there as jobs (`cloud/submit.py`), with the same stage commands as on a laptop; the command
waits for them and fetches their results.
At the end it asks before it deletes downloads and intermediate files; tables, maps and the
map models stay.

The chain itself is the `Snakefile`: one rule per stage, each stage one `blst stage <name>`.

## Where things are

`config/full.yaml` holds every value of the method once; a value that was set by looking at
data names its check in `decisions/`. `src/blst/paths.py` defines the data tree; nothing is written
anywhere else. The data root is `data/` (`data-demo/` for the demo).

| Path | Content | Written by |
|---|---|---|
| `provided/` | sources no server offers: earlier building models of Berlin | by hand |
| `raw/` | everything fetched from the network, cut to the area; can be deleted and fetched again | every stage, through `blst.sources` |
| `overpasses.parquet` | one row per overpass: time, scenes, sun position, Sentinel-2 partner | `select` |
| `landsat/`, `sentinel2/` | target at 100 m, six bands at 10 m, one file per overpass | `landsat`, `sentinel2` |
| `static/`, `shadows/`, `weather.parquet` | urban structure and horizon per vintage, shadow and weather per overpass | `static`, `shadows`, `weather` |
| `urban_structure/` | share of the urban structure groups per 100 m cell | `urban-structure` |
| `valid/`, `patches/` | valid cells per overpass, patch positions with their fold, patch index | `patches` |
| `runs/<run>/` | settings, model, training curve of one run | `train` |
| `predictions/<name>/<year>.parquet` | measurement and prediction per valid 100 m cell, for every run and reference method | `predict`, `reference` |
| `results/` | every table of the thesis (see below) | `describe`, `evaluate`, `map-checks`, `series`, `reference-check` |
| `maps/<model>/` | one map per overpass at 10 m (mean and spread over three networks), season means and persistence under `series/` | `maps`, `series` |
| `results/reports/<stage>.json` | what a stage counted and dropped, with code version and time | every stage |

## Results

| Table in `results/` | Content |
|---|---|
| `describe_*` | thermal structure of the training data: by urban structure group, correlations, folds |
| `development_*` | development stage: errors per run, each candidate against the last adopted step, adoption |
| `mae.csv`, `day_errors.csv` | error per method, area (known, unseen) and year; per overpass day |
| `comparisons.csv`, `comparison_parts.csv` | paired differences between variants and against the reference methods, with intervals and verdict |
| `transfer.csv`, `error_by_distance.csv`, `error_by_group.csv`, `morans_i.csv` | error on unseen area, by distance to trained area, by urban structure group; spatial pattern of the residuals |
| `test/` | the same tables with the test year |
| `maps/` | checks of the maps without a fine reference: agreement at 100 m, stability between networks, edges, plausibility |
| `series/` | level per day, yearly deviation and persistence by urban structure group |
| `reference/` | maps and reference methods against a fine reference, where one is available (`reference_synthetic/` in the demo) |

## Decisions

Every value that was set by looking at data has a folder in `decisions/`: a question, a
criterion fixed before the run, the script and its result. See `decisions/README.md`.

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest -q
```

The tests are few and short: they cover places where an error would go unnoticed. The demo
run is the test of the chain.

## Licence and data

Code: MIT, see `LICENSE`. Sources, their licences and the credit lines: `ATTRIBUTION.md`.
The earlier building models of Berlin (2017, 2021, 2022) are not on the geoportal; the Senate
Department for Urban Development, Building and Housing supplied them on request under
Datenlizenz Deutschland Zero 2.0. The full run expects them in `data/provided/` as
`LoD1_2017.zip`, `LoD2_BE_1_33_2021.zip` and `LoD2_2022.zip`.
