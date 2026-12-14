# Berlin land surface temperature at 10 m

Code of a master's thesis at Berliner Hochschule für Technik. A residual U-Net sharpens
Landsat land surface temperature over Berlin with Sentinel-2 reflectance, urban structure,
shadow and weather. It is trained on pseudo-pairs (1 km to 100 m), judged at 100 m only, and
applied to the 100 m image to obtain maps at 10 m. The thesis describes the method; this
repository is the chain that produces every number and map in it.

## Run

```bash
./setup.sh demo
```

The script sets up the Python environment and starts the demo; `./setup.sh full` leads through
the sources and the Google Cloud project of the full run. By hand:

```bash
uv sync
uv run snakemake everything --configfile config/demo.yaml
```

The demo runs the whole chain on a small part of Berlin with tiny settings, offline from the
cache in `data-demo/raw/`. Its numbers mean nothing; it shows that every stage runs and what it
writes. While it runs, every stage says what it does, what it reads, which rule a check in
`decisions/` fixed and what came out; the run ends with the errors of the methods
(`uv run blst overview` prints all of it again from the reports).

A run keeps its downloads and intermediate files so that it can go on after an interruption.
`uv run blst clean` deletes them once it is finished and keeps the products: the tables with
the stages' reports, the maps and series, the map models (`--tables-only`: the tables alone).

### Maps of a year from the published models

```bash
./setup.sh use
```

asks for a year and runs the data stages, the maps, the series and the map checks for it with
the trained models of the thesis (`config/use.yaml`): nothing is trained, a laptop is enough,
a GPU is used if there is one. Landsat, Sentinel-2 and ERA5-Land of the year are fetched
like in the full run; building, vegetation and imperviousness layers take the latest vintage
Berlin has published (`static.vintages`, to be extended when a new one appears). The map
checks say how far the year's maps agree with Landsat at 100 m, how stable they are over the
seeds and whether they show steps at the tile borders; without a fine reference there is no
error at 10 m.

### The full run

The full run uses `config/full.yaml` (the default); `./setup.sh full` leads through it. Its
targets:

| Target | What it produces |
|---|---|
| `snakemake development` | data stages and the development stage with its tables |
| `snakemake` | the same, the comparison and the evaluation of the check year |
| `snakemake test` | the same evaluation with the test year added |
| `snakemake products` | maps, time series, map checks, check against a fine reference |
| `snakemake everything` | all of the above |

Every stage is also a command of its own: `uv run blst --help`. Training and the random
forest can run as jobs on Google Cloud (`uv run python cloud/submit.py --help`); they run the
same commands as the local chain.

## Where things are

`config/full.yaml` holds every value of the method once, each with the name of the check in
`decisions/` that led to it. `src/blst/paths.py` defines the data tree; nothing is written
anywhere else. The data root is `data/` (`data-demo/` for the demo).

| Path | Content | Written by |
|---|---|---|
| `provided/` | sources no server offers: earlier building models of Berlin | by hand |
| `raw/` | everything fetched from the network, cut to the area; can be deleted and fetched again | every stage, through `blst.sources` |
| `overpasses.parquet` | one row per overpass: time, scenes, sun position, Sentinel-2 partner | `select` |
| `landsat/`, `sentinel2/` | target at 100 m, six bands at 10 m, one file per overpass | `landsat`, `sentinel2` |
| `static/`, `shadows/`, `weather.parquet` | urban structure and horizon per vintage, shadow and weather per overpass | `static`, `shadows`, `weather` |
| `urban_structure/` | share of 21 urban structure groups per 100 m cell | `urban-structure` |
| `valid/`, `patches/` | valid cells per overpass, patch positions with their fold, patch index | `patches` |
| `runs/<run>/` | settings, model, training curve of one run | `train` |
| `predictions/<name>/<year>.parquet` | measurement and prediction per valid 100 m cell, for every run and reference method | `predict`, `reference` |
| `results/` | every table of the thesis as CSV (see below) | `describe`, `evaluate`, `map-checks`, `series`, `reference-check` |
| `maps/<model>/` | one map per overpass at 10 m (mean and spread over three networks), season means and persistence under `series/` | `maps`, `series` |
| `reports/<stage>.json` | what a stage counted and dropped, with code version and time | every stage |

## Results

| Table in `results/` | Content |
|---|---|
| `describe_*` | thermal structure of the training data: by urban structure group, correlations, folds |
| `development_*` | development stage: errors per run, each candidate against the step before, adoption |
| `mae.csv`, `day_errors.csv` | error per method, area (known, unseen) and year; per overpass day |
| `comparisons.csv`, `comparison_parts.csv` | paired differences between variants and against the reference methods, with intervals and verdict |
| `transfer.csv`, `error_by_distance.csv`, `error_by_group.csv`, `morans_i.csv` | error on unseen area, by distance to trained area, by urban structure group; spatial pattern of the residuals |
| `test/` | the same tables with the test year |
| `maps/` | checks of the maps without a fine reference: agreement at 100 m, stability between networks, edges, plausibility |
| `series/` | level per day, yearly deviation and persistence by urban structure group |
| `reference/` | maps and reference methods against a fine reference, where one is available |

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
Datenlizenz Deutschland Zero 2.0.
