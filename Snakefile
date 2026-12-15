# The chain, one rule per stage. Each stage writes results/reports/<stage>.json last, so a
# report is the stage's output here. `blst demo`, `blst maps` and `blst full` run it; the
# settings file is the one BLST_CONFIG names (default config/full.yaml).

import re

from blst.narrate import ORDER
from blst.settings import load

cfg = load()
P = cfg.paths
RUNS = cfg.runs.values()
DEV = [r.name for r in RUNS if r.stage == "development"]
COMPARISON = [r.name for r in RUNS if r.stage == "comparison"]
MAPS = [r.name for r in RUNS if r.stage == "maps"]
# With `models` in the settings the map runs are fetched, not trained (config/use.yaml).
TRAINED = DEV + COMPARISON + ([] if cfg.models else MAPS)
REFERENCE = cfg.reference_names
CHECK = cfg.stages.comparison.check_years
# The reference check runs on delivered scenes, or in the demo on a synthetic reference it writes itself.
REFERENCE_CHECK = cfg.reference_check.synthetic or P.reference_scenes.exists()
TEST = cfg.stages.comparison.test_years


def blst(command):
    return f"blst stage {command}"


def report(stage):
    return str(P.report(stage))


def predictions(names, years):
    return [str(P.predictions(n, y)) for n in names for y in years]


def one_of(names):
    return "|".join(map(re.escape, names))


# Default: everything up to the evaluation of the check years. The test year and the
# maps of all years (which include the test year) are separate targets, run on purpose.
rule all:
    input:
        report("describe"),
        report("evaluate"),


# The data stages alone: everything before the first training.
rule data:
    input:
        report("patches"),
        report("describe"),


# The development alone: its tables decide the frozen `training` block before the
# comparison is trained.
rule development:
    input:
        report("evaluate-development"),


rule test:
    input:
        report("evaluate-test"),


rule products:
    input:
        report("series"),
        report("map-checks"),
        report("reference-check") if REFERENCE_CHECK else [],


# The whole chain in one go: the demo run.
rule everything:
    input:
        rules.all.input,
        rules.test.input,
        rules.products.input,


rule select:
    output: report("select")
    shell: blst("select")


rule landsat:
    input: report("select")
    output: report("landsat")
    shell: blst("landsat")


rule sentinel2:
    input: report("select")
    output: report("sentinel2")
    shell: blst("sentinel2")


rule static:
    output: report("static")
    shell: blst("static")


rule weather:
    input: report("select")
    output: report("weather")
    shell: blst("weather")


rule shadows:
    input: report("select"), report("static")
    output: report("shadows")
    shell: blst("shadows")


rule urban_structure:
    output: report("urban-structure")
    shell: blst("urban-structure")


rule describe:
    input:
        report("landsat"), report("sentinel2"), report("static"), report("urban-structure"),
        report("patches"),
    output: report("describe")
    shell: blst("describe")


rule patches:
    input: report("landsat"), report("sentinel2"), report("static"), report("weather"), report("shadows")
    output: report("patches")
    shell: blst("patches")


rule train:
    input: report("patches")
    output: str(P.model("{run}"))
    wildcard_constraints: run=one_of(TRAINED)
    shell: blst("train {wildcards.run}")


if cfg.models:
    rule models:
        output: [str(P.model(r)) for r in MAPS], report("models")
        shell: blst("models")


rule reference:
    input: report("patches")
    output: str(P.predictions("{name}", "{year}"))
    wildcard_constraints: name=one_of(REFERENCE), year=r"\d{4}"
    shell: blst("reference {wildcards.name} {wildcards.year}")


rule predict:
    input: str(P.model("{name}"))
    output: str(P.predictions("{name}", "{year}"))
    wildcard_constraints: name=one_of(DEV + COMPARISON), year=r"\d{4}"
    shell: blst("predict {wildcards.name} {wildcards.year}")


rule evaluate_development:
    input:
        predictions(DEV, cfg.stages.development.check_years),
        report("patches"),
    output: report("evaluate-development")
    shell: blst("evaluate-development")


rule evaluate:
    input:
        report("evaluate-development"),
        predictions(COMPARISON + REFERENCE, CHECK),
        report("urban-structure"),
    output: report("evaluate")
    shell: blst("evaluate")


rule evaluate_test:
    input:
        report("evaluate"),
        predictions(COMPARISON + REFERENCE, TEST),
    output: report("evaluate-test")
    shell: blst("evaluate-test")


rule maps:
    input: [str(P.model(r)) for r in MAPS], report("patches")
    output: report("maps")
    shell: blst("maps")


rule series:
    input: report("maps"), report("urban-structure")
    output: report("series")
    shell: blst("series")


rule map_checks:
    input: report("maps")
    output: report("map-checks")
    shell: blst("map-checks")


rule reference_check:
    input:
        [] if cfg.reference_check.synthetic else str(P.reference_scenes),
        report("maps"),
        report("urban-structure"),
        predictions(REFERENCE, CHECK),
    output: report("reference-check")
    shell: blst("reference-check")


# Of the jobs that can run, the earlier stage of the chain goes first.
for rule_ in workflow.rules:
    if (name := rule_.name.replace("_", "-")) in ORDER:
        rule_.priority = len(ORDER) - ORDER.index(name)
