"""3.11 Evaluation: predictions/, patches/, urban_structure/, runs/ -> results/.

The basic number is the MAE per overpass day over the valid 100 m cells, averaged over the
days that count. The default run reads the check years only; `test` adds the test years
(the verdict falls over both check years together, chapter 3.7) and writes to results/test/.
"""

from typing import TYPE_CHECKING

import pandas as pd

from blst import report
from blst.evaluate import correction, development, groups, merge, rule, spatial
from blst.narrate import step
from blst.patches import dataset

if TYPE_CHECKING:
    from blst.settings import Settings


def methods(cfg: "Settings") -> dict[str, list[str]]:
    """Prediction names per method: variants and forests in fold order, coarse and tsharp alone."""
    out: dict[str, list[str]] = {}
    for r in sorted(cfg.runs.values(), key=lambda r: r.fold or 0):
        if r.stage == "comparison":
            out.setdefault(r.variant, []).append(r.name)
    for name in cfg.reference_names:
        out.setdefault(name.rsplit("-fold", 1)[0], []).append(name)  # forest-l4-fold2
    for method, names in out.items():
        if len(names) not in (1, cfg.patches.folds):
            raise ValueError(f"{method}: {len(names)} runs, expected 1 or {cfg.patches.folds}")
    return out


def summarise(days: pd.DataFrame) -> pd.DataFrame:
    """The basic number per method and area, over all evaluated years and per year."""
    sel = days[days["part"] == "all"]
    rows = []
    for (method, area), part in sel.groupby(["method", "area"], sort=False):
        for period, sub in [("all", part), *((str(y), p) for y, p in part.groupby("year"))]:
            c = sub[sub["counts"]]
            rows.append(
                {"method": method, "area": area, "period": period, "n_days": len(c)}
                | {"days_dropped": int((~sub["counts"]).sum()), "cells": int(c["cells"].sum())}
                | {"mae": c["mae"].mean(), "bias": c["bias"].mean()}
            )
    return pd.DataFrame(rows)


def evaluate_method(cfg, method, names, years, positions, context) -> dict[str, pd.DataFrame]:
    """Merge one method's runs, then its day errors and descriptive tables."""

    def year(y: int) -> pd.DataFrame:
        paths = [cfg.paths.predictions(n, y) for n in names]
        return merge.merge(paths, positions, cfg.patches.cells).assign(year=y)

    cells = pd.concat([year(y) for y in years], ignore_index=True)
    days = merge.day_errors(cells, cfg.patches.folds, cfg.evaluate.min_cells)
    counted = days[days["counts"]]

    def counting(area: str, part: str) -> set[str]:
        sel = counted[(counted["area"] == area) & (counted["part"] == part)]
        return set(sel["overpass"])

    on = {area: counting(area, "all") for area in rule.AREAS}
    folds = {k: counting("unseen", f"fold{k}") for k in range(cfg.patches.folds)}
    area = merge.area_errors(cells)
    block = cfg.grid.block_m // cfg.grid.cell_m
    distance = spatial.by_distance(
        cells, area["unseen"][1], context["distance"], cfg.evaluate.distance_classes_m, on["unseen"]
    )
    by_group = [
        groups.by_group(
            cells, area[a][1], context["shares"], on[a], cfg.evaluate.group_min_cells
        ).assign(area=a)
        for a in rule.AREAS
    ]
    step(f"  {method}: {len(names)} runs, {len(cells)} cells, {len(on['unseen'])} days count")
    return {
        "days": days.assign(method=method),
        "distance": distance.assign(method=method),
        "groups": pd.concat(by_group).assign(method=method),
        "moran": spatial.moran_table(cells, folds).assign(method=method),
        "detail": pd.DataFrame(
            [{"method": method} | spatial.detail(cells, area["unseen"][0], on["unseen"], block)]
        ),
    }


def save(out, tables: dict[str, pd.DataFrame]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    names = {"distance": "error_by_distance", "moran": "morans_i"}
    for key, table in tables.items():
        table.to_csv(out / f"{names.get(key, key)}.csv", index=False, float_format="%.5g")


def run_development(cfg: "Settings", force: bool = False) -> None:
    """The development alone, before the comparison is trained: its result fixes `training`."""
    if report.done(cfg, "evaluate-development", force):
        return
    tables = development.evaluate(cfg, pd.read_parquet(cfg.paths.positions))
    tables["development_correction"] = correction.evaluate(cfg)
    save(cfg.paths.results, tables)
    adopt = tables["development_adoption"]
    adopted = dict(zip(adopt["step"], adopt["adopted"], strict=True))
    counts = {"runs": len(tables["development_errors"]["run"].unique()), "adopted": adopted}
    report.write(cfg, "evaluate-development", counts | {"results": str(cfg.paths.results)})


def run(cfg: "Settings", test: bool = False, force: bool = False) -> None:
    """Evaluate the comparison and the reference methods on the check years, or with the test."""
    stage = "evaluate-test" if test else "evaluate"
    if report.done(cfg, stage, force):
        return
    comparison = cfg.stages.comparison
    years = comparison.check_years + (comparison.test_years if test else [])
    out = cfg.paths.results / "test" if test else cfg.paths.results
    positions = pd.read_parquet(cfg.paths.positions)
    trained = dataset.patches(cfg, comparison.train_years).groupby(["row", "col"]).size()
    at = pd.MultiIndex.from_frame(positions[["row", "col"]])
    positions["train"] = trained.reindex(at, fill_value=0).to_numpy()
    context = {
        "distance": spatial.distance_to_trained(positions, cfg.patches.cells, cfg.grid.cell_m),
        "shares": groups.load_shares(cfg, years),
    }
    per_method = [
        evaluate_method(cfg, m, names, years, positions, context)
        for m, names in methods(cfg).items()
    ]
    tables = {key: pd.concat([t[key] for t in per_method]) for key in per_method[0]}
    days, group_days = tables.pop("days"), tables.pop("groups")
    variants = [m for m in methods(cfg) if m in {r.variant for r in cfg.runs.values()}]
    references = [m for m in methods(cfg) if m not in variants]
    pairs = [(a, b) for a, b in rule.COMPARISONS if a in variants and b in variants]
    rows, parts = rule.comparisons(days, pairs, "variants", cfg)
    ref_rows, ref_parts = rule.comparisons(
        days, rule.reference_pairs(variants, references), "references", cfg
    )
    tables |= {
        "day_errors": days,
        "mae": summarise(days),
        "error_by_group": groups.summarise(group_days),
        "error_by_group_comparisons": groups.differences(group_days, pairs, cfg.evaluate),
        "comparisons": pd.concat([rows, ref_rows]),
        "comparison_parts": pd.concat([parts, ref_parts]),
        "transfer": rule.transfer(days, variants, pairs, cfg),
    }
    save(out, tables)
    report.write(cfg, stage, counts(cfg, tables, years, rows) | {"results": str(out)})


def counts(cfg, tables: dict, years: list[int], rows: pd.DataFrame) -> dict:
    """Headline numbers of the stage: days and cells, MAE per method, verdicts."""
    mae, lv = tables["mae"], f"{cfg.evaluate.intervals[0]:g}"
    first = mae[(mae["method"] == mae["method"].iloc[0]) & (mae["area"] == "unseen")]
    overall = mae[mae["period"] == "all"]
    out = {"years": years, "methods": int(mae["method"].nunique())}
    out |= {k: dict(zip(first["period"], first[k], strict=True)) for k in ("n_days", "cells")}
    out["days_dropped"] = dict(zip(first["period"], first["days_dropped"], strict=True))
    out["mae_k"] = {f"{r.method} {r.area}": round(r.mae, 4) for r in overall.itertuples()}
    out["comparisons"] = {
        f"{r['a']} - {r['b']} ({r['area']})": f"{r['diff']:+.3f} K "
        f"[{r[f'lo_{lv}']:+.3f}, {r[f'hi_{lv}']:+.3f}] {r['verdict']}"
        for _, r in rows.iterrows()
    }
    return out
