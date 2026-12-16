"""Development: error per run on the check year, adoption of each candidate, final state, EMA.

Rules of adoption, each for both variants; min_diff is evaluate.min_difference_k:
general            error on the known area lower by min_diff, unseen at most min_diff higher
smooth_coarse      error on neither area more than min_diff higher, steps at the 1 km lines
                   at most evaluate.jump_max_excess above those at other cell borders
shifted_windows    error on shifted windows lower by min_diff, unseen at most min_diff higher
The last two also read the 10 m tests of their runs (blst.evaluate.fine).
"""

import numpy as np
import pandas as pd

from blst.evaluate.merge import fold_of_cells, per_day, read_predictions
from blst.narrate import step

OWN_RULES = ("smooth_coarse", "shifted_windows")  # candidates 1 and 2


def run_errors(cfg, run, positions: pd.DataFrame) -> list[dict]:
    """MAE over counting days per area and state (final, ema)."""
    years = cfg.stages.development.check_years
    ev, errors = cfg.evaluate, []
    cells = pd.concat(
        [read_predictions(cfg.paths.predictions(run.name, y)) for y in years], ignore_index=True
    )
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    fold = fold_of_cells(rows, cols, positions, cfg.patches.cells)
    code, overpasses = pd.factorize(cells["overpass"], sort=True)
    states = {"final": "pred", "ema": "pred_ema"} if "pred_ema" in cells else {"final": "pred"}
    for area, mask in (("unseen", fold == run.fold), ("known", fold != run.fold)):
        n = np.bincount(code[mask], minlength=len(overpasses))
        days = np.flatnonzero(n >= ev.min_cells)
        if not len(days):
            raise ValueError(f"{run.name}: no counting day on the {area} area")
        for state, column in states.items():
            err = (cells[column] - cells["lst"]).to_numpy(np.float64)
            _, mae, _ = per_day(code, len(overpasses), err, np.abs(err), mask)
            errors.append(
                {"run": run.name, "variant": run.variant, "state": state, "area": area}
                | {"n_days": len(days), "mae": float(mae[days].mean())}
            )
    return errors


def final_state(cfg, run) -> list[dict]:
    """Final state valid: its check error at most min_difference_k above the best epoch."""
    path = cfg.paths.run(run.name) / "curve.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing training curve {path}")
    curve = pd.read_csv(path).sort_values("epoch")
    rows = []
    for area in ("known", "unseen"):
        values = curve[f"check_mae_{area}"].to_numpy()
        gap = values[-1] - values.min()
        rows.append(
            {"run": run.name, "variant": run.variant, "area": area, "final": values[-1]}
            | {"best": values.min(), "best_epoch": int(curve["epoch"].iloc[values.argmin()])}
            | {"gap": gap, "valid": gap <= cfg.evaluate.min_difference_k}
        )
    return rows


def decide(cfg, step: str, changed: list[str], diffs: pd.DataFrame) -> dict:
    """Adoption of one candidate from the error changes of both variants on both areas."""
    ev, least = cfg.evaluate, cfg.evaluate.min_difference_k
    known = diffs[diffs["area"] == "known"]["diff"]
    unseen = diffs[diffs["area"] == "unseen"]["diff"]
    own = [c for c in changed if c in OWN_RULES]
    row = {"step": step, "changed": " ".join(changed), "rule": " ".join(own) or "general"}
    row["known_lower"] = bool((known <= -least).all())
    row["known_not_worse"] = bool((known <= least).all())
    row["unseen_not_worse"] = bool((unseen <= least).all())
    row["no_jumps"] = row["shifted_lower"] = np.nan
    needed = {"unseen_not_worse"}
    if "smooth_coarse" in own:
        excess = [fine(cfg, run)["jump_excess"] for run in diffs["candidate"].unique()]
        row["no_jumps"] = max(excess) <= ev.jump_max_excess
        needed |= {"known_not_worse", "no_jumps"}
    if "shifted_windows" in own:
        pairs = diffs[["candidate", "predecessor"]].drop_duplicates().to_numpy()
        change = [fine(cfg, c)["mae_shifted_k"] - fine(cfg, p)["mae_shifted_k"] for c, p in pairs]
        row["shifted_lower"] = max(change) <= -least
        needed |= {"shifted_lower"}
    if not own:
        needed |= {"known_lower"}
    return row | {"adopted": all(row[n] for n in needed)}


def fine(cfg, run: str) -> pd.Series:
    """The 10 m tests of one run, averaged over the check years."""
    years = cfg.stages.development.check_years
    table = pd.read_csv(cfg.paths.fine(run))
    table = table[table["year"].isin(years)]
    if len(table) != len(years):
        raise ValueError(f"{run}: fine.csv lacks a check year")
    return table[["jump_excess", "mae_shifted_k"]].mean()


def adoption(cfg, errors: pd.DataFrame, runs: list):
    """Each step of the run list against the step before, and EMA against the final state.

    A step is a set of runs with the same training settings (one per variant).
    """
    steps: dict[tuple, list] = {}
    for r in runs:
        steps.setdefault(tuple(r.training.model_dump(exclude={"ema"}).items()), []).append(r)
    mae = errors.set_index(["run", "state", "area"])["mae"]
    diffs, rows = [], []
    keys = list(steps)
    for i in range(1, len(keys)):
        before, now = dict(keys[i - 1]), dict(keys[i])
        changed = [k for k in now if now[k] != before[k]]
        previous = {r.variant: r.name for r in steps[keys[i - 1]]}
        if lacking := [r.name for r in steps[keys[i]] if r.variant not in previous]:
            raise ValueError(f"development runs {lacking} have no run of their variant before them")
        step = pd.DataFrame(
            {"step": f"step{i}", "candidate": r.name, "predecessor": p, "area": a}
            | {"diff": mae[r.name, "final", a] - mae[p, "final", a]}
            for r in steps[keys[i]]
            for p in [previous[r.variant]]
            for a in ("known", "unseen")
        )
        diffs.append(step)
        rows.append(decide(cfg, f"step{i}", changed, step))
    ema = errors[errors["state"] == "ema"]
    if len(ema):
        step = pd.DataFrame(
            {"step": "ema", "candidate": f"{r}:ema", "predecessor": r, "area": a}
            | {"diff": m - mae[r, "final", a]}
            for r, a, m in ema[["run", "area", "mae"]].itertuples(index=False)
        )
        diffs.append(step)
        rows.append(decide(cfg, "ema", ["ema"], step))
    return pd.concat(diffs, ignore_index=True), pd.DataFrame(rows)


def evaluate(cfg, positions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """All development tables; reads only the development check years."""
    runs = [r for r in cfg.runs.values() if r.stage == "development"]
    errors, final = [], []
    for r in runs:
        e = run_errors(cfg, r, positions)
        errors += e
        final += final_state(cfg, r)
        step(f"  {r.name}: " + ", ".join(f"{x['area']} {x['state']} {x['mae']:.3f} K" for x in e))
    errors = pd.DataFrame(errors)
    candidates = [r for r in runs if r.training != cfg.training]  # the frozen state is no step
    steps, adopt = adoption(cfg, errors, candidates)
    return {
        "development_errors": errors,
        "development_steps": steps,
        "development_adoption": adopt,
        "development_final_state": pd.DataFrame(final),
    }
