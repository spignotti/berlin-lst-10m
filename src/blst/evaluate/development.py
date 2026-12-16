"""Development: error per run on the check year, adoption of each candidate, final state, EMA.

The candidates' own 10 m tests (jumps at the 1 km lines for the smooth coarse input,
shifted against fixed windows) are computed elsewhere and joined into the empty columns
`jump_test` and `shifted_window_test` of the adoption table.
"""

import numpy as np
import pandas as pd

from blst.evaluate.merge import fold_of_cells, per_day, read_predictions
from blst.narrate import step

OWN_CRITERIA = ("smooth_coarse", "shifted_windows")  # candidates 1 and 2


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


def decide(step: str, changed: list[str], diffs: pd.DataFrame, min_diff: float) -> dict:
    """Adoption of one candidate from the error changes of both variants on both areas."""
    known = diffs[diffs["area"] == "known"]["diff"]
    unseen = diffs[diffs["area"] == "unseen"]["diff"]
    row = {"step": step, "changed": " ".join(changed)}
    row["known_lower"] = bool((known <= -min_diff).all())
    row["unseen_not_worse"] = bool((unseen <= min_diff).all())
    row["error_not_rising"] = bool((diffs["diff"] <= 0).all())
    row["jump_test"] = row["shifted_window_test"] = np.nan  # joined from the 10 m tests
    own = [c for c in changed if c in OWN_CRITERIA]
    row["rule"] = "own: " + " ".join(own) if own else "general"
    if own:  # error must not rise; adopted only once the 10 m test is joined
        row["adopted"] = None if row["error_not_rising"] else False
    else:
        row["adopted"] = row["known_lower"] and row["unseen_not_worse"]
    return row


def adoption(errors: pd.DataFrame, runs: list, min_diff: float):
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
        rows.append(decide(f"step{i}", changed, step, min_diff))
    ema = errors[errors["state"] == "ema"]
    if len(ema):
        step = pd.DataFrame(
            {"step": "ema", "candidate": f"{r}:ema", "predecessor": r, "area": a}
            | {"diff": m - mae[r, "final", a]}
            for r, a, m in ema[["run", "area", "mae"]].itertuples(index=False)
        )
        diffs.append(step)
        rows.append(decide("ema", ["ema"], step, min_diff))
    return pd.concat(diffs, ignore_index=True), pd.DataFrame(rows)


def join_fine(cfg, adopt: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    """Fill the 10 m tests from runs/<run>/fine.csv and decide candidates 1 and 2.

    Adopted if the error rises for neither variant and the test holds for every run of the
    step: jumps at the 1 km lines at most evaluate.jump_max_excess above other cell borders,
    error on shifted windows at most evaluate.shift_max_k above that on fixed windows.
    """
    ev, years = cfg.evaluate, cfg.stages.development.check_years
    tests = {
        "smooth_coarse": ("jump_test", lambda f: f["jump_excess"] <= ev.jump_max_excess),
        "shifted_windows": ("shifted_window_test", lambda f: f["shift_diff_k"] <= ev.shift_max_k),
    }
    adopt = adopt.astype({"jump_test": object, "shifted_window_test": object})
    for i, row in adopt.iterrows():
        own = [c for c in row["changed"].split() if c in tests]
        runs = steps.loc[steps["step"] == row["step"], "candidate"].unique()
        for candidate in own:
            column, holds = tests[candidate]
            fine = pd.concat([pd.read_csv(cfg.paths.fine(r)) for r in runs])
            fine = fine[fine["year"].isin(years)]
            if len(fine) != len(runs) * len(years):
                raise ValueError(f"{row['step']}: fine.csv lacks a run or check year")
            adopt.at[i, column] = bool(holds(fine).all())
        if own:
            adopt.at[i, "adopted"] = row["error_not_rising"] and all(
                adopt.at[i, tests[c][0]] for c in own
            )
    return adopt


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
    steps, adopt = adoption(errors, candidates, cfg.evaluate.min_difference_k)
    adopt = join_fine(cfg, adopt, steps)
    return {
        "development_errors": errors,
        "development_steps": steps,
        "development_adoption": adopt,
        "development_final_state": pd.DataFrame(final),
    }
