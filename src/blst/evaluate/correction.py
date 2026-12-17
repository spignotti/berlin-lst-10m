"""Last candidate of the development: the correction to the 1 km values (blst.consistency).

The runs with the frozen training settings predict the whole overpasses of the check year as
the maps do. Compared on the cells of the patches: no correction, one constant per 1 km block,
and the interpolated residual after 1, 3 and 10 passes. A form is adopted under the general rule
(blst.evaluate.development) if its steps at the 1 km lines also stay within
evaluate.jump_max_excess, the limit of the smooth coarse input.
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst import consistency, grid, inputs, model
from blst.channels import channels
from blst.evaluate import fine
from blst.maps import infer
from blst.maps.checks import border_steps
from blst.narrate import step
from blst.patches import dataset, folds

if TYPE_CHECKING:
    from blst.settings import Run, Settings

PASSES = (1, 3, 10)


def forms(field: np.ndarray, valid: np.ndarray, blocks: np.ndarray) -> dict[str, np.ndarray]:
    """The 10 m field of an overpass without correction and under each form of it."""
    rest = blocks - grid.block_mean(field, 100, skipna=True)
    out = {"none": field, "constant": field + np.kron(rest, np.ones((100, 100), np.float32))}
    return out | {f"smooth-{p}": consistency.match(field, valid, blocks, p) for p in PASSES}


def errors(cfg: "Settings", run: "Run") -> pd.DataFrame:
    """Per form: MAE (K) on the known and unseen area, jump excess and remaining residual (K)."""
    table = dataset.patches(cfg, cfg.stages.development.check_years)
    table = table[table.fold != folds.NO_FOLD]
    net, names = model.load(cfg, run.name), channels(run.variant)
    days, steps = [], {}
    for op, patches in table.groupby("overpass", observed=True):
        valid, (blocks, _) = infer.read_valid(cfg, op), inputs.coarse_blocks(cfg, op)
        field = infer.predict_overpass(cfg, op, [net], names, run.training, valid, passes=0)[0]
        for form, corrected in forms(field, valid, blocks).items():
            cells = grid.block_mean(corrected, 10)
            rest = np.abs(blocks - grid.block_mean(cells, 10, skipna=True))
            for area, part in (
                ("known", patches[patches.fold != run.fold]),
                ("unseen", patches[patches.fold == run.fold]),
            ):
                scored = dataset.patch_cells(cfg, op, part, valid, cells)
                if len(scored) >= cfg.evaluate.min_cells:
                    mae = (scored.pred - scored.lst).abs().mean()
                    days.append({"form": form, "measure": area, "value": mae})
            days.append({"form": form, "measure": "residual", "value": np.nanmean(rest)})
            sums = steps.setdefault(form, {"km": [0.0, 0], "cell": [0.0, 0]})
            for kind, add in border_steps(corrected, 0, 0, fine.km_lines(cfg)).items():
                sums[kind] = [a + b for a, b in zip(sums[kind], add, strict=True)]
    out = pd.DataFrame(days).pivot_table("value", "form", "measure", sort=False)
    out["jump_excess"] = [fine.excess(steps[form]) for form in out.index]
    return out.reset_index().assign(run=run.name, variant=run.variant)


def evaluate(cfg: "Settings") -> pd.DataFrame:
    """The forms for both variants, and whether each meets the rule."""
    frozen = cfg.training.model_dump(exclude={"ema"})
    runs = [
        r
        for r in cfg.runs.values()
        if r.stage == "development" and r.training.model_dump(exclude={"ema"}) == frozen
    ]
    if not runs:
        raise ValueError("no development run has the frozen training settings")
    least = cfg.evaluate.min_difference_k
    parts = []
    for r in runs:
        e = errors(cfg, r)
        none = e[e.form == "none"].iloc[0]
        e["meets_rule"] = (
            (e.known <= none.known - least)
            & (e.unseen <= none.unseen + least)
            & (e.jump_excess <= cfg.evaluate.jump_max_excess)
        )
        parts.append(e)
        step(
            f"  {r.name}: "
            + ", ".join(f"{f} {u:.3f}" for f, u in zip(e.form, e.unseen, strict=True))
        )
    return pd.concat(parts)[
        ["run", "variant", "form", "known", "unseen", "residual", "jump_excess", "meets_rule"]
    ]
