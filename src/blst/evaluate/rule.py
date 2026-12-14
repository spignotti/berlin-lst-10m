"""Rule of a counting difference: paired comparisons with interval, folds, years and size."""

import numpy as np
import pandas as pd

from blst.evaluate import bootstrap

# The six comparisons per area, fixed before the runs (chapter 3.6). Each pair is (a, b) with
# difference = MAE(a) - MAE(b) and a the variant with more context, so negative = more
# context helps: adding a group (l2-l1, l3-l2, l4-l3), dropping one from l4, all context.
COMPARISONS = [
    ("l2", "l1"),
    ("l3", "l2"),
    ("l4", "l3"),
    ("l4", "l4_no_structure"),
    ("l4", "l4_no_shadow"),
    ("l4", "l1"),
]
AREAS = ("unseen", "known")
VERDICTS = ("improved", "worse", "tendency", "no robust difference")


def reference_pairs(variants: list[str], references: list[str]) -> list[tuple[str, str]]:
    """Every variant and reference method against the coarse value, L1 and L4 against the rest."""
    pairs = [(m, "coarse") for m in [*variants, *references] if m != "coarse"]
    for v in ("l1", "l4"):
        if v in variants:
            pairs += [(v, r) for r in references if r != "coarse"]
    return pairs


def paired(days: pd.DataFrame, a: str, b: str, area: str, part: str = "all") -> pd.DataFrame:
    """Counting days of both methods with d = MAE(a) - MAE(b); both must have the same cells."""
    sel = days[(days["area"] == area) & (days["part"] == part) & days["counts"]]
    x = sel[sel["method"] == a].set_index("overpass")
    y = sel[sel["method"] == b].set_index("overpass")
    both = x.join(y, how="inner", lsuffix="_a", rsuffix="_b")
    if not (both["cells_a"] == both["cells_b"]).all() or len(x) != len(y):
        raise ValueError(f"{a} and {b} differ in their cells ({area}, {part})")
    return pd.DataFrame({"year": both["year_a"], "d": both["mae_a"] - both["mae_b"]})


def judge(days: pd.DataFrame, a: str, b: str, area: str, cfg) -> tuple[dict, list[dict]]:
    """One comparison: difference, intervals, the four conditions and the verdict.

    Also returns the difference and intervals per check year and per fold taken alone.
    """
    ev = cfg.evaluate
    args = (ev.bootstrap_draws, ev.intervals, ev.seed)
    pair = paired(days, a, b, area)
    row = {"a": a, "b": b, "area": area} | bootstrap.summary(pair["d"], pair["year"], *args)
    parts = []
    for year, sub in pair.groupby("year"):
        parts.append({"part": f"year{year}"} | bootstrap.summary(sub["d"], sub["year"], *args))
    for k in range(cfg.patches.folds):
        sub = paired(days, a, b, area, f"fold{k}")
        stats = bootstrap.summary(sub["d"], sub["year"], *args) if len(sub) else {"n_days": 0}
        parts.append({"part": f"fold{k}", "diff": np.nan} | stats)  # no day: condition fails
    sign = np.sign(row["diff"])
    decide = ev.intervals[0]  # the first level decides, the others are shown beside it
    row["interval"] = row[f"lo_{decide:g}"] > 0 or row[f"hi_{decide:g}"] < 0
    row["folds"] = all(np.sign(p["diff"]) == sign for p in parts if p["part"].startswith("fold"))
    row["years"] = all(np.sign(p["diff"]) == sign for p in parts if p["part"].startswith("year"))
    row["size"] = abs(row["diff"]) >= ev.min_difference_k
    if row["interval"] and row["folds"] and row["years"] and row["size"]:
        row["verdict"] = "improved" if sign < 0 else "worse"
    else:
        row["verdict"] = "tendency" if row["interval"] else "no robust difference"
    return row, [{"a": a, "b": b, "area": area} | p for p in parts]


def comparisons(days: pd.DataFrame, pairs: list[tuple[str, str]], kind: str, cfg):
    """The rule applied to every pair on both areas: (rows, rows per year and fold)."""
    rows, parts = [], []
    for a, b in pairs:
        for area in AREAS:
            row, part = judge(days, a, b, area, cfg)
            rows.append({"kind": kind} | row)
            parts += [{"kind": kind} | p for p in part]
    return pd.DataFrame(rows), pd.DataFrame(parts)


def transfer(days: pd.DataFrame, variants: list[str], pairs: list[tuple[str, str]], cfg):
    """Transfer gap per variant (unseen - known) and per comparison (its difference, unseen -
    known), with intervals from the same bootstrap; descriptive, no rule."""
    ev = cfg.evaluate
    args = (ev.bootstrap_draws, ev.intervals, ev.seed)
    rows = []
    for v in variants:
        sel = days[(days["method"] == v) & (days["part"] == "all") & days["counts"]]
        wide = sel.pivot(index="overpass", columns="area", values="mae").dropna()
        year = sel.groupby("overpass")["year"].first().loc[wide.index]
        stats = bootstrap.summary(wide["unseen"] - wide["known"], year, *args)
        rows.append({"what": "transfer gap", "a": v, "b": ""} | stats)
    for a, b in pairs:
        both = paired(days, a, b, "unseen").join(paired(days, a, b, "known"), rsuffix="_k")
        stats = bootstrap.summary(both["d"] - both["d_k"], both["year"], *args)
        rows.append({"what": "contribution unseen - known", "a": a, "b": b} | stats)
    return pd.DataFrame(rows)
