"""3.7 Thermal structure: landsat/, sentinel2/, static/, urban_structure/ -> results/.

On the Landsat target of the comparison training years: each valid 100 m cell's deviation from
the mean of the overpass's valid cells, its mean per urban structure group (weighted by the
group's area share), the spread within and between overpasses, and Spearman's rank
correlation with surface features averaged to 100 m, over all cells and within each group
(there a cell belongs to the group with its largest area share). Plus the group composition of
the folds, and what the structure and shadow channels add to Sentinel-2 (blst.overlap).
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import spearmanr

from blst import grid, landsat, overlap, report
from blst.channels import BANDS, spectral_indices
from blst.inputs import S2_NODATA, SOURCE
from blst.narrate import step
from blst.patches.folds import NO_FOLD
from blst.static.vintage import pick
from blst.urban_structure import GROUPS

if TYPE_CHECKING:
    from blst.settings import Settings

ALL = "all"  # the rank correlation over the cells of every group

FILES = {
    "cells": "describe_cells.parquet",
    "groups_overpass": "describe_groups_overpass.csv",
    "groups": "describe_groups.csv",
    "spearman_overpass": "describe_spearman_overpass.csv",
    "spearman": "describe_spearman.csv",
    "folds": "describe_folds.csv",
}


def deviation(lst: np.ndarray) -> np.ndarray:
    """Each valid cell minus the mean of the valid cells; NaN stays NaN."""
    valid = np.isfinite(lst)
    if not valid.any():
        return np.full(lst.shape, np.nan, "float32")
    return (lst - lst[valid].mean()).astype("float32")


def shares(cfg: "Settings", vintage: int) -> np.ndarray:
    """Area share of each group per 100 m cell of the area, shape (groups, rows, cols)."""
    table = pd.read_parquet(cfg.paths.urban_structure(vintage))
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    out = np.zeros((len(GROUPS), *grid.shape(cfg, cfg.grid.cell_m)), "float32")
    out[:, table["row"] - r0, table["col"] - c0] = table[list(GROUPS)].to_numpy().T
    return out


def group_stats(dev: np.ndarray, weights: np.ndarray, min_cells: int) -> list[dict]:
    """Per group: valid cells with a share, weighted mean and weighted std of the deviation.

    A group counts on an overpass only with at least min_cells such cells.
    """
    valid = np.isfinite(dev)
    rows = []
    for group, w in zip(GROUPS, weights, strict=True):
        use = valid & (w > 0)
        cells = int(use.sum())
        if cells < min_cells:
            continue
        d, ww = dev[use].astype("float64"), w[use].astype("float64")
        mean = float(np.average(d, weights=ww))
        std = float(np.sqrt(np.average((d - mean) ** 2, weights=ww)))
        rows.append({"group": group, "cells": cells, "area_ha": ww.sum(), "mean": mean, "std": std})
    return rows


def within_between(per_overpass: pd.DataFrame) -> pd.DataFrame:
    """Per group: mean deviation over overpasses, between = std of the overpass means,
    within = mean and median of the spread inside the overpasses."""
    g = per_overpass.groupby("group", sort=False)
    out = pd.DataFrame(
        {
            "overpasses": g.size(),
            "mean_deviation": g["mean"].mean(),
            "between_std": g["mean"].std(ddof=0),
            "within_std_mean": g["std"].mean(),
            "within_std_median": g["std"].median(),
            "mean_cells": g["cells"].mean(),
        }
    )
    return out.reindex([x for x in GROUPS if x in out.index]).reset_index()


def feature(cfg: "Settings", name: str, overpass: str, year: int) -> np.ndarray:
    """A describe feature at 100 m: a static layer of the year's vintage, or NDVI of the
    overpass's Sentinel-2 image; a cell needs all its 10 m pixels."""
    if name == "ndvi":
        with rasterio.open(cfg.paths.sentinel2(overpass)) as src:
            raw = src.read()
        bands = np.where(raw == S2_NODATA, np.nan, raw / 10000.0)
        value = spectral_indices(dict(zip(BANDS, bands, strict=True)))["ndvi"]
    else:
        vintage = pick(cfg.static.vintages[SOURCE[name]], year)
        with rasterio.open(cfg.paths.static(name, vintage)) as src:
            value = src.read(1)
    return grid.block_mean(value.astype("float64"), cfg.grid.cell_m // cfg.grid.fine_m)


def correlations(
    dev: np.ndarray, features: dict[str, np.ndarray], weights: np.ndarray, min_cells: int
) -> list[dict]:
    """Spearman's rho of the deviation with each feature over the cells where both exist: over
    all cells and within each group, where a cell belongs to the group with its largest share.

    Given with at least min_cells cells and a feature that varies among them.
    """
    largest = np.where(weights.sum(0) > 0, weights.argmax(0), -1)
    members = {ALL: np.ones(dev.shape, bool)} | {g: largest == i for i, g in enumerate(GROUPS)}
    rows = []
    for group, member in members.items():
        for name, values in features.items():
            use = member & np.isfinite(dev) & np.isfinite(values)
            if use.sum() < min_cells or np.ptp(values[use]) == 0:
                continue
            rho = float(spearmanr(dev[use], values[use]).statistic)
            rows.append({"group": group, "feature": name, "rho": rho, "cells": int(use.sum())})
    return rows


def fold_composition(cfg: "Settings", vintage: int) -> pd.DataFrame:
    """Per fold: positions, cells in Berlin and the area share of each group over these cells."""
    positions = pd.read_parquet(cfg.paths.positions)
    positions = positions[positions["fold"] != NO_FOLD]
    weights, inside = shares(cfg, vintage), landsat.berlin_mask(cfg, cfg.grid.cell_m)
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    n = cfg.patches.cells
    rows = []
    for fold, part in positions.groupby("fold"):
        total, cells = np.zeros(len(GROUPS)), 0
        for p in part.itertuples():
            r, c = p.row - r0, p.col - c0
            total += weights[:, r : r + n, c : c + n].sum(axis=(1, 2))
            cells += int(inside[r : r + n, c : c + n].sum())
        rows.append(
            {"fold": fold, "positions": len(part), "cells": cells}
            | dict(zip(GROUPS, total / cells, strict=True))
        )
    return pd.DataFrame(rows)


def run(cfg: "Settings", force: bool = False) -> None:
    """Write the describe tables for the comparison training years."""
    out = cfg.paths.results
    paths = {k: out / v for k, v in FILES.items()}
    if report.done(cfg, "describe", force):
        return
    years = cfg.stages.comparison.train_years
    overpasses = pd.read_parquet(cfg.paths.overpasses)
    overpasses = overpasses[overpasses["year"].isin(years)].sort_values("overpass")
    if overpasses.empty:
        raise ValueError(f"no overpass in the years {years}")
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    vintages = cfg.static.vintages["urban_structure"]
    cells, groups, rhos = [], [], []
    for op in overpasses.itertuples():
        with rasterio.open(cfg.paths.landsat(op.overpass)) as src:
            dev = deviation(src.read(1).astype("float64"))
        valid = np.isfinite(dev)
        rr, cc = np.nonzero(valid)
        cells.append(
            pd.DataFrame(
                {"overpass": op.overpass, "row": rr + r0, "col": cc + c0, "deviation": dev[valid]}
            )
        )
        vintage = pick(vintages, op.year)
        weights = shares(cfg, vintage)
        for row in group_stats(dev, weights, cfg.describe.min_cells):
            groups.append({"overpass": op.overpass, "year": op.year, "vintage": vintage} | row)
        features = {f: feature(cfg, f, op.overpass, op.year) for f in cfg.describe.features}
        for row in correlations(dev, features, weights, cfg.describe.min_cells):
            rhos.append({"overpass": op.overpass, "year": op.year} | row)
        step(f"{op.overpass}: {valid.sum()} valid cells, {len(groups)} group rows")
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(cells, ignore_index=True).to_parquet(paths["cells"], index=False)
    per_overpass = pd.DataFrame(groups)
    per_overpass.to_csv(paths["groups_overpass"], index=False)
    summary = within_between(per_overpass)
    summary.to_csv(paths["groups"], index=False)
    rho = pd.DataFrame(rhos)
    rho.to_csv(paths["spearman_overpass"], index=False)
    g = rho.groupby(["group", "feature"], sort=False)["rho"]
    median = pd.DataFrame(
        {
            "median": g.median(),
            "q25": g.quantile(0.25),
            "q75": g.quantile(0.75),
            "overpasses": g.count(),
        }
    )
    median.reset_index().to_csv(paths["spearman"], index=False)
    counts = {
        "overpasses": len(overpasses),
        "valid_cells_mean": round(float(np.mean([len(c) for c in cells])), 1),
        "groups_reported": len(summary),
        "spearman_median": {k: round(float(v), 3) for k, v in median["median"][ALL].items()},
    }
    if cfg.paths.positions.exists():
        fold_composition(cfg, max(vintages)).to_csv(paths["folds"], index=False)
        counts["folds"] = "written"
        counts |= overlap.run(cfg)
    else:
        counts["folds"] = f"skipped: {cfg.paths.positions} missing"
        step(counts["folds"])
    report.write(cfg, "describe", counts)
