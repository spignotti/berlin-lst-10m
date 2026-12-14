"""Error per urban structure group, each cell weighted by the group's share of its area."""

import numpy as np
import pandas as pd

from blst.static.vintage import pick
from blst.urban_structure import GROUPS


def load_shares(cfg, years: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per year: a grid from (row, col) to a table row (-1 outside) and the share matrix."""
    out, cache = {}, {}
    for year in years:
        vintage = pick(cfg.static.vintages["urban_structure"], year)
        if vintage not in cache:
            path = cfg.paths.urban_structure(vintage)
            if not path.exists():
                raise FileNotFoundError(f"missing urban structure table {path}")
            table = pd.read_parquet(path)
            if missing := set(GROUPS) - set(table.columns):
                raise ValueError(f"{path} lacks groups {sorted(missing)}")
            shares = table[list(GROUPS)].to_numpy(np.float32)
            if (shares.sum(axis=1) > 1 + 1e-4).any() or (shares < 0).any():
                raise ValueError(f"{path}: group shares outside 0..1 or summing above 1")
            r, c = table["row"].to_numpy(), table["col"].to_numpy()
            grid = np.full((r.max() + 2, c.max() + 2), -1, dtype=np.int64)
            grid[r, c] = np.arange(len(table))
            cache[vintage] = grid, shares
        out[year] = cache[vintage]
    return out


def by_group(cells: pd.DataFrame, ae: np.ndarray, shares: dict, counted: set[str]):
    """Weighted MAE per group: per counting day sum(w |e|) / sum(w), then the mean over days.

    `weight` is the summed share over the days (area in units of one 100 m cell).
    """
    sums = []
    for (year, overpass), idx in cells.groupby(["year", "overpass"], observed=True).indices.items():
        if overpass not in counted:
            continue
        grid, s = shares[year]
        r = np.minimum(cells["row"].to_numpy()[idx], grid.shape[0] - 1)
        c = np.minimum(cells["col"].to_numpy()[idx], grid.shape[1] - 1)
        row = grid[r, c]
        w = s[row[row >= 0]]
        sums.append((w.sum(axis=0), w.T @ ae[idx][row >= 0]))
    if not sums:
        raise ValueError("no counting day for the urban structure groups")
    weight = np.array([w for w, _ in sums])  # days x groups
    has = weight > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        day_mae = np.where(has, np.array([e for _, e in sums]) / weight, 0.0)
        mae = day_mae.sum(axis=0) / has.sum(axis=0)
    return pd.DataFrame(
        {"group": GROUPS, "n_days": has.sum(axis=0), "weight": weight.sum(axis=0), "mae": mae}
    )
