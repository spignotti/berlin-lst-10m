"""Error per urban structure group, each cell weighted by the group's share of its area."""

import numpy as np
import pandas as pd

from blst.evaluate import bootstrap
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


def by_group(
    cells: pd.DataFrame, ae: np.ndarray, shares: dict, counted: set[str], min_cells: float
) -> pd.DataFrame:
    """Weighted MAE per group and counting day, sum(w |e|) / sum(w).

    `weight` is the summed share of the day (area in units of one 100 m cell); a day counts for
    a group from min_cells on.
    """
    days = []
    for (year, overpass), idx in cells.groupby(["year", "overpass"], observed=True).indices.items():
        if overpass not in counted:
            continue
        grid, s = shares[year]
        r = np.minimum(cells["row"].to_numpy()[idx], grid.shape[0] - 1)
        c = np.minimum(cells["col"].to_numpy()[idx], grid.shape[1] - 1)
        row = grid[r, c]
        w = s[row[row >= 0]]
        day = pd.DataFrame({"group": GROUPS, "weight": w.sum(axis=0)})
        day["mae"] = w.T @ ae[idx][row >= 0] / day["weight"].where(day["weight"] > 0)
        days.append(day.assign(year=year, overpass=overpass))
    if not days:
        raise ValueError("no counting day for the urban structure groups")
    table = pd.concat(days, ignore_index=True)
    return table[table["weight"] >= min_cells]


def summarise(days: pd.DataFrame) -> pd.DataFrame:
    """Mean over the days per method, area and group."""
    g = days.groupby(["method", "area", "group"], sort=False)
    return g.agg(
        n_days=("mae", "size"), weight=("weight", "sum"), mae=("mae", "mean")
    ).reset_index()


def differences(days: pd.DataFrame, pairs: list[tuple[str, str]], ev) -> pd.DataFrame:
    """MAE(a) - MAE(b) per group and area, with intervals over the days; descriptive, no rule.
    Groups with fewer than group_min_days counting days are left out."""
    wide = days.pivot(index=["area", "group", "year", "overpass"], columns="method", values="mae")
    rows = []
    for a, b in pairs:
        for (area, group), part in (wide[a] - wide[b]).groupby(["area", "group"], sort=False):
            if len(part) < ev.group_min_days:
                continue
            year = part.index.get_level_values("year").to_series(index=part.index)
            stats = bootstrap.summary(part, year, ev.bootstrap_draws, ev.intervals, ev.seed)
            rows.append({"a": a, "b": b, "area": area, "group": group} | stats)
    return pd.DataFrame(rows)
