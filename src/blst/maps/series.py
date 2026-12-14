"""3.12 Persistence of warm and cool places: maps/<model>/ -> maps/<model>/series/, results/series/.

Per map model, no trend. The level d of each day is fitted jointly with the usual value a of
each place, T = a(place) + d(day), by least squares on the valid 100 m city cells of all map
days (decisions/series_min_coverage, whose estimator this ports). A day counts when at least
maps.min_valid_share of the city cells are valid. Per 10 m pixel and year: the mean deviation
T - d and the season mean over the counted days, given with at least maps.min_days days. Over
the years: the mean of the yearly deviations, the number of years, and how often a pixel was
among the warmest and coolest maps.extreme_share. Means per urban structure group.
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio

from blst import grid, landsat, report
from blst.describe import shares
from blst.narrate import step
from blst.static.vintage import pick
from blst.urban_structure import GROUPS

if TYPE_CHECKING:
    from blst.settings import Settings


def models(cfg: "Settings") -> list[str]:
    """The map models, in the order of the configured map runs."""
    return list(dict.fromkeys(r.variant for r in cfg.runs.values() if r.stage == "maps"))


def read_map(cfg: "Settings", model: str, overpass: str) -> np.ndarray:
    """Band 1 (temperature in K, NaN invalid) of a map on the area's 10 m grid.

    An overpass without any valid cell has no map (blst maps counts these): all NaN here.
    """
    path = cfg.paths.map(model, overpass)
    if not path.exists():
        return np.full(grid.shape(cfg, cfg.grid.fine_m), np.nan, np.float32)
    with rasterio.open(path) as src:
        t = src.read(1)
    if t.shape != grid.shape(cfg, cfg.grid.fine_m):
        raise ValueError(f"{path}: shape {t.shape} is not the area's 10 m grid")
    return t


def fit_cells(x: np.ndarray, min_days: int) -> np.ndarray:
    """City cells that enter the fit: valid on at least min_days of the days."""
    return np.isfinite(x).sum(0) >= min_days


def fit_levels(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Day levels d of T = a(cell) + d(day) + e, least squares on the valid cell-days.

    x is (days, cells). The normal equations are solved for d alone (a eliminated), then d is
    shifted so that a averages to zero over `cells`: d is the model's mean of the day there.
    """
    y = x[:, cells].astype(np.float64)
    v = np.isfinite(y)
    n_cell, y0 = v.sum(0), np.where(v, y, 0.0)
    y_bar = y0.sum(0) / n_cell
    m = np.diag(v.sum(1)) - (v / n_cell) @ v.T.astype(float)
    d = np.linalg.lstsq(m, (v * (y0 - y_bar)).sum(1), rcond=None)[0]  # unique up to a constant
    a = y_bar - (v * d[:, None]).sum(0) / n_cell
    d = d + a.mean()
    d[~v.any(1)] = np.nan  # a day without a fitted cell has no level
    return d


def day_levels(cfg: "Settings", model: str, overpasses: pd.DataFrame, city: np.ndarray):
    """Per map day: valid share of the city, joint level, plain mean, and whether it counts."""
    f = cfg.grid.cell_m // cfg.grid.fine_m
    x = np.empty((len(overpasses), int(city.sum())), np.float32)
    for i, op in enumerate(overpasses.overpass):
        x[i] = grid.block_mean(read_map(cfg, model, op), f)[city]  # NaN unless 100 pixels valid
    cells = fit_cells(x, cfg.maps.fit_min_days)
    valid = np.isfinite(x)
    days = overpasses[["overpass", "year"]].reset_index(drop=True)
    days["valid_share"] = valid.sum(1) / city.sum()
    days["level_k"] = fit_levels(x, cells)
    days["plain_mean_k"] = np.where(valid, x, 0).sum(1) / np.maximum(valid.sum(1), 1)
    days.loc[~valid.any(1), "plain_mean_k"] = np.nan
    days["counts"] = days["valid_share"] >= cfg.maps.min_valid_share
    if days.loc[days["counts"], "level_k"].isna().any():
        raise ValueError(f"{model}: a counted day has no fitted level")
    return days, int(cells.sum())


def year_means(cfg: "Settings", model: str, days: pd.DataFrame, inside: np.ndarray):
    """Mean deviation, season mean and number of days per pixel over a year's counted days.

    Streams the days; the means are NaN where a pixel has fewer than maps.min_days days.
    """
    dev_sum, t_sum = np.zeros(inside.shape), np.zeros(inside.shape)
    n = np.zeros(inside.shape, np.uint8)
    for op, level in zip(days["overpass"], days["level_k"], strict=True):
        t = read_map(cfg, model, op)
        ok = np.isfinite(t) & inside
        t0 = np.where(ok, t, 0.0)
        t_sum += t0
        dev_sum += t0 - level * ok
        n += ok
    has = n >= cfg.maps.min_days
    dev = np.divide(dev_sum, n, out=np.full(inside.shape, np.nan), where=has)
    mean = np.divide(t_sum, n, out=np.full(inside.shape, np.nan), where=has)
    return dev.astype(np.float32), mean.astype(np.float32), n


def extremes(dev: np.ndarray, share: float) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Pixels among the warmest and the coolest share of the pixels with a value."""
    lo, hi = np.quantile(dev[np.isfinite(dev)], [share, 1 - share])
    return dev >= hi, dev <= lo, [round(float(lo), 3), round(float(hi), 3)]


def by_group(values: np.ndarray, has: np.ndarray, weights: np.ndarray, f: int) -> np.ndarray:
    """Area-weighted mean of `values` over the pixels in `has`, per group.

    Each 100 m cell enters with its mean over those pixels, weighted by the group's share of
    the cell times the number of those pixels (block sums via grid.block_count).
    """
    total = grid.block_count(np.where(has, values, 0.0), f)
    area = weights * grid.block_count(has, f)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (weights * total).sum((1, 2)) / area.sum((1, 2))


def group_area_ha(cfg: "Settings", has: np.ndarray, weights: np.ndarray, f: int) -> np.ndarray:
    """Area of each group over the pixels in `has`, in ha."""
    pixel_ha = cfg.grid.fine_m**2 / 1e4
    return (weights * grid.block_count(has, f)).sum((1, 2)) * pixel_ha


def write(cfg: "Settings", model: str, name: str, data: np.ndarray) -> None:
    """One series raster on the 10 m grid: float32 with NaN, or small integers."""
    nodata = np.nan if data.dtype.kind == "f" else None
    landsat.write(cfg, cfg.paths.series(model) / f"{name}.tif", data, cfg.grid.fine_m, nodata)


def day_counts(days: pd.DataFrame) -> dict[int, int]:
    """Counted days per year of the period that has map days."""
    return {int(y): int(c) for y, c in days.groupby("year")["counts"].sum().items()}


def series(cfg: "Settings", model: str, overpasses: pd.DataFrame, inside: np.ndarray) -> dict:
    """All outputs of one map model; returns its counts."""
    f = cfg.grid.cell_m // cfg.grid.fine_m
    city = grid.block_count(inside, f) == f * f  # 100 m cells wholly inside Berlin
    days, n_fit = day_levels(cfg, model, overpasses, city)
    tables = cfg.paths.results / "series"
    tables.mkdir(parents=True, exist_ok=True)
    days.to_csv(tables / f"{model}_day_levels.csv", index=False)

    dev_total = np.zeros(inside.shape)
    years, warm, cool = (np.zeros(inside.shape, np.uint8) for _ in range(3))
    vintages = cfg.static.vintages["urban_structure"]
    groups = pd.DataFrame({"group": GROUPS})
    no_days, no_values, pixels, cutoffs = [], [], {}, {}
    for year in cfg.period.years:
        counted = days[(days["year"] == year) & days["counts"]]
        if counted.empty:
            no_days.append(year)
            continue
        dev, mean, n = year_means(cfg, model, counted, inside)
        for name, data in (("deviation", dev), ("days", n), ("mean", mean)):
            write(cfg, model, f"{name}_{year}", data)
        has = np.isfinite(dev)
        pixels[year] = int(has.sum())
        if not has.any():
            no_values.append(year)
            continue
        hot, cold, cutoffs[year] = extremes(dev, cfg.maps.extreme_share)
        dev_total += np.where(has, dev, 0.0)
        years += has
        warm += hot
        cool += cold
        weights = shares(cfg, pick(vintages, year))
        groups[f"deviation_{year}"] = by_group(dev, has, weights, f)
        step(f"{model} {year}: {len(counted)} days, {has.sum()} pixels, cutoffs {cutoffs[year]}")
    if not years.any():
        raise ValueError(f"{model}: no year has a pixel with a yearly value")

    seen = years > 0
    mean_dev = np.where(seen, dev_total / np.maximum(years, 1), np.nan).astype(np.float32)
    write(cfg, model, "deviation_mean", mean_dev)
    for name, data in (("years", years), ("warm_years", warm), ("cool_years", cool)):
        write(cfg, model, name, data)
    weights = shares(cfg, pick(vintages, max(cutoffs)))  # persistence on the latest vintage
    groups["area_ha"] = group_area_ha(cfg, seen, weights, f)
    for name, often in (("warm", warm), ("cool", cool)):
        persistent = seen & (2 * often.astype(int) >= years)  # in at least half of its years
        groups[f"{name}_share"] = by_group(persistent.astype(float), seen, weights, f)
    groups[groups["area_ha"] > 0].to_csv(tables / f"{model}_groups.csv", index=False)
    return {
        "map_days": len(days),
        "city_cells": int(city.sum()),
        "fit_cells": n_fit,
        "counted_days_per_year": day_counts(days),
        "years_without_counted_day": no_days,
        "years_without_values": no_values,
        "pixels_with_value_per_year": pixels,
        "extreme_cutoffs_k_per_year": cutoffs,
        "pixels_with_mean": int(seen.sum()),
        "years_per_pixel_median": float(np.median(years[seen])),
    }


def run(cfg: "Settings", force: bool = False) -> None:
    """The series of every map model over the overpasses of the period."""
    if report.done(cfg, "series", force):
        return
    force = report.fresh(cfg, "series", force)
    overpasses = pd.read_parquet(cfg.paths.overpasses)
    overpasses = overpasses[overpasses["year"].isin(cfg.period.years)].sort_values("overpass")
    if overpasses.empty:
        raise ValueError(f"{cfg.paths.overpasses} has no overpass in the period")
    inside = landsat.berlin_mask(cfg, cfg.grid.fine_m)
    counts: dict = {}
    for model in models(cfg):
        done = cfg.paths.results / "series" / f"{model}_groups.csv"
        if done.exists() and not force:
            days = pd.read_csv(cfg.paths.results / "series" / f"{model}_day_levels.csv")
            counts[model] = {"skipped": "exists", "counted_days_per_year": day_counts(days)}
            step(f"{model}: exists, skipped")
            continue
        counts[model] = series(cfg, model, overpasses, inside)
    report.write(cfg, "series", counts)
