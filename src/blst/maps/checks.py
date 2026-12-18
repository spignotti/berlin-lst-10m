"""3.12 Map checks without a fine reference, descriptive, without thresholds.

maps/, landsat/, inputs -> results/maps/*.csv (per model and year) and maps/difference.tif:
1 agreement of the 10 x 10 mean of the map with the measurement at 100 m, beside the coarse
  value, for cells in tiles with at least and below patches.min_valid_share valid cells;
2 stability over the seeds (computed per overpass by blst maps, here summarised per year);
3 steps between neighbouring 10 m pixels across tile borders, 1 km lines and other borders;
4 plausibility: percentiles of the deviation of a pixel from its 100 m cell mean, and the
  sign of its relation within the cell to NDVI, imperviousness and building shadow;
5 the difference of the two map models (L4 - L1) per overpass and its mean as a raster;
6 detail: how much the map varies within blocks of 20, 50 and 100 m, and the share of the
  variation within a 100 m cell that is one even slope across it, beside the same share for
  the NDVI of the overpass as a field with content at 10 m.
"""

from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio

from blst import grid, inputs, report
from blst.narrate import step

if TYPE_CHECKING:
    from blst.settings import Settings, Training

Lines = list[tuple[str, int, int]]  # (kind, period, offset) in global 10 m pixels

# Check 4: expected sign of the within-cell slope of the deviation on each feature, and the
# rule for a cell with too little variation of a feature (excluded): its standard deviation
# within the cell below this value (NDVI, imperviousness share, shadow 0/1 alike).
EXPECTED_SIGN = {"ndvi": -1, "imperviousness": 1, "shadow_building": -1}
MIN_FEATURE_STD = 0.1
# Check 4: percentiles of the deviation from a histogram pooled over a year's maps.
HIST_STEP_K, HIST_LIMIT_K = 0.01, 30.0
PERCENTILES = (1, 50, 99)
# Check 6: blocks of this many 10 m pixels a side.
DETAIL_BLOCKS = (2, 5, 10)


def folder(cfg: "Settings") -> Path:
    """results/maps/, created on use."""
    path = cfg.paths.results / "maps"
    path.mkdir(parents=True, exist_ok=True)
    return path


def expand(cells: np.ndarray, factor: int = 10) -> np.ndarray:
    """100 m values repeated over their 10 x 10 pixels (last two axes); blocks of factor."""
    return np.repeat(np.repeat(cells, factor, -2), factor, -1)


def deviation(image: np.ndarray, factor: int = 10) -> np.ndarray:
    """Deviation of each 10 m pixel from the mean of its 100 m cell (last two axes).

    factor: other blocks of factor x factor pixels as cells (reference check: its own grid).
    """
    return image - expand(grid.block_mean(image, factor), factor)


def stability(seeds: np.ndarray, seed_ids: list[int]) -> dict:
    """Check 2 for one overpass, from the per-seed maps (seeds, H, W), NaN invalid.

    between_seeds_k: root mean over pixels of the variance between the seeds (ddof 1) of the
    deviation from the cell mean; spatial_k: root mean square of that deviation; their ratio;
    and the correlation of the deviation pattern between each pair of seeds.
    """
    dev = deviation(seeds)
    ok = np.isfinite(dev).all(axis=0)
    d = dev[:, ok]
    spatial = float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))
    between = float(np.sqrt(d.var(axis=0, ddof=1).mean(dtype=np.float64))) if len(d) > 1 else 0.0
    out = {"pixels": int(ok.sum()), "between_seeds_k": between, "spatial_k": spatial}
    out["ratio"] = between / spatial
    for (i, a), (j, b) in combinations(enumerate(seed_ids), 2):
        out[f"corr_{a}_{b}"] = float(np.corrcoef(d[i], d[j])[0, 1])
    return out


def border_steps(image: np.ndarray, y0: int, x0: int, lines: Lines) -> dict[str, list]:
    """[sum, number] of |steps| between neighbouring finite pixels across 100 m cell borders.

    image is at 10 m with its upper-left pixel at global pixel (y0, x0). A border lies on the
    first of `lines` that contains it, else it is of kind "cell". Pixel pairs inside a cell
    and the borders at the edge of the image are not counted.
    """
    sums = {kind: [0.0, 0] for kind in [*(k for k, _, _ in lines), "cell"]}
    for axis, origin in ((0, y0), (1, x0)):
        index = np.arange(1, image.shape[axis])  # border between pixel index - 1 and index
        index = index[(origin + index) % 10 == 0]
        kinds = np.array([_kind(origin + i, lines) for i in index], dtype=object)
        for kind, total in sums.items():
            at = index[kinds == kind]
            step = np.abs(image.take(at, axis) - image.take(at - 1, axis))
            ok = np.isfinite(step)
            total[0] += float(step[ok].sum(dtype=np.float64))
            total[1] += int(ok.sum())
    return sums


def _kind(border: int, lines: Lines) -> str:
    return next((k for k, period, offset in lines if (border - offset) % period == 0), "cell")


def map_lines(cfg: "Settings", train: "Training") -> Lines:
    """Tile borders (both lattices with shifted windows), then 1 km lines (centres if smooth)."""
    tile, block = cfg.patches.cells * 10, cfg.grid.block_m // cfg.grid.fine_m
    lines = [("tile", tile, 0)] + ([("tile", tile, tile // 2)] if train.shifted_windows else [])
    return lines + [("km", block, 0)] + ([("km", block, block // 2)] if train.smooth_coarse else [])


def tile_share(cfg: "Settings", valid: np.ndarray) -> np.ndarray:
    """Per 100 m cell, the valid share of its fixed lattice tile (outside the area: invalid)."""
    n = cfg.patches.cells
    r0, c0 = grid.offset(cfg, 100)
    h, w = valid.shape
    top, left = r0 % n, c0 % n
    padded = np.pad(valid, ((top, -(top + h) % n), (left, -(left + w) % n)))
    share = grid.block_count(padded, n) / n**2
    return np.repeat(np.repeat(share, n, 0), n, 1)[top : top + h, left : left + w]


def overpass_inputs(cfg: "Settings", overpass: str, smooth: bool) -> dict[str, np.ndarray]:
    """Target, coarse value and valid cells at 100 m, the check 4 features at 10 m (strips)."""
    n = cfg.patches.cells
    r0, c0 = grid.offset(cfg, 100)
    h, w = grid.shape(cfg, 100)
    starts = [r0, *range((r0 // n + 1) * n, r0 + h, n)]
    parts = [
        inputs.compose(
            cfg, overpass, top, c0, (bottom - top, w), list(EXPECTED_SIGN), smooth=smooth
        )
        for top, bottom in zip(starts, [*starts[1:], r0 + h], strict=True)
    ]
    return {
        "target": np.concatenate([p.target for p in parts]),
        "coarse": np.concatenate([grid.block_mean(p.coarse, 10) for p in parts]),
        "valid": np.concatenate([p.valid for p in parts]),
        "features": np.concatenate([p.channels for p in parts], axis=1),
    }


def read_map(cfg: "Settings", model: str, overpass: str) -> np.ndarray | None:
    """Band 1 (mean over the seeds) of a map, None if the overpass has no map."""
    path = cfg.paths.map(model, overpass)
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        return src.read(1)


def agreement(cfg: "Settings", image: np.ndarray, data: dict) -> list[dict]:
    """Check 1 for one map: errors of the map and the coarse value, by the tile's valid share."""
    cell = grid.block_mean(image, 10)
    share = cfg.patches.min_valid_share
    full = tile_share(cfg, data["valid"]) >= share
    rows = []
    for label, part in ((f"at_least_{share:g}", full), (f"below_{share:g}", ~full)):
        part = part & np.isfinite(cell)
        if part.any():
            e_map = (cell - data["target"])[part].astype(np.float64)
            e_coarse = (data["coarse"] - data["target"])[part].astype(np.float64)
            rows.append(
                {"tiles": label, "cells": int(part.sum())}
                | {"mae_map": np.abs(e_map).mean(), "mae_coarse": np.abs(e_coarse).mean()}
                | {"bias_map": e_map.mean(), "bias_coarse": e_coarse.mean()}
            )
    return rows


def histogram(values: np.ndarray) -> np.ndarray:
    """Counts of the values in bins of HIST_STEP_K over +-HIST_LIMIT_K (ends clipped)."""
    bins = int(round(2 * HIST_LIMIT_K / HIST_STEP_K)) + 1
    index = np.clip(np.round(values / HIST_STEP_K).astype(np.int64) + bins // 2, 0, bins - 1)
    return np.bincount(index, minlength=bins)


def percentiles(counts: np.ndarray) -> dict[str, float]:
    """PERCENTILES of a histogram of histogram()."""
    cumulative = np.cumsum(counts) / counts.sum()
    centre = (np.arange(len(counts)) - len(counts) // 2) * HIST_STEP_K
    return {f"p{q}": float(centre[np.searchsorted(cumulative, q / 100)]) for q in PERCENTILES}


def slopes(dev: np.ndarray, features: np.ndarray, factor: int = 10) -> dict[str, list[int]]:
    """Check 4 within the cells: [cells with enough variation, cells with the expected sign].

    factor: cells of factor x factor pixels, as in deviation.
    """
    out = {}
    for name, feature in zip(EXPECTED_SIGN, features, strict=True):
        f = deviation(feature, factor)
        var = grid.block_mean(f * f, factor)
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = grid.block_mean(f * dev, factor) / var
        counted = np.isfinite(slope) & (np.sqrt(var) >= MIN_FEATURE_STD)
        expected = counted & (np.sign(slope) == EXPECTED_SIGN[name])
        out[name] = [int(counted.sum()), int(expected.sum())]
    return out


def detail(image: np.ndarray, ndvi: np.ndarray) -> dict[str, list[float]]:
    """Check 6 for one map: [sum, number] per measure, to be pooled over a year's maps.

    rms_<f>0m: squared deviation of a pixel from the mean of its block of f x f pixels;
    slope and slope_ndvi: per 100 m cell complete in the map, the squared deviation from the
    cell mean explained by a plane fitted in the cell, and the whole of it.
    """
    out = {}
    for factor in DETAIL_BLOCKS:
        square = deviation(image, factor).astype(np.float64) ** 2
        ok = np.isfinite(square)
        out[f"rms_{factor}0m"] = [float(square[ok].sum()), int(ok.sum())]
    fields = {"slope": deviation(image), "slope_ndvi": deviation(ndvi)}
    complete = np.isfinite(grid.block_mean(fields["slope"] + fields["slope_ndvi"], 10))
    for name, dev in fields.items():
        h, w = dev.shape
        cells = dev.astype(np.float64).reshape(h // 10, 10, w // 10, 10).swapaxes(1, 2)[complete]
        plane, whole = grid.even_slope(cells)
        out[name] = [float(plane.sum()), float(whole.sum())]
    return out


def run(cfg: "Settings", force: bool = False) -> None:
    """All six checks over the maps of every overpass, one overpass at a time."""
    from blst.maps.infer import models, training, write  # infer imports this module

    if report.done(cfg, "map-checks", force):
        return
    runs = models(cfg)
    if len(runs) != 2:
        raise ValueError(f"the difference needs two map models, got {list(runs)}")
    train = {m: training(r) for m, r in runs.items()}
    overpasses = pd.read_parquet(cfg.paths.overpasses, columns=["overpass", "year"])
    agree, diffs, steps, hist, plaus, fine = [], [], {}, {}, {}, {}
    a, b = runs
    diff_sum = diff_count = None
    for op, year in overpasses.itertuples(index=False):
        maps = {m: image for m in runs if (image := read_map(cfg, m, op)) is not None}
        if not maps:
            continue
        data = {s: overpass_inputs(cfg, op, s) for s in {train[m].smooth_coarse for m in maps}}
        for m, image in maps.items():
            d = data[train[m].smooth_coarse]
            agree += [
                {"model": m, "year": year, "overpass": op} | r for r in agreement(cfg, image, d)
            ]
            y0, x0 = (10 * v for v in grid.offset(cfg, 100))
            for kind, (s, k) in border_steps(image, y0, x0, map_lines(cfg, train[m])).items():
                total = steps.setdefault((m, year, kind), [0.0, 0])
                total[0], total[1] = total[0] + s, total[1] + k
            dev = deviation(image)
            ok = np.isfinite(dev)
            hist[m, year] = hist.get((m, year), 0) + histogram(dev[ok])
            for name, (k, e) in slopes(dev, d["features"]).items():
                total = plaus.setdefault((m, year, name), [0, 0])
                total[0], total[1] = total[0] + k, total[1] + e
            for name, (s, k) in detail(image, d["features"][0]).items():
                total = fine.setdefault((m, year, name), [0.0, 0.0])
                total[0], total[1] = total[0] + s, total[1] + k
        if len(maps) == 2:
            d = (maps[a] - maps[b]).astype(np.float64)
            ok = np.isfinite(d)
            if diff_sum is None:
                diff_sum, diff_count = np.zeros(d.shape), np.zeros(d.shape, np.int32)
            diff_sum[ok] += d[ok]
            diff_count += ok
            p = np.percentile(d[ok], PERCENTILES)
            diffs.append(
                {"overpass": op, "year": year, "pixels": int(ok.sum()), "mean": d[ok].mean()}
                | {"std": d[ok].std()}
                | {f"p{q}": v for q, v in zip(PERCENTILES, p, strict=True)}
            )
        step(f"map-checks: {op} {', '.join(maps)}")
    if not agree:
        raise ValueError("no map to check")
    tables = {
        "agreement": _agreement_table(pd.DataFrame(agree)),
        "stability": _stability_table(cfg, pd.DataFrame(agree)),
        "edges": _edges_table(steps),
        "plausibility": _plausibility_table(hist, plaus),
        "difference": pd.DataFrame(diffs).assign(models=f"{a}-{b}"),
        "detail": _detail_table(fine),
    }
    out = folder(cfg)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.5g")
    if diff_sum is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(diff_count > 0, diff_sum / diff_count, np.nan)
        write(cfg, cfg.paths.map_difference, np.stack([mean, diff_count]))
    report.write(cfg, "map-checks", _counts(tables, out))


def _agreement_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean over the overpass days per model, year and tile class."""
    keys = ["model", "year", "tiles"]
    values = ["mae_map", "mae_coarse", "bias_map", "bias_coarse"]
    grouped = rows.groupby(keys)
    return (
        grouped[values]
        .mean()
        .join(grouped.size().rename("n_days"))
        .join(grouped["cells"].sum())
        .reset_index()
    )


def _stability_table(cfg: "Settings", maps: pd.DataFrame) -> pd.DataFrame:
    """Per-overpass numbers of blst maps, averaged per model and year; one row per map."""
    path = folder(cfg) / "stability_overpasses.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path} (written by blst maps)")
    table = pd.read_csv(path)
    have = set(zip(table["model"], table["overpass"], strict=True))
    checked = set(zip(maps["model"], maps["overpass"], strict=True))
    if missing := checked - have:
        raise ValueError(f"{len(missing)} maps without stability numbers, e.g. {min(missing)}")
    table = table[[k in checked for k in zip(table["model"], table["overpass"], strict=True)]]
    values = [c for c in table.columns if c in ("ratio", "between_seeds_k", "spatial_k")]
    values += [c for c in table.columns if c.startswith("corr_")]
    grouped = table.groupby(["model", "year"])
    return grouped[values].mean().join(grouped.size().rename("n_days")).reset_index()


def _edges_table(steps: dict) -> pd.DataFrame:
    """Mean step per kind of border, and its ratio to the step at other cell borders."""
    table = pd.DataFrame(
        [
            {"model": m, "year": y, "kind": k, "pairs": n, "mean_step_k": s / n}
            for (m, y, k), (s, n) in steps.items()
            if n
        ]
    )
    cell = table[table.kind == "cell"].set_index(["model", "year"])["mean_step_k"]
    base = cell.reindex(pd.MultiIndex.from_frame(table[["model", "year"]])).to_numpy()
    return table.assign(ratio_to_cell=table["mean_step_k"].to_numpy() / base)


def _plausibility_table(hist: dict, plaus: dict) -> pd.DataFrame:
    """Percentiles of the deviation and the shares of cells with the expected sign."""
    rows = []
    for (m, y), counts in hist.items():
        row = {"model": m, "year": y, "pixels": int(counts.sum())} | percentiles(counts)
        for name in EXPECTED_SIGN:
            k, e = plaus[m, y, name]
            row |= {f"{name}_cells": k, f"{name}_expected_share": e / k if k else np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def _detail_table(fine: dict) -> pd.DataFrame:
    """Variation within blocks (K) and the share of an even slope, per model and year."""
    table = pd.Series({k: s / n for k, (s, n) in fine.items()}).unstack()
    rms = [c for c in table.columns if c.startswith("rms_")]
    table[rms] = np.sqrt(table[rms])
    names = {"slope": "slope_share", "slope_ndvi": "slope_share_ndvi"}
    return table.rename(columns=names).rename_axis(["model", "year"]).reset_index()


def _counts(tables: dict, out: Path) -> dict:
    """Headline numbers per model, over all years."""
    agree, edges, plaus = tables["agreement"], tables["edges"], tables["plausibility"]
    counts = {"maps": tables["stability"].groupby("model")["n_days"].sum().astype(int).to_dict()}
    for m in agree["model"].unique():
        a = agree[agree.model == m].groupby("tiles")
        counts[f"{m} mae_map / mae_coarse"] = {
            t: f"{g.mae_map.mean():.3f} / {g.mae_coarse.mean():.3f} K" for t, g in a
        }
        s = tables["stability"][tables["stability"].model == m]
        counts[f"{m} stability ratio"] = round(float(s["ratio"].mean()), 3)
        e = edges[edges.model == m].groupby("kind")["ratio_to_cell"].mean()
        counts[f"{m} step ratio to cell borders"] = e.round(3).to_dict()
        p = plaus[plaus.model == m]
        counts[f"{m} expected sign share"] = {
            n: round(float(p[f"{n}_expected_share"].mean()), 3) for n in EXPECTED_SIGN
        }
        f = tables["detail"][tables["detail"].model == m]
        counts[f"{m} share of an even slope within a cell, map / ndvi"] = (
            f"{f.slope_share.mean():.3f} / {f.slope_share_ndvi.mean():.3f}"
        )
    d = tables["difference"]
    if len(d):
        counts["difference mean over overpasses"] = round(float(d["mean"].mean()), 3)
    return counts | {"results": str(out)}
