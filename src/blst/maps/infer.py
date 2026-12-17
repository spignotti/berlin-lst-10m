"""3.12 Maps, mean and spread of the seeds: runs/maps-*, inputs -> maps/<model>/*.tif.

For each map model (a variant of runs.maps) and every overpass of all years, each seed
predicts tiles of the patch size on the training lattice, also where fewer than
patches.min_valid_share of the cells are valid. Tiles at the border of the area stay on the
lattice; inputs.compose pads their outer part as invalid. With shifted windows in the frozen
training block, the lattice shifted by half a tile in both directions is predicted too and
every pixel is the mean of its two tiles, each weighted by the pixel's distance to the edge
of that tile: at a border of one lattice the other lattice carries the pixel. A pixel is
written only where its 100 m cell is valid (valid/<overpass>.tif: measurement and all
inputs valid). Every seed's map is corrected to the 1 km values it refines (blst.consistency).
Tiles go through the network in batches of maps.batch_size.

Map check 2 (stability over the seeds) needs the per-seed maps, so it is computed here while
they are in memory and written per overpass to results/maps/stability_overpasses.csv.
"""

import time
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio

from blst import consistency, grid, inputs, model, report
from blst.channels import channels
from blst.maps import checks
from blst.narrate import step

if TYPE_CHECKING:
    from blst.settings import Run, Settings, Training


def models(cfg: "Settings") -> dict[str, list["Run"]]:
    """Map runs per model (variant), seeds in order; the models in the order of runs.maps."""
    out: dict[str, list[Run]] = {}
    for r in cfg.runs.values():
        if r.stage == "maps":
            out.setdefault(r.variant, []).append(r)
    if not out:
        raise ValueError("the run list has no map runs")
    return out


def training(runs: list["Run"]) -> "Training":
    """The training block shared by the seeds of a map model."""
    if any(r.training != runs[0].training for r in runs):
        raise ValueError(f"the seeds of {runs[0].variant} were trained differently")
    return runs[0].training


def lattice(cfg: "Settings", shift: int) -> list[tuple[int, int]]:
    """Upper-left cells of the tiles that touch the area, on multiples of patches.cells + shift."""
    n = cfg.patches.cells
    r0, c0 = grid.offset(cfg, 100)
    h, w = grid.shape(cfg, 100)
    rows = range((r0 - shift) // n * n + shift, r0 + h, n)
    cols = range((c0 - shift) // n * n + shift, c0 + w, n)
    return [(r, c) for r in rows for c in cols]


def tiles(cfg: "Settings", shifted: bool) -> list[tuple[int, int]]:
    """The fixed lattice, and with shifted windows the lattice shifted by half a tile."""
    n = cfg.patches.cells
    return lattice(cfg, 0) + (lattice(cfg, n // 2) if shifted else [])


def with_cells(
    cfg: "Settings", tiles: list[tuple[int, int]], valid: np.ndarray
) -> list[tuple[int, int]]:
    """The tiles that hold a valid cell of the area."""
    n = cfg.patches.cells
    r0, c0 = grid.offset(cfg, 100)
    padded = np.pad(valid, n)  # tiles at the border reach up to n cells beyond the area
    return [
        (row, col)
        for row, col in tiles
        if padded[row - r0 + n : row - r0 + 2 * n, col - c0 + n : col - c0 + 2 * n].any()
    ]


def taper(size: int) -> np.ndarray:
    """Weight of each pixel of a tile: distance to the nearest tile edge in pixels, plus 0.5."""
    d = np.arange(size)
    edge = np.minimum(d, size - 1 - d) + 0.5
    return np.minimum.outer(edge, edge).astype(np.float32)


def mosaic(
    cfg: "Settings", tiles: Iterator[tuple[int, int, np.ndarray]], weighted: bool
) -> np.ndarray:
    """Weighted mean over the tiles covering each 10 m pixel of the area, per leading band.

    tiles yields (row, col, values) with values (bands, 10n, 10n) for the tile at that cell.
    weighted: every tile weighs its pixels by taper(); else all tiles weigh alike. A pixel
    covered by one tile only takes that tile's value; pixels without a tile are NaN.
    """
    size = cfg.patches.cells * 10
    weight = taper(size) if weighted else np.ones((size, size), np.float32)
    y0, x0 = (10 * v for v in grid.offset(cfg, 100))
    h, w = grid.shape(cfg, 10)
    total: np.ndarray | None = None
    weights = np.zeros((h, w), np.float32)
    for row, col, values in tiles:
        if total is None:
            total = np.zeros((len(values), h, w), np.float32)
        y, x = 10 * row - y0, 10 * col - x0
        ys, xs = slice(max(y, 0), min(y + size, h)), slice(max(x, 0), min(x + size, w))
        inner = (slice(ys.start - y, ys.stop - y), slice(xs.start - x, xs.stop - x))
        total[:, ys, xs] += values[:, inner[0], inner[1]] * weight[inner]
        weights[ys, xs] += weight[inner]
    if total is None:
        raise ValueError("no tile was predicted")
    total /= np.where(weights > 0, weights, np.nan)
    return total


def read_valid(cfg: "Settings", overpass: str) -> np.ndarray:
    """Valid 100 m cells of the area (patches stage)."""
    with rasterio.open(cfg.paths.valid(overpass)) as src:
        return src.read(1).astype(bool)


def predict_overpass(
    cfg: "Settings",
    overpass: str,
    predictors: list[Callable],
    names: list[str],
    train: "Training",
    valid: np.ndarray,
    acquired: datetime | None = None,
    coarse: np.ndarray | None = None,
    passes: int | None = None,
) -> np.ndarray:
    """(seeds, H, W) LST at 10 m of the area in K, NaN outside valid cells.

    Each seed's field is corrected to the 1 km values (passes: default correction.passes).
    acquired and coarse as in inputs.compose (reference check: a reference scene's pseudo-overpass).

    Tiles without a valid cell are skipped. That never thins out a written pixel: a pixel of
    a valid cell lies in one tile of each lattice, and both hold that cell.
    """
    n = cfg.patches.cells
    todo = with_cells(cfg, tiles(cfg, train.shifted_windows), valid)

    def predicted() -> Iterator[tuple[int, int, np.ndarray]]:
        for i in range(0, len(todo), cfg.maps.batch_size):
            part = todo[i : i + cfg.maps.batch_size]
            windows = [
                inputs.compose(
                    cfg, overpass, row, col, n, names, acquired, coarse, train.smooth_coarse
                )
                for row, col in part
            ]
            values = np.stack([predict(windows) for predict in predictors], axis=1)
            yield from ((row, col, v) for (row, col), v in zip(part, values, strict=True))

    seeds = mosaic(cfg, predicted(), weighted=train.shifted_windows)
    seeds[:, ~np.repeat(np.repeat(valid, 10, 0), 10, 1)] = np.nan
    means, _ = inputs.coarse_blocks(cfg, overpass) if coarse is None else inputs.blocks(coarse)
    passes = cfg.correction.passes if passes is None else passes
    for i, field in enumerate(seeds):
        seeds[i] = consistency.match(field, valid, means, passes)
    return seeds


def write(cfg: "Settings", path, bands: np.ndarray) -> None:
    """Float32 GeoTIFF of the area at 10 m, NaN nodata; written aside, then moved in place."""
    box = grid.geobox(cfg, cfg.grid.fine_m)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.tif")
    profile = dict(driver="GTiff", width=box.shape[1], height=box.shape[0], count=len(bands))
    profile |= dict(dtype="float32", crs=cfg.grid.crs, transform=box.affine, nodata=np.nan)
    profile |= dict(compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(part, "w", **profile) as dst:
        dst.write(bands.astype(np.float32))
    part.replace(path)


def save_stability(cfg: "Settings", row: dict) -> None:
    """Replace the row of this model and overpass in results/maps/stability_overpasses.csv."""
    path = checks.folder(cfg) / "stability_overpasses.csv"
    table = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        keep = (old["model"] != row["model"]) | (old["overpass"] != row["overpass"])
        table = pd.concat([old[keep], table], ignore_index=True)
    table.sort_values(["model", "overpass"]).to_csv(path, index=False, float_format="%.5g")


def run(cfg: "Settings", force: bool = False) -> None:
    """Maps of every map model for every overpass of all years."""
    if report.done(cfg, "maps", force):
        return
    force = report.fresh(cfg, "maps", force)
    overpasses = pd.read_parquet(cfg.paths.overpasses, columns=["overpass", "year"])
    if overpasses.empty:
        raise ValueError(f"{cfg.paths.overpasses} lists no overpass")
    counts: dict = {"overpasses": len(overpasses)}
    for variant, runs in models(cfg).items():
        train, names = training(runs), channels(variant)
        todo = [o for o in overpasses.overpass if force or not cfg.paths.map(variant, o).exists()]
        predictors = [model.load(cfg, r.name) for r in runs] if todo else []
        written, empty, seconds = 0, [], []
        for op in todo:
            start = time.time()
            valid = read_valid(cfg, op)
            if not valid.any():
                empty.append(op)
                step(f"maps: {variant} {op} has no valid cell, no map")
                continue
            seeds = predict_overpass(cfg, op, predictors, names, train, valid)
            year = int(overpasses.year[overpasses.overpass == op].iloc[0])
            row = {"model": variant, "overpass": op, "year": year}
            save_stability(cfg, row | checks.stability(seeds, [r.seed for r in runs]))
            mean = seeds.mean(axis=0)
            spread = seeds.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
            write(cfg, cfg.paths.map(variant, op), np.stack([mean, spread]))
            seconds.append(time.time() - start)
            written += 1
            step(f"maps: {variant} {op} {int(valid.sum())} cells, {seconds[-1]:.1f} s")
        counts[variant] = {
            "seeds": [r.seed for r in runs],
            "shifted_tiles": train.shifted_windows,
            "tiles_per_overpass": len(tiles(cfg, train.shifted_windows)),
            "written": written,
            "existing": len(overpasses) - len(todo),
            "without_map": empty,  # no valid cell, hence no map: a day without valid cells
            "seconds_per_map": round(float(np.mean(seconds)), 1) if seconds else None,
        }
    report.write(cfg, "maps", counts)
