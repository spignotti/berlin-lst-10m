"""Stage 14 in the demo (reference_check.synthetic): a synthetic reference with a known pattern.

Never touches delivered data: the scenes go to reference/synthetic/ under the sensor name
`synthetic`, their results to results/reference_synthetic/. A scene is the Landsat target of a
demo day plus NDVI_K and SHADOW_K times the deviation of NDVI and building shadow from their
100 m cell mean, area-averaged to a 30 m grid off the pipeline grid, plus noise, acquired
HOURS_BEFORE before the overpass. The constants are the known pattern, not method values.
"""

from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rasterio
from affine import Affine

from blst import grid
from blst.maps import checks, infer
from blst.maps.reference.compare import FEATURES, area_mean
from blst.narrate import step
from blst.paths import REFERENCE_SCENE_COLUMNS
from blst.sources import stac

if TYPE_CHECKING:
    from blst.settings import Settings

SENSOR = "synthetic"
DAYS = 2
HOURS_BEFORE = 1
NDVI_K = -4.0  # K per unit of NDVI above its 100 m cell mean
SHADOW_K = -2.0  # K in building shadow, against the cell mean
NOISE_K = 0.3  # independent per 30 m pixel
SHIFT_M = (7.0, 13.0)  # grid origin moved east and south off the pipeline grid
INSET_M = 1000.0  # footprint: the area less this margin


def write(cfg: "Settings", force: bool) -> None:
    """The synthetic scenes and their scenes.csv under reference/synthetic/ (UTM 33N)."""
    folder = cfg.paths.reference_synthetic
    table = folder / "scenes.csv"
    if table.exists() and not force:
        step(f"reference-check: {table} exists")
        return
    rng = np.random.default_rng(cfg.evaluate.seed)
    rows = []
    for op in days(cfg).itertuples():
        values, affine = scene(cfg, op.overpass, rng)
        path = folder / f"{op.datetime_utc:%Y%m%d}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        profile = dict(driver="GTiff", height=values.shape[0], width=values.shape[1], count=1)
        profile |= dict(dtype="float32", crs=stac.SAME_AS_GRID, transform=affine, nodata=np.nan)
        with rasterio.open(path, "w", **profile, compress="deflate") as dst:
            dst.write(values.astype(np.float32)[None])
        when = op.datetime_utc - timedelta(hours=HOURS_BEFORE)
        rows.append(
            {"file": str(path.relative_to(cfg.paths.reference))}
            | {"datetime_utc": when.isoformat(), "sensor": SENSOR}
        )
        share = np.isfinite(values).mean()
        step(f"reference-check: synthetic scene from {op.overpass}, {share:.1%} valid")
    pd.DataFrame(rows, columns=list(REFERENCE_SCENE_COLUMNS)).to_csv(table, index=False)


def days(cfg: "Settings") -> pd.DataFrame:
    """The DAYS overpasses (one per date) with maps of every model and the most valid cells."""
    table = pd.read_parquet(cfg.paths.overpasses)
    variants = list(infer.models(cfg))
    table = table[[all(cfg.paths.map(v, o).exists() for v in variants) for o in table.overpass]]
    table = table.assign(cells=[int(infer.read_valid(cfg, o).sum()) for o in table.overpass])
    table = table.sort_values("cells", ascending=False).drop_duplicates("date").head(DAYS)
    if len(table) < DAYS:
        raise ValueError(f"synthetic reference: {len(table)} overpass days with maps")
    return table.sort_values("datetime_utc")


def scene(cfg: "Settings", overpass: str, rng: np.random.Generator) -> tuple:
    """Values (K, NaN invalid) and transform of one synthetic scene."""
    data = checks.overpass_inputs(cfg, overpass, smooth=False)
    ndvi, shadow = (data["features"][FEATURES.index(n)] for n in ("ndvi", "shadow_building"))
    truth = checks.expand(data["target"]) + NDVI_K * checks.deviation(ndvi)
    truth = truth + SHADOW_K * checks.deviation(shadow)
    west, south, east, north = cfg.area.bounds
    size = cfg.reference_check.grid_m
    x0, y0 = west + INSET_M + SHIFT_M[0], north - INSET_M - SHIFT_M[1]
    shape = (int((y0 - south - INSET_M) // size), int((east - INSET_M - x0) // size))
    affine = Affine(size, 0, x0, 0, -size, y0)
    box = grid.geobox(cfg, cfg.grid.fine_m)
    values = area_mean(truth, box.transform, cfg.grid.crs, affine, shape, cfg.grid.crs)
    return values + rng.normal(0, NOISE_K, shape), affine
