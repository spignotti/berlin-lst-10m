"""3.5 Shadow from horizon and sun: static/horizon_* -> shadows/<overpass>.tif."""

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rioxarray

from blst import grid, landsat, report
from blst.narrate import step
from blst.paths import HORIZON_LAYERS
from blst.static.raster import write
from blst.static.vintage import pick

if TYPE_CHECKING:
    from blst.settings import Settings

NODATA = 255


def shadow(horizon, azimuth: float, elevation: float) -> np.ndarray:
    """1 where the horizon towards the sun lies above the sun's elevation, 0 in sun, 255 nodata.

    horizon: (directions, rows, cols), band i looking at azimuth i * 360 / directions clockwise
    from north (anything indexable by band, e.g. a lazily read raster). The horizon at the
    sun's azimuth is interpolated linearly between the two neighbouring bands.
    """
    if elevation <= 0:
        raise ValueError(f"sun elevation {elevation} deg: no daylight, no shadow")
    n = len(horizon)
    position = (azimuth % 360) / (360 / n)
    low, frac = int(position) % n, position - math.floor(position)
    below = np.asarray(horizon[low], dtype="float32")
    above = np.asarray(horizon[(low + 1) % n], dtype="float32")
    angle = below * (1 - frac) + above * frac
    out = (angle > elevation).astype("uint8")
    out[np.isnan(angle)] = NODATA
    return out


def run(cfg: "Settings", force: bool = False) -> None:
    """Building and vegetation shadow of every overpass, from the horizon of its vintage."""
    if report.done(cfg, "shadows", force):
        return
    force = report.fresh(cfg, "shadows", force)
    overpasses = pd.read_parquet(cfg.paths.overpasses)
    if overpasses.empty:
        raise ValueError(f"{cfg.paths.overpasses} has no overpass")
    v, area = cfg.static.vintages, grid.geobox(cfg, cfg.grid.fine_m)
    inside = landsat.berlin_mask(cfg, cfg.grid.fine_m)
    shares, written = [], 0
    for op in overpasses.itertuples():
        path = cfg.paths.shadows(op.overpass)
        if path.exists() and not force:
            step(f"{op.overpass}: exists")
            continue
        vintages = (pick(v["buildings"], op.year), pick(v["vegetation"], op.year))
        bands = []
        for layer, vintage in zip(HORIZON_LAYERS, vintages, strict=True):
            horizon = rioxarray.open_rasterio(cfg.paths.static(layer, vintage), cache=False)
            bands.append(shadow(horizon, op.sun_azimuth, op.sun_elevation))
        write(path, np.stack(bands), area, nodata=NODATA)
        valid = inside & (bands[0] != NODATA)
        shares.append([b[valid].mean() if valid.any() else np.nan for b in bands])
        written += 1
        step(
            f"{op.overpass}: sun {op.sun_elevation:.0f} deg above the horizon, in building "
            f"shadow {shares[-1][0]:.1%}, in tree shadow {shares[-1][1]:.1%}"
        )
    counts = {"overpasses": len(overpasses), "written": written}
    if shares:
        mean = np.nanmean(np.array(shares), axis=0)
        counts |= {
            "mean_share_building": round(mean[0], 4),
            "mean_share_vegetation": round(mean[1], 4),
        }
    report.write(cfg, "shadows", counts)
