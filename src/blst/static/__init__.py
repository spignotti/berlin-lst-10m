"""3.4 Static layers per vintage: raw/ geoportal -> static/<layer>_<vintage>.tif.

The surface models (terrain plus buildings or vegetation) are built on the area widened by the
horizon radius and kept in memory only; every written layer is cut back to the area.
"""

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rasterio
from odc.geo.geobox import GeoBox

from blst import grid, landsat, report
from blst.narrate import step
from blst.sources import geoportal
from blst.static import buildings, horizon, imperviousness, svf, vegetation
from blst.static.raster import crop, from_fine, profile, surface_geobox, write
from blst.static.vintage import pick

if TYPE_CHECKING:
    from blst.settings import Settings


def terrain(cfg: "Settings", vintage: int, gbox: GeoBox) -> np.ndarray:
    """Terrain height at 10 m: mean of the 1 m DGM, NaN where a pixel is missing."""
    with rasterio.open(geoportal.terrain(cfg, vintage)) as src:
        factor = round(gbox.resolution.x / src.res[0])
        (mean,) = from_fine(src, gbox, factor, lambda b: (b.mean(axis=(1, 3)),))
    return mean


def stats(a: np.ndarray, inside: np.ndarray) -> dict:
    """Min, median, max and NaN share of a layer inside Berlin, for the report."""
    a = a[inside]
    finite = a[np.isfinite(a)]
    q = np.percentile(finite, [0, 50, 100]) if finite.size else [np.nan] * 3
    return {
        "min": round(float(q[0]), 3),
        "median": round(float(q[1]), 3),
        "max": round(float(q[2]), 3),
        "nan_share": round(1 - finite.size / a.size, 4),
    }


def write_horizon(
    cfg: "Settings", path: Path, dsm: np.ndarray, area: GeoBox, inside: np.ndarray
) -> dict:
    """Write the horizon of a surface model band by band; stats of the mean over directions."""
    n = cfg.static.horizon_directions
    radius = round(cfg.static.horizon_radius_m / cfg.grid.fine_m)
    total = np.zeros(area.shape, "float64")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.tif")
    with rasterio.open(part, "w", **profile(area, n, "float32", np.nan)) as dst:
        for i in range(n):
            band = crop(cfg, horizon.band(dsm, i * 360 / n, radius, cfg.grid.fine_m))
            dst.write(band, i + 1)
            total += band
    part.replace(path)
    return stats(total / n, inside)


def run(cfg: "Settings", force: bool = False) -> None:
    """Write every static layer of every configured vintage."""
    if report.done(cfg, "static", force):
        return
    force = report.fresh(cfg, "static", force)
    v, paths = cfg.static.vintages, cfg.paths
    surface, area = surface_geobox(cfg), grid.geobox(cfg, cfg.grid.fine_m)
    inside = landsat.berlin_mask(cfg, cfg.grid.fine_m)
    counts: dict = {"area_pixels": area.shape[0] * area.shape[1]}
    terrains: dict[int, np.ndarray] = {}
    vegetation_dsms: dict[int, np.ndarray] = {}

    def todo(layers: tuple[str, ...], vintage: int) -> bool:
        missing = force or not all(paths.static(n, vintage).exists() for n in layers)
        if not missing:
            step(f"{'/'.join(layers)} {vintage}: exists")
        return missing

    def save(name: str, vintage: int, layer: np.ndarray) -> None:
        write(paths.static(name, vintage), crop(cfg, layer), area)
        counts[f"{name}_{vintage}"] = stats(crop(cfg, layer), inside)

    def terrain_for(vintage: int) -> np.ndarray:
        t = pick(v["terrain"], vintage)
        if t not in terrains:
            terrains[t] = terrain(cfg, t, surface)
            counts[f"terrain_{t}"] = stats(crop(cfg, terrains[t]), inside)
        return terrains[t]

    def vegetation_dsm(vintage: int) -> np.ndarray:
        """Terrain plus the highest vegetation pixel; writes the two vegetation layers."""
        if vintage not in vegetation_dsms:
            mean, top, canopy = vegetation.layers(cfg, vintage, surface)
            if todo(("vegetation_height", "canopy_cover"), vintage):
                save("vegetation_height", vintage, mean)
                save("canopy_cover", vintage, canopy)
            ground = terrain_for(vintage)
            vegetation_dsms[vintage] = np.where(top > 0, ground + top, ground)
        return vegetation_dsms[vintage]

    for vintage in v["vegetation"]:
        if todo(("vegetation_height", "canopy_cover", "horizon_vegetation"), vintage):
            t0 = time.perf_counter()
            dsm = vegetation_dsm(vintage)
            path = paths.static("horizon_vegetation", vintage)
            counts[f"horizon_vegetation_{vintage}"] = write_horizon(cfg, path, dsm, area, inside)
            step(f"vegetation {vintage}: {time.perf_counter() - t0:.0f} s")

    for vintage in v["buildings"]:
        if todo(("building_height", "building_cover", "svf", "horizon_building"), vintage):
            t0 = time.perf_counter()
            height, cover, top, units = buildings.layers(cfg, vintage, surface)
            ground = terrain_for(vintage)
            building_dsm = np.where(top > 0, ground + top, ground)
            combined = np.fmax(building_dsm, vegetation_dsm(pick(v["vegetation"], vintage)))
            save("building_height", vintage, height)
            save("building_cover", vintage, cover)
            save("svf", vintage, svf.svf(cfg, combined))
            path = paths.static("horizon_building", vintage)
            counts[f"horizon_building_{vintage}"] = write_horizon(
                cfg, path, building_dsm, area, inside
            )
            counts[f"building_units_{vintage}"] = units
            step(f"buildings {vintage}: {units} units, {time.perf_counter() - t0:.0f} s")

    for vintage in v["imperviousness"]:
        if todo(("imperviousness",), vintage):
            layer, filled = imperviousness.layer(cfg, vintage, area)
            write(paths.static("imperviousness", vintage), layer, area)
            counts[f"imperviousness_{vintage}"] = stats(layer, inside) | filled
            step(f"imperviousness {vintage}: written")

    counts["files"] = len(list((paths.root / "static").glob("*.tif")))
    report.write(cfg, "static", counts)
