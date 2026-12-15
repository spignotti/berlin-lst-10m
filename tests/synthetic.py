"""A tiny, self-consistent data tree in the formats of blst.paths, for tests and the demo chain.

Writes what the stages up to the shadows would write: overpasses.parquet, landsat/,
sentinel2/, static/ (every layer and vintage of the config), weather.parquet, shadows/ and
urban_structure/. The fields are smooth random surfaces; the 10 m land surface temperature is
a fixed function of them, so a model can learn something. Some overpasses carry a cloud hole
(Landsat and Sentinel-2 slightly offset), and one corner of the area has no static data.

Run: uv run python tests/synthetic.py --config config/demo.yaml --config <override with data:>
"""

import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter, zoom

from blst import grid
from blst.channels import BANDS
from blst.paths import HORIZON_LAYERS, STATIC_LAYERS, WEATHER_COLUMNS, overpass_id
from blst.settings import Settings, load
from blst.urban_structure import GROUPS

SOURCE = {  # static layer -> source of its vintages (as in blst.inputs)
    "building_height": "buildings",
    "building_cover": "buildings",
    "svf": "buildings",
    "horizon_building": "buildings",
    "vegetation_height": "vegetation",
    "canopy_cover": "vegetation",
    "horizon_vegetation": "vegetation",
    "imperviousness": "imperviousness",
}


def make_tree(cfg: Settings, seed: int = 0, per_year: int = 3) -> None:
    """Write the synthetic inputs of every stage before patches under cfg.paths.root."""
    rng = np.random.default_rng(seed)
    h, w = grid.shape(cfg, 10)
    field = _Fields(rng, h, w)
    outside = np.zeros((h, w), bool)
    outside[-150:, -150:] = True  # a corner without static data ("outside Berlin")
    base = _static_base(field)
    for layer in STATIC_LAYERS:
        for v, vintage in enumerate(cfg.static.vintages[SOURCE[layer]]):
            values = base[layer] * (1 + 0.02 * v)  # vintages differ a little
            if layer in ("building_cover", "canopy_cover", "imperviousness", "svf"):
                values = np.clip(values, 0, 1)
            _write(cfg, cfg.paths.static(layer, vintage), np.where(outside, np.nan, values)[None])
    for layer in HORIZON_LAYERS:
        height = base["building_height" if layer == "horizon_building" else "vegetation_height"]
        for vintage in cfg.static.vintages[SOURCE[layer]]:
            n = cfg.static.horizon_directions
            bands = np.stack(  # whole degrees, higher towards the south
                [np.round(height * (2 - np.cos(np.radians(i * 360 / n)))) for i in range(n)]
            ).clip(0, 89)
            _write(cfg, cfg.paths.static(layer, vintage), np.where(outside, np.nan, bands))
    _urban_structure(cfg, base["imperviousness"])

    overpasses, weather = [], []
    for year in cfg.period.years:
        for i in range(per_year):
            day = date(year, cfg.period.months[i % len(cfg.period.months)], 3 + 9 * i)
            platform = ("LC08", "LC09")[i % 2]
            op = overpass_id(day, platform)
            weather.append(_weather(rng, op))
            cloud = i == 1  # one overpass per year with a cloud hole
            _overpass_images(cfg, rng, field, base, outside, op, weather[-1], cloud)
            overpasses.append(_overpass_row(op, day, platform, year, cloud))
    root = cfg.paths
    pd.DataFrame(overpasses).to_parquet(root.overpasses, index=False)
    pd.DataFrame(weather, columns=list(WEATHER_COLUMNS)).to_parquet(root.weather, index=False)


class _Fields:
    """Smooth random fields of zero mean and unit standard deviation."""

    def __init__(self, rng: np.random.Generator, h: int, w: int):
        self.rng, self.shape = rng, (h, w)

    def __call__(self, sigma: float) -> np.ndarray:
        # Wide fields are drawn on a coarser grid and interpolated: same look, far faster.
        k = max(1, int(sigma // 3))
        h, w = self.shape
        noise = self.rng.standard_normal((h // k + 2, w // k + 2))
        f = zoom(gaussian_filter(noise, sigma / k), k, order=1)[:h, :w]
        return ((f - f.mean()) / f.std()).astype(np.float32)


def _static_base(field: _Fields) -> dict[str, np.ndarray]:
    urban = 1 / (1 + np.exp(-1.5 * field(30)))
    cover = np.clip(0.8 * urban + 0.1 * field(8), 0, 1)
    canopy = np.clip(0.7 * (1 - urban) + 0.1 * field(8), 0, 1)
    return {
        "imperviousness": urban,
        "building_cover": cover,
        "building_height": cover * (12 + 4 * field(20)).clip(3),
        "canopy_cover": canopy,
        "vegetation_height": canopy * 15,
        "svf": np.clip(1 - 0.6 * cover - 0.3 * canopy, 0, 1),
    }


def _overpass_images(cfg, rng, field, base, outside, op, weather, cloud) -> None:
    h, w = field.shape
    veg = np.clip(1 - base["imperviousness"] + 0.05 * field(5), 0, 1)
    yy, xx = np.mgrid[:h, :w]
    lake = (yy - h * 0.3) ** 2 + (xx - w * 0.6) ** 2 < 120**2
    refl = {
        "B02": 0.04 + 0.06 * (1 - veg),
        "B03": 0.06 + 0.05 * (1 - veg),
        "B04": 0.05 + 0.12 * (1 - veg),
        "B08": np.where(lake, 0.02, 0.12 + 0.35 * veg),
        "B11": np.where(lake, 0.01, 0.25 - 0.08 * veg),
        "B12": np.where(lake, 0.01, 0.20 - 0.10 * veg),
    }
    shadow_b = (base["building_cover"] + 0.3 * field(3) > 0.7).astype(np.uint8)
    shadow_v = (base["canopy_cover"] + 0.3 * field(3) > 0.7).astype(np.uint8)
    t10 = (
        weather["t2m"]
        + 4
        + 10 * base["imperviousness"]
        - 6 * veg
        + 3 * base["building_cover"]
        - 2 * shadow_b
        - 1.5 * shadow_v
        + 0.003 * (weather["ssrd"] - 700)
        + 2 * field(200)  # day-specific variation at the kilometre scale
        - 8 * lake
    )
    lst = grid.block_mean(t10, 10) + 0.1 * rng.standard_normal((h // 10, w // 10))
    s2 = np.stack([np.round(refl[b] * 10_000) for b in BANDS]).astype(np.uint16)
    if cloud:  # a cloud hole of 1.5 km radius, Sentinel-2 offset by 200 m
        cy, cx = h * 0.65, w * 0.3
        lst[((yy - cy) ** 2 + (xx - cx) ** 2 < 150**2)[5::10, 5::10]] = np.nan
        s2[:, (yy - cy - 20) ** 2 + (xx - cx) ** 2 < 150**2] = 65535
    shadows = np.where(outside, 255, np.stack([shadow_b, shadow_v])).astype(np.uint8)
    _write(cfg, cfg.paths.landsat(op), lst[None].astype(np.float32), res=100)
    _write(cfg, cfg.paths.sentinel2(op), s2)
    _write(cfg, cfg.paths.shadows(op), shadows)


def _weather(rng: np.random.Generator, op: str) -> dict:
    return {
        "overpass": op,
        "t2m": 288 + 10 * rng.random(),
        "ssrd": 600 + 200 * rng.random(),
        "wind": 1 + 4 * rng.random(),
        "precip_48h": float(rng.choice([0.0, 0.0, 2.5, 12.0])),
        "ssrd_72h_mean": 250 + 100 * rng.random(),
    }


def _overpass_row(op: str, day: date, platform: str, year: int, cloud: bool) -> dict:
    return {
        "overpass": op,
        "date": day,
        "datetime_utc": datetime(day.year, day.month, day.day, 10, 0, tzinfo=UTC),
        "platform": platform,
        "landsat_items": [
            f"{platform}_L2SP_193023_{day:%Y%m%d}",
            f"{platform}_L2SP_193024_{day:%Y%m%d}",
        ],
        "sun_azimuth": 150.0,
        "sun_elevation": 55.0,
        "s2_acquisition": f"{day + timedelta(days=1):%Y%m%d}_S2B",
        "s2_items": [f"S2B_MSIL2A_{day:%Y%m%d}_T33UUU"],
        "gap_days": 1.0,
        "joint_clear_share": 0.8 if cloud else 1.0,
        "year": year,
    }


def _urban_structure(cfg: Settings, urban: np.ndarray) -> None:
    """Group shares per 100 m cell: dense groups where urban, park and forest elsewhere."""
    u = grid.block_mean(urban, 10)
    r0, c0 = grid.offset(cfg, 100)
    rows, cols = np.indices(u.shape)
    shares = {g: np.zeros(u.size, np.float32) for g in GROUPS}
    shares["dense_closed_block"] = u.ravel().astype(np.float32)
    shares["park_cemetery"] = (0.5 * (1 - u)).ravel().astype(np.float32)
    shares["forest"] = (0.5 * (1 - u)).ravel().astype(np.float32)
    table = pd.DataFrame({"row": (rows + r0).ravel(), "col": (cols + c0).ravel(), **shares})
    for vintage in cfg.static.vintages["urban_structure"]:
        path = cfg.paths.urban_structure(vintage)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)


def _write(cfg: Settings, path: Path, data: np.ndarray, res: int = 10) -> None:
    """GeoTIFF on the area at 10 m or 100 m (deflate, tiled)."""
    box = grid.geobox(cfg, res)
    if data.dtype.kind == "f":  # dyadic rounding keeps the files small
        data = (np.round(data * 1024) / 1024).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    nodata = np.nan if data.dtype.kind == "f" else None
    profile = dict(
        driver="GTiff",
        width=box.shape[1],
        height=box.shape[0],
        count=data.shape[0],
        dtype=data.dtype,
        crs=cfg.grid.crs,
        transform=box.affine,
        compress="deflate",
        zlevel=1,
        num_threads="all_cpus",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        nodata=nodata,
        predictor=3 if data.dtype.kind == "f" else 2,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)


if __name__ == "__main__":
    files = [a for flag, a in zip(sys.argv[1:], sys.argv[2:], strict=False) if flag == "--config"]
    settings = load(files)
    make_tree(settings)
    print(f"synthetic tree written to {settings.paths.root}")
