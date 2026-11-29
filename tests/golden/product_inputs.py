"""Deterministic synthetic inputs for the product golden test.

Shared by ``legacy/make_product_golden.py`` (old code) and ``test_product_parity.py`` (new code),
so both sides read byte-identical files. Only numpy, rasterio and torch are used here: the module
must not import either code base.

Layout: two scenes of one overpass (WRS rows 023 and 024, same day). Each has its own 250 x 170 px
feature stack on the canonical EPSG:25833 10 m lattice (the stacks start at the lattice origin,
as the real Berlin stacks do). Scene A is run on the window rows 0..190, scene B on rows 60..250,
so the products overlap by 130 rows. One Landsat-like 100 m array covers rows 0..22 cells and
all but the easternmost cell column, with NaN cells, flagged cells and out-of-range cells.
The feature stack has 8 bands; the model uses bands 1, 3, 4, 6 and 7.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import Affine

ORIGIN_X = 369190.0
ORIGIN_Y = 5838410.0
SCENE_A = "LC09_L2SP_193023_20240629_02_T1"
SCENE_B = "LC09_L2SP_193024_20240629_02_T1"
HEIGHT, WIDTH = 250, 170  # feature stack
BBOX_A = (0, 0, 170, 190)  # (col0, row0, width, height) of the run window
BBOX_B = (0, 60, 170, 190)
N_BANDS = 8
SELECTED = (1, 3, 4, 6, 7)
SCALER = (  # (name, transform, mean, std) per band
    ("b0", "identity", None, None),
    ("b1", "zscore", 0.5, 2.0),
    ("b2", "log1p_zscore", 1.0, 0.7),
    ("b3", "zscore", -0.2, 1.5),
    ("b4", "zscore", 0.0, 1.0),
    ("b5", "identity", None, None),
    ("b6", "zscore", 1.0, 3.0),
    ("b7", "log1p_zscore", 0.3, 0.5),
)
MODEL = {"base_width": 4, "depth": 4, "init_seed": 20261129}
TILE_PX = 160
STRIDE_PX = 160


def _transform_10(col0: int, row0: int) -> Affine:
    return Affine(10.0, 0.0, ORIGIN_X + col0 * 10.0, 0.0, -10.0, ORIGIN_Y - row0 * 10.0)


def _write(path: Path, array: np.ndarray, transform: Affine, dtype: str) -> None:
    if array.ndim == 2:
        array = array[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[1], width=array.shape[2],
        count=array.shape[0], dtype=dtype, crs="EPSG:25833", transform=transform,
    ) as dst:  # fmt: skip
        dst.write(array.astype(dtype))


def _features(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Smooth, scene-position-consistent bands with a few NaNs; plus the valid mask."""
    rng = np.random.default_rng(seed)
    rows = np.arange(HEIGHT)[:, None].astype(np.float64)
    cols = np.arange(WIDTH)[None, :].astype(np.float64)
    bands = []
    for b in range(N_BANDS):
        base = np.sin(rows / (17.0 + 3 * b) + b) + np.cos(cols / (23.0 + 2 * b) - b)
        band = 1.5 + base + 0.05 * rng.standard_normal((HEIGHT, WIDTH))
        bands.append(band)
    stack = np.stack(bands).astype(np.float32)
    stack[2, 20:30, 40:50] = np.nan  # non-finite feature pixels are zero-filled
    stack[4, 100:104, :] = np.nan
    valid = np.ones((HEIGHT, WIDTH), dtype=np.uint8)
    valid[0:12, 0:170] = 0
    valid[60:90, 100:130] = 0
    valid[170:190, 20:60] = 0
    valid[200:215, 100:140] = 0
    return stack, valid


def _landsat() -> tuple[np.ndarray, np.ndarray, Affine]:
    """100 m LST (K) and flag on cells 0..15 by 0..21; cell column 16 and rows 22+ are absent."""
    rng = np.random.default_rng(7)
    col0, row0, h, w = 0, 0, 22, 16
    rows = np.arange(h)[:, None]
    cols = np.arange(w)[None, :]
    st = 300.0 + 4.0 * np.sin(rows / 5.0) + 3.0 * np.cos(cols / 4.0) + rng.normal(0, 0.4, (h, w))
    st = st.astype(np.float32)
    flag = np.zeros((h, w), dtype=np.uint8)
    st[3:6, 4:8] = np.nan
    flag[8:11, 9:13] = 1
    st[14, 3] = 500.0  # outside the native-valid range
    st[18:21, 2:5] = np.nan
    flag[16:19, 10:14] = 4
    return (
        st,
        flag,
        Affine(100.0, 0.0, ORIGIN_X + col0 * 100.0, 0.0, -100.0, ORIGIN_Y - row0 * 100.0),
    )


def write_inputs(root: Path) -> dict[str, dict[str, str]]:
    """Write the files under ``root`` and return per-scene paths."""
    st, flag, transform_100 = _landsat()
    _write(root / "landsat" / "lst.tif", st, transform_100, "float32")
    _write(root / "landsat" / "flag.tif", flag, transform_100, "uint8")
    out: dict[str, dict[str, str]] = {}
    for scene_id, seed in ((SCENE_A, 11), (SCENE_B, 12)):
        stack, valid = _features(seed)
        transform = _transform_10(0, 0)
        _write(root / "features" / f"{scene_id}.tif", stack, transform, "float32")
        _write(root / "features" / f"{scene_id}.valid.tif", valid, transform, "uint8")
        out[scene_id] = {
            "features": str(root / "features" / f"{scene_id}.tif"),
            "feature_valid": str(root / "features" / f"{scene_id}.valid.tif"),
            "landsat_cog": str(root / "landsat" / "lst.tif"),
            "landsat_flag": str(root / "landsat" / "flag.tif"),
        }
    return out


def read_landsat(root: Path) -> tuple[np.ndarray, np.ndarray, Affine]:
    """The Landsat-like arrays and their transform, read back from the written files."""
    with rasterio.open(root / "landsat" / "lst.tif") as src:
        st, transform = src.read(1), src.transform
    with rasterio.open(root / "landsat" / "flag.tif") as src:
        flag = src.read(1)
    return st, flag, transform


def randomize_parameters(model: torch.nn.Module) -> None:
    """Replace every parameter by seeded noise of a sensible scale.

    The freshly initialised U-Net has a zero-initialised head, so its residual would be zero
    and the product would equal the prior. Noise makes the test see the whole network. Same
    seed, same parameter order, same values on both code bases.
    """
    generator = torch.Generator().manual_seed(MODEL["init_seed"])
    with torch.no_grad():
        for name, param in model.named_parameters():
            noise = torch.randn(param.shape, generator=generator)
            if param.ndim >= 2:  # conv weights: He scale
                fan_in = int(np.prod(param.shape[1:]))
                param.copy_(noise * (2.0 / fan_in) ** 0.5)
            elif name.endswith("weight"):  # norm scale around one
                param.copy_(1.0 + 0.1 * noise)
            else:
                param.copy_(0.1 * noise)
