"""Annual TESSERA window reads for the ablation training path.

The TESSERA arm keeps every v6 channel identical to the main arm except the 6
morphology + 2 shadow channels, which the model replaces by the annual TESSERA
embedding of each scene's year (``blst.model.tessera_adapter``). This module reads
the canonical per-year product (int8 COG, float32 scale COG and uint8 validity COG
from ``product.py``):

- :func:`tessera_window_fully_valid` admits a patch only when all of its 10 m
  pixels are TESSERA-valid;
- :func:`load_patch_quantized` reads the unchanged int8 window and its scale (this
  is what the patch cache stores);
- :func:`load_patch_embedding` dequantizes a window, keeping NaN at gaps.

All rasters are on the canonical 10 m grid; no resampling happens here. Windows are
read per patch, never the full-year raster.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from blst.data.embeddings.product import (
    product_cog_uri,
    product_scale_uri,
    product_valid_uri,
)
from blst.data.embeddings.tessera import (
    TESSERA_N_CHANNELS,
    dequantize_tessera,
    validate_tessera_year,
)

_OPEN_YEAR: dict[tuple[str, int, str], Any] = {}


def _year_dataset(embeddings_root: str, year: int, kind: str) -> Any:
    """Reuse one open COG per year and kind inside this process."""
    key = (str(embeddings_root), int(year), kind)
    dataset = _OPEN_YEAR.get(key)
    if dataset is not None:
        return dataset
    import rasterio

    uri = {
        "int8": product_cog_uri(str(embeddings_root), int(year)),
        "scale": product_scale_uri(str(embeddings_root), int(year)),
        "valid": product_valid_uri(str(embeddings_root), int(year)),
    }[kind]
    dataset = rasterio.open(uri)
    _OPEN_YEAR[key] = dataset
    return dataset


def tessera_window_fully_valid(
    embeddings_root: str,
    year: int,
    *,
    row_100m: int,
    col_100m: int,
    patch_cells: int = 16,
) -> bool:
    """True when every 10 m pixel in the patch window is TESSERA-valid."""
    from rasterio.windows import Window

    validate_tessera_year(int(year))
    edge = int(patch_cells) * 10
    col_off, row_off = int(col_100m) * 10, int(row_100m) * 10
    window = Window.from_slices((row_off, row_off + edge), (col_off, col_off + edge))
    valid = _year_dataset(embeddings_root, int(year), "valid").read(1, window=window)
    return bool(valid.size) and bool(np.all(valid == 1))


def load_patch_quantized(
    embeddings_root: str,
    year: int,
    *,
    row_100m: int,
    col_100m: int,
    patch_cells: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the unchanged int8 HWC window and float32 per-pixel scale."""
    from rasterio.windows import Window

    validate_tessera_year(int(year))

    h = w = int(patch_cells) * 10
    col_off, row_off = int(col_100m) * 10, int(row_100m) * 10
    window = Window.from_slices((row_off, row_off + h), (col_off, col_off + w))
    quantized_arr = (
        _year_dataset(embeddings_root, int(year), "int8")
        .read(window=window)
        .astype(np.int8)
        .transpose(1, 2, 0)
    )
    scale_arr = _year_dataset(embeddings_root, int(year), "scale").read(1, window=window)
    if quantized_arr.shape != (h, w, TESSERA_N_CHANNELS) or scale_arr.shape != (h, w):
        raise ValueError("TESSERA patch window is outside the product geometry")
    if scale_arr.dtype != np.dtype("float32"):
        raise ValueError("TESSERA product scale must be float32")
    return np.ascontiguousarray(quantized_arr), np.ascontiguousarray(scale_arr)


def load_patch_embedding(
    embeddings_root: str,
    year: int,
    *,
    row_100m: int,
    col_100m: int,
    patch_cells: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize one canonical patch window, preserving NaN at gaps."""
    quantized_arr, scale_arr = load_patch_quantized(
        embeddings_root,
        year,
        row_100m=row_100m,
        col_100m=col_100m,
        patch_cells=patch_cells,
    )
    embedding = dequantize_tessera(
        np.ascontiguousarray(quantized_arr, dtype=np.int8),
        np.ascontiguousarray(scale_arr),
    )
    valid = np.all(np.isfinite(embedding), axis=2)
    embedding[~valid] = np.nan
    return embedding, np.asarray(valid, dtype=bool)


__all__ = [
    "load_patch_embedding",
    "load_patch_quantized",
    "tessera_window_fully_valid",
]
