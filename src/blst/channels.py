"""The 23 input channels in fixed order, their groups, scaling and the six variants."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Channel:
    name: str
    group: str
    scaling: str  # "zscore", "log1p_zscore" or "identity"


CHANNELS: tuple[Channel, ...] = (
    Channel("B02", "spectral", "zscore"),
    Channel("B03", "spectral", "zscore"),
    Channel("B04", "spectral", "zscore"),
    Channel("B08", "spectral", "zscore"),
    Channel("B11", "spectral", "zscore"),
    Channel("B12", "spectral", "zscore"),
    Channel("ndvi", "spectral", "zscore"),
    Channel("mndwi", "spectral", "zscore"),
    Channel("ndbi", "spectral", "zscore"),
    Channel("albedo", "spectral", "zscore"),
    Channel("building_height", "structure", "zscore"),
    Channel("building_cover", "structure", "zscore"),
    Channel("vegetation_height", "structure", "zscore"),
    Channel("canopy_cover", "structure", "zscore"),
    Channel("imperviousness", "structure", "zscore"),
    Channel("svf", "structure", "zscore"),
    Channel("shadow_building", "shadow", "identity"),
    Channel("shadow_vegetation", "shadow", "identity"),
    Channel("t2m", "weather", "zscore"),
    Channel("ssrd", "weather", "zscore"),
    Channel("wind", "weather", "zscore"),
    Channel("precip_48h", "weather", "log1p_zscore"),
    Channel("ssrd_72h_mean", "weather", "zscore"),
)

BY_NAME: dict[str, Channel] = {c.name: c for c in CHANNELS}

# The six Sentinel-2 bands, in the band order of sentinel2/<overpass>.tif.
BANDS: tuple[str, ...] = tuple(c.name for c in CHANNELS[:6])

VARIANTS: dict[str, tuple[str, ...]] = {
    "l1": ("spectral",),
    "l2": ("spectral", "structure"),
    "l3": ("spectral", "structure", "shadow"),
    "l4": ("spectral", "structure", "shadow", "weather"),
    "l4_no_structure": ("spectral", "shadow", "weather"),
    "l4_no_shadow": ("spectral", "structure", "weather"),
}

# Broadband albedo weights for B02, B03, B04, B08, B11, B12 (as in the earlier pipeline).
ALBEDO_WEIGHTS = (0.2266, 0.1236, 0.1573, 0.3417, 0.1170, 0.0338)


def channels(variant: str) -> list[str]:
    """Channel names of a variant, in the fixed order."""
    groups = VARIANTS[variant]
    return [c.name for c in CHANNELS if c.group in groups]


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(a + b != 0, (a - b) / (a + b), np.nan)


def spectral_indices(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """ndvi, mndwi, ndbi and albedo from reflectance in [0, 1]; NaN where undefined."""
    albedo = sum(w * bands[b] for w, b in zip(ALBEDO_WEIGHTS, BANDS, strict=True))
    return {
        "ndvi": _ratio(bands["B08"], bands["B04"]),
        "mndwi": _ratio(bands["B03"], bands["B11"]),
        "ndbi": _ratio(bands["B11"], bands["B08"]),
        "albedo": albedo,
    }


def transform(name: str, values: np.ndarray) -> np.ndarray:
    """Apply the channel's transform before z-scoring (log1p for precipitation)."""
    return np.log1p(values) if BY_NAME[name].scaling == "log1p_zscore" else values
