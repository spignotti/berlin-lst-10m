"""shadow_radius: how far must the horizon be searched so that every relevant shadow is found?

Data
    Object height above ground at 10 m: the higher of the tallest building and the tallest
    vegetation pixel in the cell, as the static stage puts them on the terrain for its surface
    models (blst.static.buildings.layers, blst.static.vegetation.layers, from raw/). Buildings
    of the latest vintage used up to 2023 (2022), vegetation of its vintage (2020); the first
    building vintage (2017) as a sensitivity. Cells: the 10 m pixels inside Berlin.
    Sun elevations: those of the overpasses 2017 to 2023 in overpasses.parquet (the pipeline's
    sun position at the overpass time, as the shadow stage uses it). Unit: the overpass.

Criterion (fixed before the run)
    The radius is the smallest multiple of 50 m that is at least as long as the shadow of the
    99.9th percentile of object height at the lowest sun elevation of these overpasses:
    length = height / tan(elevation). The percentile is taken over all 10 m cells inside
    Berlin; the percentile over cells with an object (height >= the canopy threshold) is
    reported next to it. The code that computes the shadows is not used.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

from blst import grid, landsat  # noqa: E402
from blst.static import buildings, vegetation  # noqa: E402
from blst.static.vintage import pick  # noqa: E402

LONG_SHADOW_M = 200.0  # reported: cells whose shadow at the lowest sun is longer than this


def object_height(cfg, vintage: int, inside: np.ndarray) -> np.ndarray:
    """Height above ground (m) of the 10 m cells inside Berlin that have a value."""
    gbox = grid.geobox(cfg, cfg.grid.fine_m)
    building_top = buildings.layers(cfg, vintage, gbox)[2]
    vegetation_top = vegetation.layers(cfg, pick(cfg.static.vintages["vegetation"], vintage), gbox)[
        1
    ]
    height = np.fmax(building_top, vegetation_top)
    return height[inside & np.isfinite(height)]


def summarize(h: np.ndarray, e_min: float, e_med: float, object_min: float) -> dict:
    tan_min = math.tan(math.radians(e_min))
    out = {}
    for label, values in (("all_cells", h), ("object_cells", h[h >= object_min])):
        p99, p999 = np.percentile(values, [99, 99.9])
        out[label] = {
            "n": int(values.size),
            "p99_m": p99,
            "p99.9_m": p999,
            "max_m": values.max(),
            "shadow_len_at_min_elev_m": {
                "p99": p99 / tan_min,
                "p99.9": p999 / tan_min,
                "max": values.max() / tan_min,
            },
            "shadow_len_at_median_elev_m": {"p99.9": p999 / math.tan(math.radians(e_med))},
            "radius_by_criterion_m": 50 * math.ceil(p999 / tan_min / 50),
        }
    threshold = LONG_SHADOW_M * tan_min  # height whose shadow at the lowest sun is 200 m
    out["height_for_200m_shadow_m"] = threshold
    out["cells_shadow_over_200m_at_min_elev"] = {
        "n_cells": int((h > threshold).sum()),
        "share_of_all_cells": float((h > threshold).mean()),
        "n_cells_second_way": int((h / tan_min > LONG_SHADOW_M).sum()),
    }
    return out


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    sun = _tree.overpasses(cfg)
    e = sun.sun_elevation
    e_min, e_med = float(e.min()), float(e.median())
    inside = landsat.berlin_mask(cfg, cfg.grid.fine_m)
    primary = pick(cfg.static.vintages["buildings"], max(_tree.YEARS))
    out = {
        "overpasses": len(sun),
        "years": sorted(sun.year.unique().tolist()),
        "sun_elevation_deg": {
            "min": e_min,
            "median": e_med,
            "max": float(e.max()),
            "overpass_of_min": sun.overpass[e.idxmin()],
        },
        "cells_inside_berlin": int(inside.sum()),
    }
    for vintage in (primary, min(cfg.static.vintages["buildings"])):
        h = object_height(cfg, vintage, inside)
        out[f"vintage_{vintage}"] = {
            "cells_without_value": int(inside.sum() - h.size),
            **summarize(h, e_min, e_med, cfg.static.canopy_threshold_m),
        }
    out["decision_radius_m"] = out[f"vintage_{primary}"]["all_cells"]["radius_by_criterion_m"]
    out["decision_if_object_cells_percentile"] = out[f"vintage_{primary}"]["object_cells"][
        "radius_by_criterion_m"
    ]
    _tree.write_result(out_dir, out)


if __name__ == "__main__":
    main()
