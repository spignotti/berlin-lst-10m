"""3.7 Share of the 21 groups per 100 m cell: raw/ -> urban_structure/<vintage>.parquet."""

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from blst import grid, landsat, report
from blst.narrate import step
from blst.sources import geoportal
from blst.static.buildings import cells

if TYPE_CHECKING:
    from blst.settings import Settings

# The 21 groups, in column order of urban_structure/<vintage>.parquet (mapping of the
# official block types to groups: earlier class_review.PROPOSAL_B_GROUPS).
GROUPS = (
    "dense_closed_block",
    "mixed_shed_block",
    "interwar_block_and_row",
    "postwar_open_and_highrise",
    "heterogeneous_infill",
    "low_rise_residential",
    "core_area",
    "utilities",
    "commercial_industrial",
    "public_and_special",
    "forest",
    "park_cemetery",
    "agriculture",
    "allotment",
    "fallow",
    "camping",
    "sealed_plaza",
    "sport_open",
    "transport_mapped",
    "construction",
    "water",
)

# Official area type (Umweltatlas 06.08 `typ`) -> group (earlier class_review.PROPOSAL_B).
TYPES = {
    **dict.fromkeys((1, 2, 3, 7), "dense_closed_block"),
    6: "mixed_shed_block",
    **dict.fromkeys((10, 72), "interwar_block_and_row"),
    **dict.fromkeys((9, 11, 73), "postwar_open_and_highrise"),
    8: "heterogeneous_infill",
    **dict.fromkeys((21, 22, 23, 24, 25, 59), "low_rise_residential"),
    29: "core_area",
    32: "utilities",
    **dict.fromkeys((30, 31, 33, 38), "commercial_industrial"),
    **dict.fromkeys((12, 13, 17, 41, 43, 44, 45, 46, 47, 49, 51, 60), "public_and_special"),
    55: "forest",
    **dict.fromkeys((27, 53), "park_cemetery"),
    **dict.fromkeys((36, 56), "agriculture"),
    37: "allotment",
    57: "fallow",
    58: "camping",
    54: "sealed_plaza",
    16: "sport_open",
    **dict.fromkeys((91, 92, 93, 94, 99), "transport_mapped"),
    98: "construction",
    100: "water",
}


def shares(cfg: "Settings", blocks: gpd.GeoDataFrame) -> pd.DataFrame:
    """row, col (global 100 m grid) and the area share of each group per cell in Berlin."""
    unknown = set(blocks["typ"]) - set(TYPES)
    if unknown:
        raise ValueError(f"area types without a group: {sorted(unknown)}")
    geoms = shapely.make_valid(blocks.geometry.values)
    geoms = shapely.intersection(geoms, shapely.box(*cfg.area.bounds))
    inside = ~shapely.is_empty(geoms)
    geoms = geoms[inside]
    group = blocks["typ"].map(TYPES).map(GROUPS.index).to_numpy()[inside]
    unit, row, col, area = cells(geoms, grid.geobox(cfg, cfg.grid.cell_m))
    rows, cols = grid.shape(cfg, cfg.grid.cell_m)
    table = np.zeros((rows * cols, len(GROUPS)))
    np.add.at(table, (row * cols + col, group[unit]), area / cfg.grid.cell_m**2)
    inside = landsat.berlin_mask(cfg, cfg.grid.cell_m).ravel()
    keep = inside & (table.sum(axis=1) > 0)
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    index = np.flatnonzero(keep)
    out = pd.DataFrame({"row": r0 + index // cols, "col": c0 + index % cols})
    return pd.concat([out, pd.DataFrame(table[keep].astype("float32"), columns=GROUPS)], axis=1)


def run(cfg: "Settings", force: bool = False) -> None:
    """One table per configured urban structure vintage."""
    if report.done(cfg, "urban-structure", force):
        return
    force = report.fresh(cfg, "urban-structure", force)
    counts: dict = {}
    for vintage in cfg.static.vintages["urban_structure"]:
        path = cfg.paths.urban_structure(vintage)
        blocks = gpd.read_file(geoportal.urban_structure(cfg, vintage))
        no_type = blocks["typ"].isna()
        blocks = blocks[~no_type].assign(typ=lambda b: b["typ"].astype(int))
        if path.exists() and not force:
            step(f"urban structure {vintage}: exists")
            table = pd.read_parquet(path)
        else:
            table = shares(cfg, blocks)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, index=False)
            step(f"urban structure {vintage}: {len(blocks)} blocks, {len(table)} cells")
        covered = table[list(GROUPS)].sum(axis=1)
        counts[str(vintage)] = {
            "blocks": len(blocks),
            "blocks_without_type": int(no_type.sum()),
            "cells": len(table),
            "mean_covered_share": round(float(covered.mean()), 4),
            "max_covered_share": round(float(covered.max()), 4),
            "largest_group": table[list(GROUPS)].sum().idxmax(),
        }
    report.write(cfg, "urban-structure", counts)
