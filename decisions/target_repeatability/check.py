"""target_repeatability: how well does the Landsat target repeat itself?

Question
    Berlin lies in the overlap of two frames (WRS-2 rows 023 and 024) of the same
    overpass, so the same measurement exists twice, processed independently. How
    much do the two 100 m temperatures differ?

Data
    Raw Landsat 8/9 Collection 2 Level-2 ST_B10 and QA_PIXEL (30 m) of all overpass
    days 2017 to 2023 with both frames over Berlin (same platform, path and date),
    from the pipeline's Landsat search (blst.sources.stac: the area, the months of
    the period, Tier 1), including days the selection drops; read through
    blst.landsat and cached under raw/. The unit is the overpass day. Frame
    footprints come from the same STAC catalogue, cached under raw/stac/.

Method
    Each frame is the pipeline's target of that scene (blst.landsat.scene_target):
    the exact area mean of the 30 m pixels on the 100 m grid; a cell is clear in a
    frame when none of the 30 m pixels that overlap it has a mask bit (fill,
    dilated cloud, cirrus, cloud, cloud shadow, snow) or lies outside 150 to 400 K,
    and no pixel with a cloud bit lies within 300 m. On cells inside Berlin clear in both
    frames:
    the absolute difference of the temperature, and of the deviation from the mean
    of the clear cells of the 1 km block (blocks with at least 50 cells clear in
    both). Per day the median and the 95th percentile of the absolute difference and
    the mean signed difference (north minus south, row 023 minus row 024); then the
    median over days. Days with fewer than 100 such cells are left out of the
    medians. Also per day the cells inside Berlin (cell centre inside the
    boundary) that are clear in both frames, only in the northern, only in the
    southern. Frame geometry from the STAC footprints (EPSG:25833): along-track
    extent of a footprint, distance of the two centres, overlap = extent minus
    distance, and the share of the area's grid inside both footprints.

Criterion
    None. The numbers measure what processing alone (resampling, tiling) adds to the
    target: a floor for its noise, with sensor and retrieval error on top. They are
    also the reason to merge the two frames of an overpass into one image.

Run
    uv run python decisions/target_repeatability/check.py [--config FILE ...] [--out DIR]
"""

import sys
from pathlib import Path

import numpy as np
import pyproj
import shapely.geometry as sg
import shapely.ops

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import _landsat_raw as L  # noqa: E402
import _tree  # noqa: E402

from blst import landsat, select  # noqa: E402
from blst.sources import stac  # noqa: E402
from blst.sources.cache import cached_json  # noqa: E402

MIN_CELLS_DAY = 100
MIN_BLOCK_CELLS = 50  # cells clear in both frames a 1 km block needs for its mean
NORTH, SOUTH = "023", "024"


# --- data ------------------------------------------------------------------------------------
def double_frame_days(cfg) -> dict:
    """Overpass days of the check years with both rows: {(platform, path, day): (north, south)}."""
    items = [it for y in L.check_years(cfg) for it in stac.search_landsat(cfg, y)]
    days = {}
    for (day, platform), frames in select.landsat_overpasses(items).items():
        by_path: dict[str, dict] = {}
        for it in frames:
            p = it["properties"]
            by_path.setdefault(p["landsat:wrs_path"], {})[p["landsat:wrs_row"]] = it
        for path, rows in sorted(by_path.items()):
            if set(rows) == {NORTH, SOUTH}:
                days[(platform, path, f"{day:%Y%m%d}")] = (rows[NORTH], rows[SOUTH])
    return days


def footprints(cfg, ids: list[str]) -> dict:
    """STAC footprint (GeoJSON, WGS 84) of each frame, fetched once into raw/stac/."""

    def query():
        from pystac_client import Client

        client, out = Client.open(stac.STAC_URL), {}
        for k in range(0, len(ids), 50):
            search = client.search(collections=[cfg.select.landsat_collection], ids=ids[k : k + 50])
            out |= {it["id"]: it["geometry"] for it in search.items_as_dicts()}
        return out

    dates = sorted(i[17:25] for i in ids)
    name = f"stac/{cfg.select.landsat_collection}_footprints_{dates[0]}_{dates[-1]}.json"
    shapes = cached_json(cfg, name, query)
    if missing := set(ids) - set(shapes):
        raise ValueError(f"{name} lacks {sorted(missing)[:3]}; delete it to fetch again")
    return shapes


# --- measurement -----------------------------------------------------------------------------
def geometry(cfg, north: dict, south: dict) -> dict:
    """Along-track overlap (km) of the two footprints and the share of the grid inside both."""
    to_grid = pyproj.Transformer.from_crs(4326, cfg.grid.crs, always_xy=True).transform
    a, b = (shapely.ops.transform(to_grid, sg.shape(g)) for g in (north, south))
    axis = np.array(b.centroid.coords[0]) - np.array(a.centroid.coords[0])
    gap = float(np.hypot(*axis))
    axis /= gap
    extent = (np.ptp(np.array(g.exterior.coords) @ axis) for g in (a, b))
    length = sum(extent) / 2
    area = sg.box(*cfg.area.bounds)
    return {
        "frame_length_km": length / 1000,
        "centre_distance_km": gap / 1000,
        "along_track_overlap_km": (length - gap) / 1000,
        "berlin_grid_share_in_both": a.intersection(b).intersection(area).area / area.area,
    }


def stats(d: np.ndarray) -> dict:
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n": 0}
    return {
        "n": int(len(d)),
        "median_abs": float(np.median(np.abs(d))),
        "p95_abs": float(np.percentile(np.abs(d), 95)),
        "mean_signed": float(d.mean()),
    }


def one_day(cfg, key, frames, shapes, berlin) -> dict:
    """Differences of the two frames of one day and the cells each frame alone keeps."""
    north, south = (landsat.scene_target(cfg, it).astype(np.float64) for it in frames)
    cn, cs = np.isfinite(north), np.isfinite(south)
    both = cn & cs & berlin
    tn, ts = np.where(both, north, np.nan), np.where(both, south, np.nan)
    rn, rs = (
        _tree.block_residual(cfg, t, MIN_BLOCK_CELLS) for t in (tn, ts)
    )  # blocks: 50 cells in both
    return {
        "day": key[2],
        "platform": key[0],
        "path": key[1],
        "frames": [it["id"] for it in frames],
        "temperature": stats(tn - ts),
        "block_residual": stats(rn - rs),
        "berlin_cells_clear_in_both": int((both & berlin).sum()),
        "berlin_cells_clear_only_north": int((cn & ~cs & berlin).sum()),
        "berlin_cells_clear_only_south": int((cs & ~cn & berlin).sum()),
        **geometry(cfg, *(shapes[it["id"]] for it in frames)),
    }


# --- output ----------------------------------------------------------------------------------
def summary(per_day: list[dict]) -> dict:
    used = [
        d
        for d in per_day
        if d["temperature"]["n"] >= MIN_CELLS_DAY and d["block_residual"]["n"] >= MIN_CELLS_DAY
    ]
    if not used:
        raise ValueError(f"no day has {MIN_CELLS_DAY} cells clear in both frames")

    def med(f):
        return float(np.median([f(d) for d in used]))

    counts = ("berlin_cells_clear_in_both", "berlin_cells_clear_only_north")
    counts += ("berlin_cells_clear_only_south",)
    shape = ("frame_length_km", "centre_distance_km", "along_track_overlap_km")
    shape += ("berlin_grid_share_in_both",)
    return {
        "n_days_with_two_frames": len(per_day),
        "n_days_used": len(used),
        "min_cells_day": MIN_CELLS_DAY,
        "years": sorted({int(d["day"][:4]) for d in per_day}),
        "median_over_days": {
            name: {
                k: med(lambda d, name=name, k=k: d[name][k])
                for k in ("median_abs", "p95_abs", "mean_signed")
            }
            for name in ("temperature", "block_residual")
        },
        "median_cells_per_day": {
            "clear_in_both": med(lambda d: d["temperature"]["n"]),
            **{k: med(lambda d, k=k: d[k]) for k in counts},
        },
        "total_berlin_cells": {k: int(sum(d[k] for d in per_day)) for k in counts},
        "geometry_median_over_days": {k: med(lambda d, k=k: d[k]) for k in shape},
        "per_day": per_day,
    }


def main():
    cfg, out = _tree.setup(__file__, __doc__)
    days = double_frame_days(cfg)
    if not days:
        raise ValueError("no overpass day with two frames in the check years")
    frames = [it for pair in days.values() for it in pair]
    print(f"{len(days)} overpass days with two frames, {len(frames)} frames", flush=True)
    L.fetch(cfg, frames)
    shapes = footprints(cfg, sorted(it["id"] for it in frames))
    berlin = L.berlin_cells(cfg)
    per_day = [one_day(cfg, key, pair, shapes, berlin) for key, pair in days.items()]
    result = summary(per_day)
    _tree.write_result(out, result)
    print({k: v for k, v in result.items() if k != "per_day"})


if __name__ == "__main__":
    main()
