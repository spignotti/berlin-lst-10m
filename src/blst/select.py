"""3.1 Overpasses and their Sentinel-2 partner: raw/ STAC searches -> overpasses.parquet.

An overpass is one Landsat pass over Berlin: the scenes of one date and platform (Berlin lies
in the overlap of two consecutive scenes of a path). Its partner is the Sentinel-2 acquisition
(the tiles of one satellite on one day) within max_gap_days with the highest score, joint clear
share of Berlin minus gap_penalty * gap_days / max_gap_days (decisions/pairing_time_gap). Clear
is valid in the overpass's Landsat target (blst.landsat) and outside the mask classes of the
acquisition's mosaicked scene classification (blst.sentinel2). No minimum clear share, no minimum
overlap.
"""

import math
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from rasterio.warp import transform

from blst import grid, landsat, report, sentinel2
from blst.narrate import step
from blst.patches.folds import positions as patch_positions
from blst.patches.index import min_cells
from blst.paths import OVERPASS_COLUMNS, SENTINEL2_REFERENCE_COLUMNS, overpass_id
from blst.sources import stac

if TYPE_CHECKING:
    from blst.settings import Settings


def acquired(item: dict) -> datetime:
    return datetime.fromisoformat(item["properties"]["datetime"].replace("Z", "+00:00"))


def mean_time(items: list[dict]) -> datetime:
    """Mean time of some items (the scenes of an overpass, the tiles of an acquisition)."""
    times = [acquired(it) for it in items]
    return times[0] + sum((t - times[0] for t in times), timedelta()) / len(times)


def landsat_overpasses(items: list[dict]) -> dict[tuple[date, str], list[dict]]:
    """Landsat items grouped by date and platform (LC08, LC09)."""
    groups = defaultdict(list)
    for it in items:
        groups[(acquired(it).date(), it["id"][:4])].append(it)
    return dict(sorted(groups.items()))


def acquisitions(items: list[dict]) -> dict[str, list[dict]]:
    """Sentinel-2 items grouped by acquisition, `YYYYMMDD_<satellite>` (UTC). Two satellites can
    pass Berlin on one day, minutes apart: two images with their own clouds, never mixed."""
    groups = defaultdict(list)
    for it in items:
        groups[overpass_id(acquired(it).date(), it["id"][:3])].append(it)
    return dict(sorted(groups.items()))


def area_centre(cfg: "Settings") -> tuple[float, float]:
    """Latitude and longitude of the centre of the area."""
    west, south, east, north = cfg.area.bounds
    (lon,), (lat,) = transform(
        cfg.grid.crs, "EPSG:4326", [(west + east) / 2], [(south + north) / 2]
    )
    return lat, lon


def sun_position(when: datetime, lat: float, lon: float) -> tuple[float, float]:
    """Sun azimuth (deg clockwise from north) and elevation (deg) at a UTC time (NOAA, ~1 deg)."""
    t = when.astimezone(UTC)
    gamma = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.04089 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )
    solar_minutes = t.hour * 60 + t.minute + t.second / 60 + eqtime + 4 * lon
    hour_angle = math.radians(solar_minutes / 4 - 180)
    phi = math.radians(lat)
    sin_elev = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(
        hour_angle
    )
    elev = math.asin(max(-1.0, min(1.0, sin_elev)))
    cos_az = (
        math.sin(decl) * math.cos(phi) - math.cos(decl) * math.sin(phi) * math.cos(hour_angle)
    ) / math.cos(elev)
    azimuth = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
    return (360 - azimuth if hour_angle > 0 else azimuth), math.degrees(elev)


def joint_clear_share(valid_cells: np.ndarray, clear: np.ndarray, inside: np.ndarray) -> float:
    """Share of Berlin's 10 m pixels valid in the Landsat target and clear in Sentinel-2."""
    factor = clear.shape[0] // valid_cells.shape[0]
    valid = np.repeat(np.repeat(valid_cells, factor, axis=0), factor, axis=1)
    return float((valid & clear & inside).sum() / inside.sum())


def partner(
    cfg: "Settings",
    valid: np.ndarray,
    when: datetime,
    options: dict[str, tuple[datetime, np.ndarray]],
    inside: np.ndarray,
) -> tuple[str, float, float]:
    """Id, joint clear share and gap (days) of the best-scoring Sentinel-2 acquisition.

    options maps each candidate to its acquisition time and clear mask. Ties go to the
    smaller gap.
    """
    scored = []
    for a, (t, clear) in options.items():
        share = joint_clear_share(valid, clear, inside)
        gap_days = abs((t - when).total_seconds()) / 86400
        score = share - cfg.select.gap_penalty * gap_days / cfg.select.max_gap_days
        scored.append((-score, gap_days, a, share))
    _, gap_days, a, share = min(scored)
    return a, share, gap_days


def possible_patches(
    cfg: "Settings", valid_cells: np.ndarray, clear: np.ndarray, positions: pd.DataFrame
) -> int:
    """Positions whose cells reach patches.min_valid_share on Landsat validity and on a fully
    clear Sentinel-2 scene classification alone: an upper bound of the later patches."""
    factor = cfg.grid.cell_m // cfg.grid.fine_m
    ok = valid_cells & (grid.block_count(clear, factor) == factor**2)
    r0, c0 = grid.offset(cfg, cfg.grid.cell_m)
    n = cfg.patches.cells
    counts = [
        ok[r - r0 : r - r0 + n, c - c0 : c - c0 + n].sum()
        for r, c in positions[["row", "col"]].itertuples(index=False)
    ]
    return int(sum(c >= min_cells(cfg) for c in counts))


def prefetch(cfg: "Settings", overpasses: dict, images: dict) -> None:
    """Download the Landsat scenes and the scene classification of every candidate."""
    jobs = [
        (it, asset, landsat.margin_m(cfg))
        for items in overpasses.values()
        for it in items
        for asset in stac.LANDSAT_ASSETS
    ]
    stac.read_many(cfg, jobs + [(it, "SCL", 0.0) for items in images.values() for it in items])


def pair(
    cfg: "Settings", year: int, inside: dict[int, np.ndarray], positions: pd.DataFrame
) -> tuple[list[dict], list[str], list[str], list[dict]]:
    """Rows of the year's kept overpasses, ids of those without a Sentinel-2 image, ids of those
    whose chosen partner leaves no possible patch, and the partners of the latter that have a
    clear pixel (they still count for the yearly shadow reference of blst.sentinel2)."""
    overpasses = landsat_overpasses(stac.search_landsat(cfg, year))
    images = acquisitions(sentinel2.search(cfg, year))
    times = {a: mean_time(items) for a, items in images.items()}
    gap = cfg.select.max_gap_days
    candidates = {
        key: [
            a
            for a, t in times.items()
            if abs((t - mean_time(items)).total_seconds()) <= gap * 86400
        ]
        for key, items in overpasses.items()
    }
    prefetch(cfg, overpasses, {a: images[a] for near in candidates.values() for a in near})
    lat, lon = area_centre(cfg)
    berlin = inside[cfg.grid.fine_m]
    clear: dict[str, np.ndarray] = {}
    rows, dropped, no_patch, reference = [], [], [], []
    for (day, platform), items in overpasses.items():
        name, when = overpass_id(day, platform), mean_time(items)
        reach = day - timedelta(days=math.ceil(gap) + 1)
        for old in [a for a in clear if times[a].date() < reach]:
            del clear[old]  # images out of reach of this and later overpasses
        if not candidates[(day, platform)]:
            dropped.append(name)
            step(f"{name}: no Sentinel-2 acquisition within {gap} days, dropped")
            continue
        valid = np.isfinite(landsat.overpass_target(cfg, items, inside[cfg.grid.cell_m]))
        for a in candidates[(day, platform)]:
            if a not in clear:
                clear[a] = sentinel2.clear(cfg, sentinel2.donors(cfg, images[a])[2])
        options = {a: (times[a], clear[a]) for a in candidates[(day, platform)]}
        a, share, gap_days = partner(cfg, valid, when, options, berlin)
        patches = possible_patches(cfg, valid, clear[a], positions)
        step(
            f"{name}: {len(items)} scenes, partner {a} ({gap_days:.1f} d), "
            f"joint clear {share:.1%}, possible patches {patches}"
        )
        ids = sorted(it["id"] for it in images[a])
        if patches == 0:
            no_patch.append(name)
            clear_share = float(clear[a][berlin].mean())
            if clear_share > 0:
                row = {"year": year, "s2_acquisition": a, "s2_items": ids}
                reference.append(row | {"clear_share": clear_share})
            continue
        azimuth, elevation = sun_position(when, lat, lon)
        rows.append(
            {
                "overpass": name,
                "date": day,
                "datetime_utc": pd.Timestamp(when),
                "platform": platform,
                "landsat_items": sorted(it["id"] for it in items),
                "sun_azimuth": azimuth,
                "sun_elevation": elevation,
                "s2_acquisition": a,
                "s2_items": ids,
                "gap_days": gap_days,
                "joint_clear_share": share,
                "year": year,
                "possible_patches": patches,
            }
        )
    return rows, dropped, no_patch, reference


def run(cfg: "Settings", force: bool = False) -> None:
    """Find the overpasses of every year and pair each with a Sentinel-2 acquisition."""
    path = cfg.paths.overpasses
    if report.done(cfg, "select", force):
        return
    inside = {r: landsat.berlin_mask(cfg, r) for r in (cfg.grid.fine_m, cfg.grid.cell_m)}
    positions = patch_positions(cfg)
    rows, no_partner, no_patch, reference = [], [], [], []
    for year in cfg.period.years:
        kept, without_partner, without_patch, partners = pair(cfg, year, inside, positions)
        rows += kept
        no_partner += without_partner
        no_patch += without_patch
        reference += partners
    if not rows:
        raise ValueError("no overpass with a Sentinel-2 partner and a possible patch")
    table = pd.DataFrame(rows, columns=list(OVERPASS_COLUMNS))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    extra = pd.DataFrame(reference, columns=list(SENTINEL2_REFERENCE_COLUMNS))
    extra = extra.drop_duplicates("s2_acquisition")
    extra.to_parquet(cfg.paths.sentinel2_reference, index=False)
    result = counts(table, no_partner, no_patch, cfg.period.years)
    result["dropped_with_clear_partner"] = len(reference)
    result["reference_images_not_among_kept"] = int(
        (~extra.s2_acquisition.isin(table.s2_acquisition)).sum()
    )
    report.write(cfg, "select", result)


def counts(table: pd.DataFrame, no_partner: list[str], no_patch: list[str], years) -> dict:
    """From the overpasses found to those kept, and what describes the kept ones."""
    share, gaps, scenes = table.joint_clear_share, table.gap_days, table.landsat_items.map(len)
    return {
        "overpasses_found": len(table) + len(no_partner) + len(no_patch),
        "without_sentinel2_in_window": len(no_partner),
        "without_possible_patch": len(no_patch),
        "kept": len(table),
        "kept_per_year": {y: int((table.year == y).sum()) for y in years},
        "dropped": {"without_sentinel2_in_window": no_partner, "without_possible_patch": no_patch},
        "scenes": int(scenes.sum()),
        "kept_with_one_scene": int((scenes == 1).sum()),
        "sentinel2_acquisitions": int(table.s2_acquisition.nunique()),
        "possible_patches": int(table.possible_patches.sum()),
        "gap_days_median": round(float(gaps.median()), 2),
        "gap_days_max": round(float(gaps.max()), 2),
        "joint_clear_share_min": round(float(share.min()), 4),
        "joint_clear_share_median": round(float(share.median()), 4),
        "joint_clear_share_max": round(float(share.max()), 4),
    }
