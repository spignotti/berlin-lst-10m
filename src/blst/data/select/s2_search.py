"""Sentinel-2 candidate search — ±window_days around each Landsat anchor.

Two public entry points:

1. ``match_s2_candidates`` — lightweight STAC search returning candidate
   metadata (scene_id, datetime, dt_days, cloud_cover). Used by
   ``data/selection/anchors.build_anchors``.

2. ``match_s2_candidates_with_clear_frac`` — same search but also
   computes pixel-wise ``clear_frac`` for each candidate on the
   canonical 10-m EPSG:25833 grid. Used by the coupling step.
"""

from __future__ import annotations

import logging
from datetime import timedelta

from shapely.geometry import box as _box
from shapely.geometry import shape as _shape

from blst.data.acquisition.pc_client import get_catalog
from blst.data.acquisition.s2_mosaic_items import (
    discover_s2_mosaic_items,
    s2_item_membership,
    s2_mosaic_group,
)
from blst.io import log_event
from blst.data.select._time import (
    parse_cutoff as _parse_cutoff,
)
from blst.data.select._time import (
    parse_item_datetime as _parse_item_datetime,
)

_logger = logging.getLogger(__name__)


def match_s2_candidates(anchor: dict, cfg) -> list[dict]:
    """Return S2 L2A candidates within ±window_days of anchor's acquisition.

    Lightweight metadata-only search — no pixel loads.
    Returns list of candidate dicts with keys: scene_id, source, year,
    datetime, date, dt_days, cloud_cover, clear_frac, item_href.
    Candidates carry exact ``s2_items`` / ``s2_mosaic_group`` and an
    internal resolved-item cache consumed by the scoring entry point.
    """
    cat = get_catalog()
    window_days: int = cfg.sentinel2.window_days

    anchor_dt = anchor["datetime"]
    start_dt = anchor_dt - timedelta(days=window_days)
    end_dt = anchor_dt + timedelta(days=window_days)

    # Clamp end_dt to cutoff if provided
    cutoff_str = cfg.get("cutoff_utc")
    cutoff_dt = _parse_cutoff(cutoff_str) if cutoff_str else None
    if cutoff_dt and end_dt > cutoff_dt:
        end_dt = cutoff_dt

    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    search = cat.search(
        collections=[cfg.sentinel2.collection],
        bbox=tuple(cfg.bbox),
        datetime=f"{start_str}/{end_str}",
    )

    candidates: list[dict] = []
    seen_groups: set[tuple[str, str]] = set()
    aoi_box = _box(*tuple(cfg.bbox))
    for item in search.items():
        dt_utc = _parse_item_datetime(item)
        if dt_utc is None:
            continue

        dt_days = abs((dt_utc - anchor_dt).total_seconds()) / 86400.0
        if dt_days > window_days + 1e-6:
            continue
        # Cutoff filter for S2 items
        if cutoff_dt is not None and dt_utc > cutoff_dt:
            continue

        # STAC bbox hits may be envelope-only: their geometry can miss
        # the AOI entirely. Skip such seeds so one neighbor cannot abort
        # the whole anchor search; a later intersecting member of the
        # same group still discovers the full membership.
        if not item.geometry or not _shape(item.geometry).intersects(aoi_box):
            log_event(
                _logger,
                logging.INFO,
                "s2_seed_skipped_no_aoi_intersection",
                scene_id=item.id,
            )
            continue
        identity = s2_mosaic_group(item, bbox=cfg.bbox)
        key = (identity["solar_day"], identity["datatake_id"])
        if key in seen_groups:
            continue
        members = discover_s2_mosaic_items(
            item, bbox=cfg.bbox, collection=cfg.sentinel2.collection, catalog=cat
        )
        # Keep the stable sorted representative, independent of catalog order.
        item = members[0]
        dt_utc = _parse_item_datetime(item)
        if dt_utc is None:
            raise ValueError(f"S2 representative {item.id!r} missing datetime")
        # A group may straddle the exact temporal boundary. Never trim its
        # membership to pass a cutoff: reject the whole group instead.
        member_dts = [_parse_item_datetime(member) for member in members]
        for dt in member_dts:
            if dt is None:
                raise ValueError("S2 mosaic member missing datetime")
        if cutoff_dt is not None and any(dt is not None and dt > cutoff_dt for dt in member_dts):
            continue
        dt_days = abs((dt_utc - anchor_dt).total_seconds()) / 86400.0
        if dt_days > window_days + 1e-6:
            continue
        seen_groups.add(key)

        cloud_cover = item.properties.get("eo:cloud_cover")
        item_href = item.get_self_href() if hasattr(item, "get_self_href") else None

        candidates.append(
            {
                "scene_id": item.id,
                "source": "sentinel-2-l2a",
                "year": dt_utc.year,
                "datetime": dt_utc,
                "date": dt_utc.strftime("%Y-%m-%d"),
                "dt_days": dt_days,
                "cloud_cover": cloud_cover,
                "clear_frac": None,  # filled by _with_clear_frac variant
                "item_href": item_href,
                "s2_items": s2_item_membership(members),
                "s2_mosaic_group": identity,
                "_s2_resolved_items": members,
            }
        )

    candidates.sort(key=lambda c: (c["dt_days"], c["scene_id"]))
    return candidates


def match_s2_candidates_with_clear_frac(
    anchor: dict,
    l8_items: list,
    cfg,
) -> list[dict]:
    """Return S2 candidates with pixel-wise clear_frac pre-computed.

    Loads Landsat + S2 via odc.stac and computes clear_frac per candidate.
    Reuses the same l8_items for all candidates (the anchor scene).
    """
    candidates = match_s2_candidates(anchor, cfg)
    if not candidates:
        return candidates

    return _score_mosaic_candidates(anchor, l8_items, candidates, cfg)


def _score_mosaic_candidates(anchor: dict, l8_items: list, candidates: list[dict], cfg) -> list:
    """Score only discovered/recorded members; never date-search during scoring."""
    from blst.data.acquisition.pc_client import resolve_item_from_href
    from blst.data.select.clear_frac import compute_clear_frac_with_counts

    for candidate in candidates:
        try:
            items = candidate.pop("_s2_resolved_items", None)
            if items is None:
                items = [
                    resolve_item_from_href(ref["item_href"], expected_id=ref["item_id"])
                    for ref in candidate["s2_items"]
                ]
            if s2_item_membership(items) != candidate["s2_items"]:
                raise ValueError("Resolved S2 membership differs from recorded s2_items")
            if any(
                s2_mosaic_group(item, bbox=cfg.bbox) != candidate["s2_mosaic_group"]
                for item in items
            ):
                raise ValueError("Resolved S2 items differ from recorded s2_mosaic_group")
            cf, counts = compute_clear_frac_with_counts(
                l8_items=l8_items,
                s2_items=items,
                anchor_bbox=tuple(cfg.bbox),
                aoi_mask_path=f"{cfg.aoi.mask_base}/aoi_10m.tif",
                anchor_dt=anchor["datetime"],
            )
        except Exception as exc:
            cf, counts = None, {}
            log_event(
                _logger,
                logging.WARNING,
                "clear_frac_failed",
                scene_id=candidate["scene_id"],
                error=str(exc),
                exc_info=True,
            )
        candidate.update(
            clear_frac=cf,
            aoi_clear_px=counts.get("intersect_px"),
            aoi_total_px=counts.get("aoi_px"),
            aoi_clear_frac=cf,
            landsat_clear_px=counts.get("l8_clear_px"),
            joint_clear_px=counts.get("intersect_px"),
            s2_aoi_missing_px=counts.get("s2_footprint_missing_px"),
            s2_aoi_total_px=counts.get("s2_footprint_total_px"),
            s2_aoi_missing_frac=counts.get("s2_footprint_missing_frac"),
        )
        log_event(
            _logger,
            logging.INFO,
            "s2_mosaic_clear_frac",
            anchor_id=anchor.get("scene_id"),
            scene_id=candidate["scene_id"],
            s2_items=candidate["s2_items"],
            s2_mosaic_group=candidate["s2_mosaic_group"],
            clear_frac=cf,
            counts=counts,
        )
    return candidates
