"""Re-read a local Stadtstruktur release or class review and check its contract.

``validate_release`` checks a release directory (``blst-stadtstruktur publish``),
``validate_review`` a class-review directory (``blst-stadtstruktur review``). Both
print one line per failure and return 0 when everything holds.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from blst.data.stadtstruktur.class_review import (
    APPROVAL,
    EVAL_SCENE_VINTAGE,
)
from blst.data.stadtstruktur.class_review import RELEASE_ID as REVIEW_RELEASE_ID
from blst.data.stadtstruktur.sources import CANDIDATE_B, RELEASE_ID, TARGET_CRS


def _fail(messages: list[str]) -> int:
    for message in messages:
        print(f"FAIL {message}")
    print(f"{len(messages)} failure(s)")
    return 1


def validate_release(release_dir: Path) -> int:
    """Return 0 when the release matches the report and the evaluation contract."""
    report_path = release_dir / "qa" / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    if report.get("release_id") != RELEASE_ID:
        failures.append(f"release_id is {report.get('release_id')}")
    if report.get("crs") != TARGET_CRS:
        failures.append("report CRS is not EPSG:25833")
    if not report.get("qa_pass"):
        failures.append("report qa_pass is false")
    complete = release_dir / "complete.json"
    if report.get("qa_pass") and not complete.exists():
        failures.append("complete.json is missing")
    if not report.get("qa_pass") and complete.exists():
        failures.append("complete.json exists for a failed release")

    groupings = json.loads(
        (release_dir / "qa" / "candidate_groupings.json").read_text(encoding="utf-8")
    )
    if groupings.get("status") != "proposal_awaiting_scientific_approval":
        failures.append("candidate groupings are not marked as an unapproved proposal")
    if groupings.get("candidate_b", {}).get("unmapped_observed_typ"):
        failures.append("candidate B does not cover every observed typ")

    for vintage in report["vintages"]:
        year = str(vintage["vintage"])
        blocks = gpd.read_parquet(release_dir / "source" / year / "blocks.parquet")
        shares = pd.read_parquet(release_dir / "grid" / "100m" / year / "shares.parquet")
        cells = pd.read_parquet(release_dir / "grid" / "100m" / year / "cells.parquet")
        block_shares = pd.read_parquet(release_dir / "grid" / "1000m" / year / "shares.parquet")
        epsg = None if blocks.crs is None else blocks.crs.to_epsg()
        if epsg != 25833:
            failures.append(f"{year}: source EPSG is {epsg}")
        if len(blocks) != vintage["feature_count"]:
            failures.append(f"{year}: block row count differs from the report")
        if int(blocks["schluessel"].duplicated().sum()) != 0:
            failures.append(f"{year}: duplicate schluessel on read-back")
        if int((~blocks.geometry.is_valid).sum()) != 0:
            failures.append(f"{year}: invalid geometry on read-back")
        share_area = float(shares["area_m2"].sum())
        cell_area = float(cells["covered_m2"].sum())
        block_area = float(block_shares["area_m2"].sum())
        if abs(share_area - cell_area) > 1.0:
            failures.append(f"{year}: share area and cell area differ")
        if abs(share_area - block_area) > 1.0:
            failures.append(f"{year}: 100 m and 1,000 m areas differ")
        if abs(share_area - float(vintage["grid"]["share_area_m2"])) > 1.0:
            failures.append(f"{year}: share area differs from the report")
        mixed_from_shares = int(shares.groupby("cell_id")["typ"].nunique().gt(1).sum())
        mixed_from_cells = int(cells["mixed"].sum())
        if mixed_from_shares != mixed_from_cells:
            failures.append(f"{year}: mixed-cell count is inconsistent")
        if shares["share_of_cell"].max() > 1.001:
            failures.append(f"{year}: a cell share exceeds 1")

    if failures:
        return _fail(failures)
    print(
        f"GO {RELEASE_ID}: {len(report['vintages'])} vintages, "
        f"CRS {TARGET_CRS}, candidate groupings unapproved"
    )
    return 0


_LEVELS = ("typ", "ststrnr", "published_b", "proposal_b", "proposal_c")
_ASSIGNMENT = {
    2017: 2020,
    2018: 2020,
    2019: 2020,
    2020: 2020,
    2021: 2021,
    2022: 2022,
    2023: 2023,
    2024: 2024,
    2025: 2024,
}


def _walk_keys(value: object, keys: list[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            keys.append(str(key))
            _walk_keys(child, keys)
    elif isinstance(value, list):
        for child in value:
            _walk_keys(child, keys)


def validate_review(review_dir: Path) -> int:
    """Return 0 when the review matches the pre-registered contract."""
    report = json.loads((review_dir / "report.json").read_text(encoding="utf-8"))
    failures: list[str] = []
    if report.get("release_id") != REVIEW_RELEASE_ID:
        failures.append(f"release_id is {report.get('release_id')}")
    if report.get("approval") != APPROVAL:
        failures.append(f"approval is {report.get('approval')}")
    recommendation = report.get("recommendation", {})
    if recommendation.get("approval") != APPROVAL:
        failures.append("recommendation approval is not awaiting review")
    if recommendation.get("recommended_grouping") == "approved":
        failures.append("recommendation marks a grouping approved")
    keys: list[str] = []
    _walk_keys(report, keys)
    banned = [key for key in keys if "mae" in key.lower()]
    if banned:
        failures.append(f"report keys include a model-error field: {banned[:5]}")
    support = pd.read_parquet(review_dir / "support.parquet")
    if any("mae" in column.lower() for column in support.columns):
        failures.append("support columns include a model-error field")
    crosswalk = pd.read_parquet(review_dir / "crosswalk.parquet")
    mapped = {int(value) for value in crosswalk["typ"]}
    if mapped != set(CANDIDATE_B):
        failures.append("crosswalk typ set differs from the published candidate map")
    if crosswalk["typ"].duplicated().any():
        failures.append("duplicate typ in the crosswalk")
    for column in ("published_b", "proposal_b", "proposal_c"):
        if crosswalk[column].isna().any():
            failures.append(f"crosswalk {column} has a null group")
    if (crosswalk["proposal_b"] == "vegetated_open").any():
        failures.append("proposal B still pools open land as vegetated_open")
    scenes = {int(row["scene_year"]): row for row in report["scene_year_assignment"]}
    if set(EVAL_SCENE_VINTAGE) != set(_ASSIGNMENT):
        failures.append("module scene map drifted from the validator")
    for year, vintage in _ASSIGNMENT.items():
        row = scenes.get(year)
        if row is None or int(row["vintage"]) != vintage:
            failures.append(f"scene year {year} is not assigned to {vintage}")
            continue
        if "anchor_times" in row:
            failures.append("scene row multiplies anchors into area")
    for year_rows in report["reconciliation"]:
        year = int(year_rows["vintage"])
        if float(year_rows["share_abs_diff_m2"]) > 1.0:
            failures.append(f"{year}: share area is not conserved")
        if float(year_rows["centre_split_abs_diff_m2"]) > 1.0:
            failures.append(f"{year}: inside and outside shares do not sum")
        if float(year_rows["gap_plus_source_inside_abs_diff_m2"]) > 1.0:
            failures.append(f"{year}: street gap identity failed")
        if float(year_rows["street_gap_m2"]) <= 0:
            failures.append(f"{year}: street gap is missing")
        classified = float(year_rows["inside_centre_area_m2"])
        for level in _LEVELS:
            level_area = float(
                support.loc[
                    (support["vintage"] == year) & (support["level"] == level),
                    "area_m2",
                ].sum()
            )
            if abs(level_area - classified) > 1.0:
                failures.append(f"{year} {level}: class areas do not sum to the classified area")
        class_ids = set(
            support.loc[
                (support["vintage"] == year) & (support["level"] == "typ"),
                "class_id",
            ].astype(str)
        )
        if "street" in class_ids or "unclassified_street" in class_ids:
            failures.append(f"{year}: a street class entered the stratified table")
    if report["recommendation"]["recommended_grouping"] not in {"proposal_b"}:
        failures.append("recommendation left the pre-registered working grouping")
    required = [
        "support.parquet",
        "crosswalk.parquet",
        "transitions.parquet",
        "transition_flows.parquet",
        "mixture.parquet",
        "block_sensitivity.parquet",
        "figures/area_proposal_b_2024.svg",
        "figures/mixture_by_level_2024.svg",
        "report.json",
    ]
    for name in required:
        if not (review_dir / name).exists():
            failures.append(f"missing {name}")
    if failures:
        return _fail(failures)
    print("stadtstruktur class review: ok")
    return 0
