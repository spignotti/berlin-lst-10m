"""Fixed EDA rules. These thresholds are not tuned on a result.

Also the one place that decides whether the 2025 test year may be touched. As for
``blst.model.guards.evaluate_test_from_config``, the answer is no unless the run says
``evaluate_test: true``; a missing key means false.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256

import pandas as pd

from blst.data.stadtstruktur.class_review import (
    PROPOSAL_B,
    PROPOSAL_B_GROUPS,
    SPARSE_AREA_KM2,
    SPARSE_EFFECTIVE_CELLS,
    assert_crosswalk_closed,
    scene_vintage,
)
from blst.util import data_root

RELEASE_ID = "eda-v3"

# Meteorological seasons from the acquisition month.
SEASON_MONTHS: dict[str, tuple[int, ...]] = {
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}

# Hot and cold cells use the scene's own empirical quantiles.
HOT_QUANTILE = 0.90
COLD_QUANTILE = 0.10

# A channel is coarse-scale when its median within-scene std is below this
# fraction of the between-scene std of scene means. ERA5 is expected to trip
# this. It is a label, not a reason to drop the channel.
COARSE_WITHIN_TO_BETWEEN = 0.01
FLAT_STD = 1e-6

# Within-scene correlations need this many eligible cells.
MIN_WITHIN_SCENE_N = 30

# 4-neighborhood. Diagonals are not neighbors.
NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = ((1, 0), (0, 1))

STAT_COLUMNS: tuple[str, ...] = (
    "n",
    "mean",
    "std",
    "median",
    "q05",
    "q25",
    "q75",
    "q95",
    "min",
    "max",
)

GAP_CLASSES: tuple[str, ...] = (
    "target_valid_support_100",
    "target_valid_support_lt_100",
    "target_invalid_support_100",
    "edge_lt_100",
)

BANNED_SUFFIXES: tuple[str, ...] = (
    ".png",
    ".svg",
    ".html",
    ".pdf",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
)

KELVIN_OFFSET = 273.15

# ── the closed test year ─────────────────────────────────────────────

TEST_SPLIT = "test"
# The splits that are always open to the EDA. The 2026 ``inference`` split is inventory only
# and never has a thermal or feature row.
OPEN_EVAL_SPLITS: frozenset[str] = frozenset({"train", "validation"})


class ClosedSplitError(RuntimeError):
    """A step asked for the test split while ``evaluate_test`` is off."""


def evaluate_test_from_options(options: Mapping[str, object] | None) -> bool:
    """Read ``evaluate_test``; missing means the 2025 test split stays closed.

    Same rule as ``blst.model.guards.evaluate_test_from_config``: only an explicit
    ``evaluate_test: true`` opens the split, and a non-bool value is an error.
    """
    value = (options or {}).get("evaluate_test", False)
    if not isinstance(value, bool):
        raise ValueError(f"evaluate_test must be a bool, got {value!r}")
    return value


def eval_splits(evaluate_test: bool = False) -> frozenset[str]:
    """Splits that may be scanned for thermal and feature values."""
    return OPEN_EVAL_SPLITS | {TEST_SPLIT} if evaluate_test else OPEN_EVAL_SPLITS


def require_open_split(split: str, evaluate_test: bool = False) -> None:
    """Raise before any read when ``split`` is the closed test split."""
    if split == TEST_SPLIT and not evaluate_test:
        raise ClosedSplitError(
            "the test split (2025) is closed: pass evaluate_test=true (--evaluate-test) to read it"
        )


def without_closed_splits(
    frame: pd.DataFrame, evaluate_test: bool = False, column: str = "split"
) -> pd.DataFrame:
    """Drop test-split rows unless the opt-in is set. Other splits are kept as they are."""
    if evaluate_test or column not in frame.columns:
        return frame
    kept = frame.loc[frame[column].astype(str) != TEST_SPLIT]
    return kept.reset_index(drop=True)


def assert_no_closed_rows(
    frame: pd.DataFrame, evaluate_test: bool = False, column: str = "split"
) -> None:
    """Raise when a frame about to be summarised carries test-split rows without the opt-in."""
    if evaluate_test or column not in frame.columns:
        return
    if bool((frame[column].astype(str) == TEST_SPLIT).any()):
        raise ClosedSplitError("test-split rows reached a table builder with evaluate_test off")


# ── release roots ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Roots:
    """Upstream roots and the output root, all below ``BLST_DATA_ROOT`` by default."""

    training: str
    features: str
    stadtstruktur: str
    patch_index: str
    v3_manifest: str
    aoi_mask: str
    output: str

    @classmethod
    def default(cls, root: str | None = None) -> Roots:
        base = (root or data_root()).rstrip("/")
        return cls(
            training=f"{base}/training/v3",
            features=f"{base}/features/v6",
            stadtstruktur=f"{base}/evaluation/stadtstruktur/v1",
            patch_index=f"{base}/training/patch-index/v3",
            v3_manifest=(f"{base}/manifests/v4/2017-2026-cutoff-20260717T235959Z/manifest.parquet"),
            aoi_mask=f"{base}/boundaries/aoi_10m.tif",
            output=f"{base}/evaluation/eda/v3",
        )


def season_of_month(month: int | None) -> str:
    """Return the meteorological season for a calendar month."""
    if month is None:
        return "unknown"
    for name, months in SEASON_MONTHS.items():
        if month in months:
            return name
    return "unknown"


def proposal_b_fingerprint() -> str:
    """Fingerprint the approved typ-to-group map."""
    assert_crosswalk_closed()
    payload = json.dumps(
        [{"group": PROPOSAL_B[typ], "typ": typ} for typ in sorted(PROPOSAL_B)],
        sort_keys=True,
    )
    return sha256(payload.encode()).hexdigest()[:16]


def group_role(group_id: str) -> str:
    """Return the pre-registered role of one proposal-B group."""
    for spec in PROPOSAL_B_GROUPS:
        if spec.group_id == group_id:
            return spec.role
    raise KeyError(group_id)


def group_label(group_id: str) -> str:
    """Return the pre-registered label of one proposal-B group."""
    for spec in PROPOSAL_B_GROUPS:
        if spec.group_id == group_id:
            return spec.label
    raise KeyError(group_id)


__all__ = [
    "BANNED_SUFFIXES",
    "COARSE_WITHIN_TO_BETWEEN",
    "COLD_QUANTILE",
    "FLAT_STD",
    "GAP_CLASSES",
    "HOT_QUANTILE",
    "KELVIN_OFFSET",
    "MIN_WITHIN_SCENE_N",
    "NEIGHBOR_OFFSETS",
    "OPEN_EVAL_SPLITS",
    "PROPOSAL_B",
    "RELEASE_ID",
    "SEASON_MONTHS",
    "SPARSE_AREA_KM2",
    "SPARSE_EFFECTIVE_CELLS",
    "STAT_COLUMNS",
    "TEST_SPLIT",
    "ClosedSplitError",
    "Roots",
    "assert_no_closed_rows",
    "eval_splits",
    "evaluate_test_from_options",
    "group_label",
    "group_role",
    "proposal_b_fingerprint",
    "require_open_split",
    "scene_vintage",
    "season_of_month",
    "without_closed_splits",
]
