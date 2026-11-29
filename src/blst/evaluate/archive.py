"""Where the archived validation exports of the thesis runs live on disk.

``$BLST_ARCHIVE`` names the archive root; without it ``~/vertex-runs`` is used. The root is
resolved when a function is called, so no machine path is stored in the repository. Only
validation exports are addressed here; the archive's test-year material is never listed.
"""

from __future__ import annotations

import os
from pathlib import Path

ARCHIVE_ENV = "BLST_ARCHIVE"
SEEDS = (0, 1, 2)
ARMS = ("L1", "L2", "L3", "L4", "L5", "LOO-M", "LOO-S", "NO-NDVI-NDWI", "NO-RED-NIR-IDX")
MATRIX_PREFIX = "v6m-070b33c"


def archive_root() -> Path:
    """``$BLST_ARCHIVE`` or ``~/vertex-runs`` (resolved at call time)."""
    override = os.environ.get(ARCHIVE_ENV)
    return Path(override).expanduser() if override else Path.home() / "vertex-runs"


def exports_dir(root: Path | None = None) -> Path:
    return (root or archive_root()) / "exports"


def _sorted(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda p: p.name)


def matrix_export(arm: str, seed: int, root: Path | None = None) -> Path:
    """Per-patch validation export of one matrix run (arm L1 ... NO-RED-NIR-IDX, seed 0-2)."""
    label = f"{MATRIX_PREFIX}-{arm.lower()}-seed{seed}-ep40-cos"
    return exports_dir(root) / "matrix" / f"{label}.parquet"


def matrix_exports(arm: str, root: Path | None = None) -> list[Path]:
    return [matrix_export(arm, seed, root) for seed in SEEDS]


def all_matrix_exports(root: Path | None = None) -> list[Path]:
    return _sorted(list((exports_dir(root) / "matrix").glob("v6m-*.parquet")))


def all_holdout_exports(root: Path | None = None) -> list[Path]:
    return _sorted(list((exports_dir(root) / "holdout").glob("v6sh-*.parquet")))


def naive_export(root: Path | None = None) -> Path:
    return exports_dir(root) / "baselines" / "naive-20261118" / "eval_validation_patches.parquet"


def _single(pattern_dir: Path, pattern: str) -> Path:
    found = _sorted(list(pattern_dir.glob(pattern)))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one file {pattern_dir}/{pattern}, found {len(found)}")
    return found[0]


def random_forest_export(stage: int, root: Path | None = None) -> Path:
    """Validation export of the random forest, stage 1 or 4 (the full-training run)."""
    return _single(
        exports_dir(root) / "random-forest-runs",
        f"*/eval_stage{stage}_validation_patches.parquet",
    )


def spatial_random_forest_export(stage: int, root: Path | None = None) -> Path:
    """Random-forest export that the spatial-holdout evaluation read (validation-only run)."""
    return _single(
        exports_dir(root) / "spatial-analysis-runs" / "random-forest-v6-notest",
        f"random-forest-v6-val-full-*[0-9]/eval_stage{stage}_validation_patches.parquet",
    )


def cv_fold_exports(fold: int, root: Path | None = None) -> list[Path]:
    """L1 and L4 holdout exports of one cross-validation fold (seed 0)."""
    return _sorted(
        list((exports_dir(root) / "cv").glob(f"v6cv-dd6805d-l[14]-cv5-fold{fold}-*.parquet"))
    )


def epoch_metrics_matrix(arm: str, root: Path | None = None) -> list[Path]:
    return _sorted(
        list((exports_dir(root) / "epoch-metrics").glob(f"matrix-{arm.lower()}-seed*.json"))
    )


def epoch_metrics_holdout(arm: str, root: Path | None = None) -> list[Path]:
    return _sorted(
        list(
            (exports_dir(root) / "holdout").glob(
                f"v6sh-*-{arm.lower()}-seed*-ep40-cos-notest.epoch_metrics.json"
            )
        )
    )
