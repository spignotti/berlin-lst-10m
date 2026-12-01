"""The ported spatial error analysis rebuilds the archived reports byte for byte.

Inputs are the archived validation exports under ``$BLST_ARCHIVE/exports/spatial-analysis-runs``
(six L1/L4 matrix runs: per-patch and per-cell exports; the 2024 urban-structure shares; the
EDA scene properties; the validation-only random-forest run for the stage pair). The test skips,
naming the missing path, when the archive is absent. No test-year export is read.

Checked:
  (a) the full analysis (all five steps) writes ``spatial_error_analysis.json`` and ``.md``
      identical to ``analysis/spatial-error-final``; on the way ``run_analysis`` checks that
      every per-cell export sums to its run's per-patch export;
  (b) the per-patch-only analysis without scene properties (steps 4 and 5, random forest
      stage 4 against stage 1) writes the report stored in ``rf-stage4-vs-stage1``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from blst.evaluate import archive
from blst.evaluate import spatial_error as se

pytestmark = pytest.mark.archive

LABELS = tuple(
    f"v6m-070b33c-{arm}-seed{seed}-ep40-cos" for arm in ("l1", "l4") for seed in (0, 1, 2)
)
FILES = ("spatial_error_analysis.json", "spatial_error_analysis.md")


@pytest.fixture(scope="module")
def runs() -> Path:
    root = archive.exports_dir() / "spatial-analysis-runs"
    for rel in ("v6-val-patches", "v6-val-cells/l1-l4-r1", "inputs", "random-forest-v6-notest"):
        if not (root / rel).exists():
            pytest.skip(f"archived spatial-analysis input missing: {root / rel} (set BLST_ARCHIVE)")
    return root


def _reference(runs: Path, stage: int) -> Path:
    (run_dir,) = sorted((runs / "random-forest-v6-notest").glob("random-forest-v6-val-full-*[0-9]"))
    return run_dir / f"eval_stage{stage}_validation_patches.parquet"


def _assert_same(out: Path, stored: Path) -> None:
    for name in FILES:
        assert (out / name).read_bytes() == (stored / name).read_bytes(), name


def test_full_analysis_matches_the_final_report(runs: Path, tmp_path: Path) -> None:
    stored = archive.archive_root() / "analysis" / "spatial-error-final"
    if not stored.is_dir():
        pytest.skip(f"archived report missing: {stored}")
    config = se.AnalysisConfig(
        run_labels=LABELS,
        arm_a="L4",
        arm_b="L1",
        patch_export_root=runs / "v6-val-patches",
        cell_export_root=runs / "v6-val-cells" / "l1-l4-r1",
        stadtstruktur_shares=runs / "inputs" / "shares-2024.parquet",
        scene_properties=runs / "inputs" / "lst_distribution.parquet",
        reference_a=_reference(runs, 4),
        reference_b=_reference(runs, 1),
    )
    report = se.run_analysis(config)
    assert report["skipped"] == {}
    se.write_outputs(report, tmp_path)
    _assert_same(tmp_path, stored)


def test_patch_only_analysis_matches_the_stage_pair_report(runs: Path, tmp_path: Path) -> None:
    stored = runs / "rf-stage4-vs-stage1"
    config = se.AnalysisConfig(
        run_labels=LABELS,
        arm_a="L4",
        arm_b="L1",
        patch_export_root=runs / "v6-val-patches",
        reference_a=_reference(runs, 4),
        reference_b=_reference(runs, 1),
    )
    se.write_outputs(se.run_analysis(config), tmp_path)
    _assert_same(tmp_path, stored)
