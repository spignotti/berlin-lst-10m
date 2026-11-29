"""The evaluation code rebuilds the stored result tables from the stored per-patch exports.

Needs the archived validation exports (``$BLST_ARCHIVE``, default ``~/vertex-runs``) and skips,
naming the missing directory, otherwise. Nothing here reads a test-split export.

Compared with the copies under ``provenance/vertex-runs/results/analysis``:
  (a) the validation-2024 summary table, ``pairs-summary.json`` and the 14 pair files
      (bootstrap B=10000, rng seed 0);
  (b) the spatial-holdout tables of the nine arms, and with the naive and random-forest
      baselines (the TESSERA rows and section of the stored tables are not rebuilt: that arm is
      not ported);
  (c) the cv5 fold summary and the out-of-fold K;
  (d) the epoch-curve report (without its TESSERA blocks).

Tables are compared number by number: the text around the numbers must be identical, and every
number may differ by at most one unit of its last printed digit (the code is deterministic; on
the reference machine the difference is 0). JSON values are compared with ``JSON_TOL``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from blst.evaluate import archive, val2024
from blst.evaluate.cli import main

pytestmark = pytest.mark.archive

STORED = Path(__file__).resolve().parents[2] / "provenance/vertex-runs/results/analysis"
JSON_TOL = 1e-12
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


@pytest.fixture(scope="module")
def root() -> Path:
    base = archive.archive_root()
    exports = base / "exports"
    for part in ("matrix", "holdout", "cv", "baselines", "epoch-metrics", "random-forest-runs"):
        if not (exports / part).is_dir():
            pytest.skip(f"archived exports missing: {exports / part} (set BLST_ARCHIVE)")
    return base


def _numbers(line: str) -> tuple[str, list[str]]:
    tokens = _NUMBER.findall(line)
    return _NUMBER.sub("#", line), tokens


def compare_text(new: str, stored: str) -> float:
    """Assert equal skeletons and numbers within one printed unit; return the max difference."""
    new_lines = [x.rstrip() for x in new.splitlines() if x.strip()]
    old_lines = [x.rstrip() for x in stored.splitlines() if x.strip()]
    assert len(new_lines) == len(old_lines), f"{len(new_lines)} lines vs stored {len(old_lines)}"
    worst = 0.0
    for i, (a, b) in enumerate(zip(new_lines, old_lines, strict=True), start=1):
        skeleton_a, nums_a = _numbers(a)
        skeleton_b, nums_b = _numbers(b)
        assert skeleton_a == skeleton_b, f"line {i}:\n new   {a[:200]}\n stored {b[:200]}"
        for x, y in zip(nums_a, nums_b, strict=True):
            decimals = len(y.split(".")[1]) if "." in y else 0
            diff = abs(float(x) - float(y))
            assert diff <= 10.0**-decimals * (1 + 1e-9), f"line {i}: {x} vs stored {y}"
            worst = max(worst, diff)
    return worst


def compare_json(
    new: object, stored: object, path: str = "", skip: frozenset[str] = frozenset()
) -> float:
    """Walk two JSON values; numbers within ``JSON_TOL``, strings equal unless the key is skipped."""
    worst = 0.0
    if isinstance(stored, dict):
        assert isinstance(new, dict) and set(new) == set(stored), f"{path}: keys differ"
        for key in stored:
            worst = max(worst, compare_json(new[key], stored[key], f"{path}/{key}", skip))
    elif isinstance(stored, list):
        assert isinstance(new, list) and len(new) == len(stored), f"{path}: length differs"
        for i, (x, y) in enumerate(zip(new, stored, strict=True)):
            worst = max(worst, compare_json(x, y, f"{path}[{i}]", skip))
    elif isinstance(stored, bool) or stored is None:
        assert new == stored, path
    elif isinstance(stored, (int, float)):
        assert isinstance(new, (int, float)), path
        diff = abs(new - stored)
        assert diff <= JSON_TOL, f"{path}: {new} vs stored {stored}"
        worst = max(worst, float(diff))
    elif not any(part in skip for part in re.split(r"[/\[\]]+", path)):
        assert new == stored, f"{path}: {new!r} vs stored {stored!r}"
    return worst


def _without_tessera(text: str) -> str:
    """Drop the TESSERA rows and the TESSERA section of a stored holdout or epoch table."""
    kept: list[str] = []
    skipping = False
    for line in text.splitlines():
        if line.startswith("## "):
            skipping = line.startswith("## TESSERA")
        if skipping or "TESSERA" in line:
            continue
        kept.append(line)
    return "\n".join(kept)


def _without_tessera_blocks(text: str) -> str:
    """Epoch report: drop the invocations (each starts with the note line) of the TESSERA arm."""
    note = text.splitlines()[0]
    parts = text.split(note + "\n")[1:]
    return "".join(note + "\n" + part for part in parts if "TESSERA" not in part)


def test_val2024_pairs_and_summary(root: Path, tmp_path: Path) -> None:
    """(a) 14 pairs, verdict table and pairs-summary.json at B=10000."""
    pairs_dir = tmp_path / "pairs"
    val2024.run_pairs(pairs_dir, root=root, log=lambda _line: None)
    stored = STORED / "val2024"

    table = val2024.summary_table(pairs_dir)
    worst_table = compare_text(table, (stored / "summary-val2024.md").read_text(encoding="utf-8"))

    summary = val2024.write_pairs_summary(pairs_dir, tmp_path / "pairs-summary.json")
    assert summary["differences_to_note"] == []
    worst_json = compare_json(
        summary, json.loads((stored / "pairs-summary.json").read_text(encoding="utf-8"))
    )

    # Pair files: every number identical; run ids and the (anonymised) checkpoint URIs and the
    # replication note carry names that differ between the archived copies and these inputs.
    skip = frozenset({"checkpoints", "run_ids", "replication_note"})
    names = sorted(p.name for p in (stored / "pairs").glob("*.json"))
    assert names == sorted(f"{pair.name}.json" for pair in val2024.PAIRS)
    for name in names:
        new = json.loads((pairs_dir / name).read_text(encoding="utf-8"))
        old = json.loads((stored / "pairs" / name).read_text(encoding="utf-8"))
        worst_json = max(worst_json, compare_json(new, old, skip=skip))
        if not name.startswith("C_") or "Naive" not in name:  # the naive note names a run id
            compare_text(
                (pairs_dir / name.replace(".json", ".md")).read_text(encoding="utf-8"),
                (stored / "pairs" / name.replace(".json", ".md")).read_text(encoding="utf-8"),
            )
    print(f"val2024: max |difference| table {worst_table}, json {worst_json}")
    assert worst_json <= JSON_TOL


def _holdout(archive_mode: str, tmp_path: Path, *extra: str) -> str:
    prefix = tmp_path / f"holdout-{archive_mode}"
    code = main(["holdout", "--archive", archive_mode, "--output-prefix", str(prefix), *extra])
    assert code == 0
    return prefix.with_suffix(".md").read_text(encoding="utf-8")


def test_holdout_all_arms(root: Path, tmp_path: Path) -> None:
    """(b) 9 arms, matrix and holdout models: strata, G, K, families A and B, stage-2 trigger."""
    new = _holdout("all-arms", tmp_path)
    worst = compare_text(new, (STORED / "holdout-all-arms-3seeds.md").read_text(encoding="utf-8"))
    print(f"holdout all arms: max |difference| {worst}")


def test_holdout_with_baselines(root: Path, tmp_path: Path) -> None:
    """(b) the same plus naive and random-forest baselines, without the TESSERA rows."""
    new = _holdout("baselines", tmp_path)
    stored = (STORED / "holdout-tessera-3seeds.md").read_text(encoding="utf-8")
    worst = compare_text(new, _without_tessera(stored))
    print(f"holdout with baselines: max |difference| {worst}")


def test_holdout_with_baselines_overpass(root: Path, tmp_path: Path) -> None:
    """(b) overpass sensitivity next to every estimate, without the TESSERA rows."""
    new = _holdout("baselines", tmp_path, "--overpass-sensitivity")
    stored = (STORED / "holdout-tessera-3seeds-overpass.md").read_text(encoding="utf-8")
    worst = compare_text(new, _without_tessera(stored))
    print(f"holdout overpass: max |difference| {worst}")


def test_cv5_folds_and_out_of_fold(root: Path, tmp_path: Path) -> None:
    """(c) five folds of L1 and L4 (seed 0), K and G over the folds, out-of-fold summary."""
    new = _holdout("cv5", tmp_path)
    worst = compare_text(new, (STORED / "cv5-l1-l4.md").read_text(encoding="utf-8"))
    print(f"cv5: max |difference| {worst}")


def test_epoch_curve(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """(d) best, last and mean(36-40) validation MAE per arm and seed group."""
    assert main(["epoch-curve", "--archive"]) == 0
    new = capsys.readouterr().out
    stored = (STORED / "epoch-curve.md").read_text(encoding="utf-8")
    worst = compare_text(new, _without_tessera_blocks(stored))
    print(f"epoch curve: max |difference| {worst}")
