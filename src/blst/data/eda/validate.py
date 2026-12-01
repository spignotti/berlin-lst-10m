"""Check an EDA directory against the pre-registered contract.

Before any table value is read, the identity columns (``split``, ``year``) of every table are
checked: a directory of a closed run (``evaluate_test`` false or missing in ``summary.json``)
must not carry a row of the test split or the test year, and the check stops there if it does.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from blst.data.eda.frames import frames_self_check
from blst.data.eda.load import read_frame
from blst.data.eda.pipeline import expected_policy
from blst.data.eda.rules import (
    BANNED_SUFFIXES,
    PROPOSAL_B,
    RELEASE_ID,
    TEST_SPLIT,
    eval_splits,
    proposal_b_fingerprint,
)
from blst.data.eda.stats import quantiles_monotone, self_check
from blst.data.features.contracts import FEATURE_SCHEMA_VERSION_V6, feature_schema
from blst.data.stadtstruktur.class_review import PROPOSAL_B_GROUPS
from blst.data.training.contracts import SPLIT_BY_YEAR

TABLES = (
    "inventory_by_split_year_season.parquet",
    "exclusions.parquet",
    "eligibility_gap.parquet",
    "eligibility_gap_cells.parquet",
    "eligibility_rates.parquet",
    "coverage_cells.parquet",
    "patch_acceptance.parquet",
    "lst_distribution.parquet",
    "lst_scene_anomaly.parquet",
    "lst_between_within.parquet",
    "lst_block_1000m.parquet",
    "neighbor_gradients.parquet",
    "hot_cold_counts.parquet",
    "feature_distribution.parquet",
    "feature_within_between.parquet",
    "correlation.parquet",
    "stadtstruktur_support.parquet",
    "stadtstruktur_lst.parquet",
    "stadtstruktur_feature_profile.parquet",
)
_TEST_YEARS = frozenset(year for year, split in SPLIT_BY_YEAR.items() if split == TEST_SPLIT)


def _banned(root: Path) -> list[str]:
    failures = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in BANNED_SUFFIXES:
            failures.append(f"visual output is present: {path.name}")
    return failures


def _quantile_failures(frame: pd.DataFrame) -> list[str]:
    failures = []
    observed = frame[frame["weighting"].astype(str) == "observation"]
    for record in observed.itertuples(index=False):
        names = ("n", "min", "q05", "q25", "median", "q75", "q95", "max")
        stats = {name: getattr(record, name) for name in names}
        if not quantiles_monotone(stats):
            failures.append(f"quantiles are not monotone for {getattr(record, 'grain', '')}")
            break
    return failures


def closed_run_failures(eda_dir: Path) -> list[str]:
    """Test-split or test-year rows in a directory that claims to be closed.

    Reads only the ``split`` and ``year`` columns of each table, never a value column.
    """
    failures: list[str] = []
    for path in sorted((eda_dir / "tables").glob("*.parquet")) + [
        eda_dir / "audit" / "manifest.parquet"
    ]:
        if not path.exists():
            continue
        names = set(pq.ParquetFile(path).schema_arrow.names)
        columns = sorted(names & {"split", "year"})
        if not columns:
            continue
        identity = pd.read_parquet(path, columns=columns)
        if "split" in columns and (identity["split"].astype(str) == TEST_SPLIT).any():
            failures.append(f"{path.name} has test-split rows but the run was closed")
        if "year" in columns:
            years = pd.to_numeric(identity["year"], errors="coerce").dropna().astype(int)
            if years.isin(_TEST_YEARS).any():
                failures.append(f"{path.name} has test-year rows but the run was closed")
    return failures


def validate(
    eda_dir: Path,
    manifest_uri: str,
    training_root: str | None = None,
) -> list[str]:
    """Return contract failures for one EDA directory.

    ``training_root``, when given, must equal the root recorded in the summary.
    """
    failures = [*self_check(), *frames_self_check(), *_banned(eda_dir)]
    summary_path = eda_dir / "summary.json"
    if not summary_path.exists():
        return [*failures, "summary.json is missing"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    evaluate_test = summary.get("evaluate_test", False)
    if not isinstance(evaluate_test, bool):
        return [*failures, f"evaluate_test in summary.json is {evaluate_test!r}, not a bool"]
    if not evaluate_test:
        leaked = closed_run_failures(eda_dir)
        if leaked:
            return [*failures, *leaked]
    v3_hash = summary.get("v3_config_hash")
    if not v3_hash:
        failures.append("v3_config_hash is missing")
    else:
        if summary.get("release_id") != RELEASE_ID:
            failures.append(f"release_id is {summary.get('release_id')}")
        if training_root is not None and summary.get("training_root", "").rstrip("/") != (
            training_root.rstrip("/")
        ):
            failures.append(f"training_root is {summary.get('training_root')}")
        if summary.get("training_policy_hash") != expected_policy({"v3_config_hash": v3_hash}):
            failures.append("training policy hash does not match the v6 policy")
    if summary.get("proposal_b_fingerprint") != proposal_b_fingerprint():
        failures.append("proposal B fingerprint does not match the code")
    if summary.get("scaler_policy_hash") != summary.get("training_policy_hash"):
        failures.append("scaler policy hash differs from the training policy hash")
    if int(summary.get("population", {}).get("n_observations", 0)) <= 0:
        failures.append("population has no observations")
    for name in TABLES:
        if not (eda_dir / "tables" / name).exists():
            failures.append(f"missing table {name}")
    if any(item.startswith("missing table") for item in failures):
        return failures

    thermal = pd.read_parquet(eda_dir / "tables" / "lst_distribution.parquet")
    if (thermal["year"].dropna().astype(int) == 2026).any():
        failures.append("2026 appears in the LST distribution")
    if thermal["split"].dropna().astype(str).isin(["inference"]).any():
        failures.append("inference split appears in the LST distribution")
    failures.extend(_quantile_failures(thermal))

    blocks = pd.read_parquet(eda_dir / "tables" / "lst_block_1000m.parquet")
    if (blocks["n_eligible"] > 100).any():
        failures.append("a 1 km block has more than 100 eligible cells")
    if (blocks["coverage"] > 1.0 + 1e-9).any():
        failures.append("a 1 km block coverage exceeds 1")

    support = pd.read_parquet(eda_dir / "tables" / "stadtstruktur_support.parquet")
    proposal = support[support["level"].astype(str) == "proposal_b"]
    known = set(PROPOSAL_B.values())
    unknown = sorted(set(proposal["class_id"].astype(str)) - known)
    if unknown:
        failures.append(f"proposal B table has unknown groups: {unknown[:5]}")
    present = set(proposal["class_id"].astype(str))
    for required in ("water", "construction"):
        if required not in present:
            failures.append(f"{required} is missing from the proposal B support")
    roles = {spec.group_id: spec.role for spec in PROPOSAL_B_GROUPS}
    for record in proposal.itertuples(index=False):
        expected = roles.get(str(record.class_id))
        if expected is not None and str(record.role) != expected:
            failures.append(f"{record.class_id} role is {record.role}")
            break

    weighted = pd.read_parquet(eda_dir / "tables" / "stadtstruktur_lst.parquet")
    broken = weighted[(weighted["n"] > 0) & ~(weighted["weight_sum_m2"] > 0)]
    if len(broken):
        failures.append("a class row has observations and a zero area weight")

    features = pd.read_parquet(eda_dir / "tables" / "feature_distribution.parquet")
    found = set(features["channel"].astype(str))
    if found != set(feature_schema(FEATURE_SCHEMA_VERSION_V6).names):
        failures.append("feature distribution does not cover the v6 feature roster")

    gap = pd.read_parquet(eda_dir / "tables" / "eligibility_gap.parquet")
    if (gap["target_valid_support_100"] != gap["provenance_eligible"]).any():
        failures.append("scanned eligibility does not match provenance")
    audit = pd.read_parquet(eda_dir / "audit" / "manifest.parquet")
    split_filter = None if evaluate_test else [("split", "!=", TEST_SPLIT)]
    source = read_frame(manifest_uri, split_filter)
    audit_ids = set(audit["scene_id"].astype(str))
    source_ids = set(source["scene_id"].astype(str))
    if audit_ids != source_ids:
        failures.append("audit manifest scene ids differ from the training manifest")
    merged = audit.merge(source, on="scene_id", suffixes=("_audit", "_source"))
    if (merged["eligible_cells_audit"] != merged["eligible_cells_source"]).any():
        failures.append("audit eligible counts differ from the training manifest")
    scanned = gap.merge(audit, on="scene_id", suffixes=("_gap", "_audit"))
    if (scanned["target_valid_support_100"] != scanned["eligible_cells"]).any():
        failures.append("gap eligibility does not match the manifest")
    allowed = eval_splits(evaluate_test)
    if not set(gap["split"].astype(str)) <= allowed:
        failures.append("gap table contains a split that was not open for this run")
    return failures
