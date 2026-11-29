"""cloud/evidence.py: a missing ``evaluate_test`` means the test split is closed."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def evidence():
    spec = importlib.util.spec_from_file_location("blst_cloud_evidence", REPO / "cloud" / "evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_evaluate_test_means_closed(evidence) -> None:
    summary = {"max_epochs": 1, "test": {"skipped": True}, "resolved_config": {}}
    assert evidence.run_status([{}], summary) == (True, True)
    assert evidence.run_status([{}], {"max_epochs": 1, "test": {"skipped": True}}) == (True, True)


def test_missing_evaluate_test_with_scored_test_is_rejected(evidence) -> None:
    summary = {"max_epochs": 1, "test": {"mae": 1.0}, "resolved_config": {}}
    with pytest.raises(ValueError, match="not marked skipped"):
        evidence.run_status([{}], summary)


def test_explicit_opt_in_still_allows_scored_test(evidence) -> None:
    summary = {"max_epochs": 1, "test": {"mae": 1.0}, "resolved_config": {"evaluate_test": True}}
    assert evidence.run_status([{}], summary) == (True, False)
