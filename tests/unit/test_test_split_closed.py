"""The 2025 test split stays closed unless ``evaluate_test: true`` is set explicitly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from blst import train
from blst.config import compose_config
from blst.model.guards import evaluate_test_from_config


def test_every_shipped_config_leaves_the_test_split_closed() -> None:
    for name in ("_base", "v6_l4_locked", "v6_l1_locked", "v6_l4_spatial_holdout"):
        assert evaluate_test_from_config(compose_config("modeling", name)) is False


def test_missing_key_means_closed_and_non_bool_is_rejected() -> None:
    assert evaluate_test_from_config(OmegaConf.create({})) is False
    with pytest.raises(ValueError, match="evaluate_test"):
        evaluate_test_from_config(OmegaConf.create({"evaluate_test": "yes"}))


def test_scoring_the_test_split_is_refused_without_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _forbidden(*_a: Any, **_k: Any) -> None:
        raise AssertionError("no test-split data module may be built")

    monkeypatch.setattr(train, "RealPatchDataModule", _forbidden)
    cfg = compose_config("modeling", "v6_l4_locked")
    with pytest.raises(RuntimeError, match="test split is closed"):
        train._score_test_once(
            cfg, object(), object(), tmp_path, export_identity=object(), ssim_range=object()
        )
