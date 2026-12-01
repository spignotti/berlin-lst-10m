"""TESSERA-arm guards: val 2024 / test 2025 map to their splits, 2026 refused; training lock."""

from __future__ import annotations

import pytest
from blst.config import compose_config

from blst.data.embeddings.guards import (
    assert_tessera_eval_year,
    assert_tessera_not_2026,
)
from blst.data.embeddings.tessera import TesseraYearError
from blst.model.guards import (
    assert_tessera_training_lock,
    contract_invariants,
    guard_modeling_config,
)


def test_eval_years_map_to_existing_splits() -> None:
    assert assert_tessera_eval_year(2024) == "validation"
    assert assert_tessera_eval_year(2025) == "test"
    assert assert_tessera_eval_year(2020) == "train"


def test_2026_excluded_for_tessera_arm() -> None:
    with pytest.raises(TesseraYearError, match="excludes 2026"):
        assert_tessera_eval_year(2026)
    with pytest.raises(TesseraYearError, match="excludes 2026"):
        assert_tessera_not_2026(2026)
    # Training years pass the 2026 guard silently.
    assert_tessera_not_2026(2023)


def test_tessera_arm_config_reuses_eval_path() -> None:
    cfg = compose_config("modeling", "tessera_arm")
    # Same frozen split/contract surface as the main arm: no new split.
    assert list(cfg.data.splits) == ["train", "validation"]
    contract_invariants(cfg)
    assert cfg.contract.feature_order == "v6_registry"
    assert cfg.data.tessera_enabled is True
    assert cfg.model.tessera_adapter_width == 8


def _launched(name: str, *extra: str):  # noqa: ANN202
    return compose_config(
        "modeling",
        name,
        [
            "seed=0",
            "trainer.max_epochs=40",
            "output_root=data/runs/x/seed-0",
            "trainer.lr_schedule.name=cosine",
            "evaluate_test=false",
            "+data.patch_cache.source=prebuilt",
            *extra,
        ],
    )


def test_training_lock_admits_both_tessera_configs() -> None:
    for name in ("tessera_arm", "tessera_arm_spatial_holdout"):
        guard_modeling_config(_launched(name), name)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("evaluate_test=true", "evaluate_test must be false"),
        ("data.tessera_enabled=false", "data.tessera_enabled must be true"),
        ("data.tessera_embeddings_root=gs://other/embeddings", "tessera_embeddings_root"),
        ("model.base_width=16", "model.base_width"),
        ("output_root=gs://bucket/out", "output_root"),
    ],
)
def test_training_lock_refuses_drift(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        assert_tessera_training_lock(_launched("tessera_arm", override))


def test_tessera_config_is_not_a_matrix_arm() -> None:
    cfg = _launched("tessera_arm")
    with pytest.raises(ValueError, match="its own ablation_arm"):
        guard_modeling_config(cfg, "v6_l4_locked")
