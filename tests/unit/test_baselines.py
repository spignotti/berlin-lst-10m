"""Random forest and naive baseline: stage selection, pool, fit/predict, and the closed test year."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from blst import baselines
from blst.config import compose_config
from blst.model import random_forest as rf
from blst.model.contracts import REAL_PATCH_CELLS, REAL_PATCH_PX
from blst.model.patches import PatchRef, RealSample, RealSampleMeta

N_V6 = 22
_FINGERPRINTS = {"index_policy_hash": "idx", "source_policy_hash": "src", "patches_total": "7"}


@pytest.fixture(autouse=True)
def _stub_fingerprints(monkeypatch: pytest.MonkeyPatch, tmp_path_factory, write_ssim_artifact):  # noqa: ANN001
    from blst.model import ssim_range

    artifact = write_ssim_artifact(
        tmp_path_factory.mktemp("ssim") / "v1.yaml", fingerprints=_FINGERPRINTS
    )
    monkeypatch.setattr(ssim_range, "SSIM_DATA_RANGE_ARTIFACT", artifact)
    for module in ("blst.model.baseline", "blst.model.random_forest"):
        monkeypatch.setattr(f"{module}.patch_index_fingerprints", lambda _root: dict(_FINGERPRINTS))


def _sample(ref: PatchRef, n_channels: int, seed: int) -> RealSample:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n_channels, REAL_PATCH_PX, REAL_PATCH_PX)).astype(np.float32)
    prior = np.full((1, REAL_PATCH_PX, REAL_PATCH_PX), 290.0, dtype=np.float32)
    target = (290.0 + rng.normal(size=(1, REAL_PATCH_CELLS, REAL_PATCH_CELLS))).astype(np.float32)
    mask = np.ones((1, REAL_PATCH_CELLS, REAL_PATCH_CELLS), dtype=bool)
    mask[:, 0, :] = False
    meta = RealSampleMeta(
        patch_id=ref.patch_id,
        scene_id=ref.scene_id,
        split=ref.split,
        year=ref.year,
        row=ref.row,
        col=ref.col,
        filled_feature_pixels=0,
    )
    return RealSample(meta, features, prior, target, mask)


def _ref(patch_id: str, split: str, year: int, row: int) -> PatchRef:
    return PatchRef(patch_id, f"LC08_{split}", "S2_X", split, year, row, 0, 240, "m")


class _Reader:
    def __init__(self, n_channels: int = N_V6, log: list[PatchRef] | None = None) -> None:
        self.exclusions: Counter[str] = Counter()
        self.scaler = object()
        self.cfg = type("Source", (), {"aggregation": "arithmetic"})()
        self.n_channels = n_channels
        self.log = log if log is not None else []

    def read_patch(self, ref: PatchRef) -> RealSample:
        self.log.append(ref)
        return _sample(ref, self.n_channels, seed=len(self.log))


# ── method ───────────────────────────────────────────────────────────────


def test_stages_are_the_v6_ladder() -> None:
    widths = [len(rf.resolve_stage_selection(s).names) for s in (1, 2, 3, 4)]
    assert widths == [10, 16, 18, 22]
    assert rf.resolve_stage_selection(4).feature_order == "v6_registry"
    with pytest.raises(ValueError, match="stage must be one of"):
        rf.resolve_stage_selection(5)


def test_pool_fit_predict_round_trip(tmp_path: Path) -> None:
    refs = [_ref(f"p{i}", "train", 2018, i * REAL_PATCH_CELLS) for i in range(3)]
    pool = rf.collect_train_pool(_Reader(), refs, max_cells=1000, seed=0)  # type: ignore[arg-type]
    assert pool.features.shape == (3 * 240, N_V6)
    assert pool.candidate_cells == 3 * 240 and pool.duplicate_cells == 0
    spec = rf.ForestSpec(n_estimators=2, max_depth=3, n_jobs=1)
    prior_100m = np.full((REAL_PATCH_CELLS, REAL_PATCH_CELLS), 290.0, dtype=np.float32)
    sample = _sample(refs[0], N_V6, 99)
    for stage_no, width in ((1, 11), (4, 23)):
        stage = rf.resolve_stage_selection(stage_no)
        matrix = rf.stage_matrix(pool.features, pool.prior_100m, stage)
        assert matrix.shape == (pool.selected_cells, width)
        model = spec.build().fit(matrix, pool.residual_k)
        path = str(tmp_path / f"s{stage_no}.skops")
        rf.write_model(model, path)
        assert rf.verify_replay(model, path, matrix, rows=64)["identical"]
        residual = rf.predict_10m(rf.load_model(path), sample.features, prior_100m, stage)
        assert residual.shape == (REAL_PATCH_PX, REAL_PATCH_PX) and np.isfinite(residual).all()


def test_reservoir_is_capped_and_seeded() -> None:
    refs = [_ref(f"p{i}", "train", 2018, i * REAL_PATCH_CELLS) for i in range(3)]
    a = rf.collect_train_pool(_Reader(), refs, max_cells=100, seed=0)  # type: ignore[arg-type]
    b = rf.collect_train_pool(_Reader(), refs, max_cells=100, seed=0)  # type: ignore[arg-type]
    assert a.selected_cells == 100
    assert rf.train_rows_digest(a.keys) == rf.train_rows_digest(b.keys)
    np.testing.assert_array_equal(a.features, b.features)


def test_unaligned_anchor_and_wrong_width_fail_closed() -> None:
    with pytest.raises(RuntimeError, match="stride"):
        rf.collect_train_pool(_Reader(), [_ref("p", "train", 2018, 3)], max_cells=10, seed=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="22 feature channels"):
        rf.collect_train_pool(_Reader(28), [_ref("p", "train", 2018, 0)], max_cells=10, seed=0)  # type: ignore[arg-type]


def test_forest_spec_is_frozen() -> None:
    cfg = compose_config("modeling", "random_forest_v6")
    assert rf.ForestSpec.from_config(cfg).payload() == {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_leaf": 5,
        "max_features": 1.0,
        "bootstrap": True,
        "criterion": "squared_error",
        "random_state": 0,
        "n_jobs": 2,
    }
    with pytest.raises(ValueError, match="200 trees"):
        rf.ForestSpec.from_config(
            compose_config("modeling", "random_forest_v6", ["forest.n_estimators=5"])
        )


# ── the closed test year ─────────────────────────────────────────────────


def _install(monkeypatch: pytest.MonkeyPatch) -> dict:
    pool = [
        _ref(f"{split}-{i}", split, year, i * REAL_PATCH_CELLS)
        for split, year, count in (("train", 2018, 3), ("validation", 2024, 2), ("test", 2025, 2))
        for i in range(count)
    ]
    state: dict = {"read": []}

    def fake_refs(_source, *, splits, **_kwargs):
        state["requested"] = tuple(splits)
        return [ref for ref in pool if ref.split in splits]

    monkeypatch.setattr(baselines, "load_patch_refs", fake_refs)
    monkeypatch.setattr("blst.model.baseline.load_patch_refs", fake_refs)
    monkeypatch.setattr(baselines, "RealPatchReader", lambda _s: _Reader(log=state["read"]))
    monkeypatch.setattr(baselines, "assert_scaler_spec_matches", lambda *a, **k: None)
    return state


def _cfg(name: str, tmp_path: Path, *extra: str):
    small = ["forest.n_estimators=2", "forest.max_depth=3", "max_cells=200"]
    return compose_config("modeling", name, [f"output_root={tmp_path / 'out'}", *small, *extra])


def test_forest_run_never_reads_test_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = _install(monkeypatch)
    assert baselines.run_forest(_cfg("random_forest_v6_smoke", tmp_path), run_id="r") == 0
    assert state["requested"] == ("train", "validation")
    assert state["read"] and all(ref.split != "test" for ref in state["read"])
    report = json.loads((tmp_path / "out" / "random_forest_report.json").read_text())
    assert report["scope"]["test_split"] == "skipped"
    assert report["feature_schema_version"] == 5
    for stage in report["stages"].values():
        assert set(stage["splits"]) == {"validation"}
    assert sorted(p.name for p in (tmp_path / "out").glob("eval_*")) == [
        f"eval_stage{s}_validation_patches.parquet" for s in (1, 2, 3, 4)
    ]


def test_forest_scores_test_only_with_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = _install(monkeypatch)
    cfg = _cfg("random_forest_v6_smoke", tmp_path, "evaluate_test=true")
    assert baselines.run_forest(cfg, run_id="r") == 0
    assert state["requested"] == ("train", "validation", "test")
    report = json.loads((tmp_path / "out" / "random_forest_report.json").read_text())
    assert "test_split" not in report["scope"]


def test_listing_test_in_splits_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state = _install(monkeypatch)
    cfg = _cfg("random_forest_v6_smoke", tmp_path, "splits=[validation,test]")
    with pytest.raises(ValueError, match="evaluate_test=true"):
        baselines.run_forest(cfg, run_id="r")
    naive_cfg = compose_config(
        "modeling", "baseline_v6", [f"output_root={tmp_path}", "splits=[train,validation,test]"]
    )
    with pytest.raises(ValueError, match="evaluate_test=true"):
        baselines.run_naive(naive_cfg, run_id="r")
    assert "requested" not in state


def test_full_profile_requires_every_patch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state = _install(monkeypatch)
    cfg = compose_config(
        "modeling", "random_forest_v6", [f"output_root={tmp_path}", "max_patches_per_split=1"]
    )
    with pytest.raises(ValueError, match="full RF requires all patches"):
        baselines.run_forest(cfg, run_id="r")
    assert "requested" not in state


def test_naive_run_is_train_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state = _install(monkeypatch)
    cfg = compose_config("modeling", "baseline_v6", [f"output_root={tmp_path}"])
    assert baselines.run_naive(cfg, run_id="r") == 0
    assert state["requested"] == ("train", "validation")
    report = json.loads((tmp_path / "baseline_report.json").read_text())
    assert set(report["splits"]) == {"train", "validation"}
    # The naive prediction is the 1000 m block mean: a constant 290 K prior here.
    assert report["splits"]["validation"]["mae"] > 0
    assert (tmp_path / "eval_validation_patches.parquet").is_file()


def test_shipped_configs_read_the_v3_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLST_DATA_ROOT", "gs://YOUR-BUCKET")
    for name in ("random_forest_v6", "random_forest_v6_smoke", "baseline_v6"):
        cfg = compose_config("modeling", name)
        baselines.check_v6_chain(cfg)
        assert cfg.evaluate_test is False
    drifted = compose_config("modeling", "random_forest_v6", ["features_root=gs://x/features/v3"])
    with pytest.raises(ValueError, match="v3 data chain"):
        baselines.check_v6_chain(drifted)
