"""Spatial holdout cross-validation ``cv5``: partition rule, files, guard, evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from blst import train as run_module
from blst.model import spatial_holdout as sh
from blst.model.channels import V6_ABLATION_ARMS
from blst.model.guards import assert_spatial_holdout, guard_modeling_config
from blst.model.patches import RealSourceConfig

_REPO = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO / "configs" / "modeling"
_V1 = sh.ASSIGNMENT_DIR / "v1.json"
FOLDS = sh.SPATIAL_HOLDOUT_CV_ASSIGNMENTS
_RUN_OVERRIDES = [
    "seed=0",
    "trainer.max_epochs=40",
    "trainer.lr_schedule.name=cosine",
    "evaluate_test=false",
]
_CV_CONFIGS = ("v6_l1_spatial_holdout", "v6_l4_spatial_holdout")
_OTHER_CONFIGS = sorted(set(sh.SPATIAL_HOLDOUT_CONFIG_ARMS) - set(_CV_CONFIGS))
# (blocks, anchors, train patches, validation patches) per fold: the owner's expected result
_EXPECTED = [(9, 49, 1100, 199), (9, 54, 1107, 201), (9, 54, 1100, 204), (9, 54, 1111, 213)] + [
    (9, 52, 1105, 230)
]


def _load_folds() -> list[sh.SpatialHoldoutAssignment]:
    return [sh.load_assignment(sh.resolve_assignment_path(name)) for name in FOLDS]


# ------------------------------------------------------------- the rule and the files


def test_partition_rule_on_a_small_table() -> None:
    # Six blocks of one anchor: train 5, 5, 3, 3, 2, 1. Sorted by (-train, row, col) they go to the
    # fold with the fewest train patches so far, ties to the lowest fold; the last one joins fold 4.
    table = {
        (0, 0): 5,
        (0, 48): 5,
        (0, 96): 3,
        (48, 0): 3,
        (48, 48): 2,
        (48, 96): 1,
    }
    anchors = {a: sh.AnchorCounts(train=n, validation=1) for a, n in table.items()}
    assert sh.partition_blocks(anchors) == (
        ((0, 0),),
        ((0, 1),),
        ((0, 2),),
        ((1, 0),),
        ((1, 1), (1, 2)),
    )
    # equal loads: the blocks are placed in (row, col) order, the lowest fold first
    even = {a: sh.AnchorCounts(train=4, validation=1) for a in table}
    assert [len(b) for b in sh.partition_blocks(even)] == [2, 1, 1, 1, 1]
    assert sh.partition_blocks(even)[0] == ((0, 0), (1, 2))
    with pytest.raises(sh.SpatialHoldoutError, match="cannot fill"):
        sh.partition_blocks({a: anchors[a] for a in list(anchors)[:4]})


def test_incomplete_blocks_take_part_in_the_partition() -> None:
    anchors = {(0, 0): sh.AnchorCounts(2, 1), (0, 16): sh.AnchorCounts(2, 1)}  # block (0, 0)
    anchors.update({(0, 48 * k): sh.AnchorCounts(1, 1) for k in range(1, 5)})
    folds = sh.build_fold_assignments(anchors)
    assert sum(len(f.holdout) for f in folds) == len(anchors)
    assert {len(f.holdout) for f in folds} == {1, 2}
    assert all(
        f.eligible_blocks == tuple(sorted({sh.block_of(*a) for a in anchors})) for f in folds
    )


def test_folds_are_disjoint_cover_all_anchors_and_match_the_expected_counts() -> None:
    folds = _load_folds()
    v1 = sh.load_assignment(_V1)
    every = [a for fold in folds for a in fold.holdout_anchors]
    assert len(every) == len(set(every)) == len(v1.anchors) == 263
    assert set(every) == set(v1.anchors)
    assert all(f.anchors == v1.anchors and f.patch_index == v1.patch_index for f in folds)
    got = [
        (
            len(f.blocks),
            len(f.holdout),
            sum(f.anchors[a].train for a in f.holdout_anchors),
            sum(f.anchors[a].validation for a in f.holdout_anchors),
        )
        for f in folds
    ]
    assert got == _EXPECTED
    assert sum(len(f.blocks) for f in folds) == len(folds[0].eligible_blocks) == 45
    assert [f.fold for f in folds] == [0, 1, 2, 3, 4]
    assert all(f.seed is None and f.min_fraction is None for f in folds)
    assert all(a.block == sh.block_of(a.row, a.col) for f in folds for a in f.holdout)
    # an anchor with validation patches is unseen in exactly one fold
    assert all(
        sum(a in f.holdout_anchors for f in folds) == 1
        for a, c in v1.anchors.items()
        if c.validation > 0
    )
    # positions: the same 8-neighbour rule, a neighbour in another fold is a training anchor
    for fold in folds:
        assert {a.position for a in fold.holdout} == {sh.POSITION_EDGE, sh.POSITION_INTERIOR}
        assert fold.positions() == sh.label_positions(fold.holdout_anchors, fold.anchors)


def test_v1_is_unchanged_and_not_a_fold() -> None:
    v1 = sh.load_assignment(_V1)
    assert v1.fold is None and v1.seed == 0 and len(v1.holdout) == 54
    assert "partition" not in v1.to_payload()["rule"]
    assert sh.assignment_bytes(v1) == _V1.read_bytes()


def test_a_fold_file_that_disagrees_with_its_rule_is_refused(tmp_path: Path) -> None:
    good = json.loads(sh.resolve_assignment_path("cv5-fold2").read_text())

    def refused(payload: dict, match: str = "does not match|unknown partition") -> None:
        with pytest.raises(sh.SpatialHoldoutError, match=match):
            sh.parse_assignment(payload)

    moved = json.loads(json.dumps(good))
    moved["holdout"] = moved["holdout"][1:]  # one anchor dropped from the fold
    refused(moved)
    other_fold = json.loads(json.dumps(good))
    other_fold["rule"]["fold"] = 3  # the content of fold 2 under the name of fold 3
    refused(other_fold)
    for key, value in (("fold", 5), ("fold", True), ("partition", "cv4")):
        bad = json.loads(json.dumps(good))
        bad["rule"][key] = value
        refused(bad, "unknown partition")
    counts = json.loads(json.dumps(good))
    first = counts["holdout"][0]
    row = next(r for r in counts["anchors"] if r[:2] == [first["row"], first["col"]])
    row[2] += (
        1000  # the block of a fold-2 anchor becomes the heaviest: the table yields another fold
    )
    refused(counts)
    relabelled = json.loads(json.dumps(good))
    relabelled["holdout"][0]["position"] = (
        "interior" if relabelled["holdout"][0]["position"] == "edge" else "edge"
    )
    refused(relabelled)
    path = tmp_path / "cv5-fold2.json"
    path.write_text(json.dumps(moved))
    with pytest.raises(sh.SpatialHoldoutError, match="does not match"):
        sh.load_assignment(path)


def test_a_fold_drawn_from_another_patch_index_is_refused_at_run_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base=None):
        cfg = compose(
            config_name="v6_l4_spatial_holdout",
            overrides=[*_RUN_OVERRIDES, "spatial_holdout.assignment=cv5-fold3"],
        )
    GlobalHydra.instance().clear()
    source = RealSourceConfig("idx", "trn", "feat", "ard")
    committed = sh.load_assignment(sh.resolve_assignment_path("cv5-fold3")).patch_index
    monkeypatch.setattr(run_module, "patch_index_fingerprints", lambda root: dict(committed))
    resolved = run_module.resolve_spatial_holdout(cfg, source)
    assert resolved is not None
    assignment, info = resolved
    assert info["assignment"] == "cv5-fold3" and info["holdout_anchors"] == 54
    assert len(assignment.holdout) == 54 and assignment.fold == 3 and info["seed"] is None
    assert info["assignment_sha256"] == sh.assignment_sha256(
        sh.resolve_assignment_path("cv5-fold3")
    )
    monkeypatch.setattr(
        run_module, "patch_index_fingerprints", lambda root: {**committed, "patches_total": "1"}
    )
    with pytest.raises(RuntimeError, match="another patch index"):
        run_module.resolve_spatial_holdout(cfg, source)


# ---------------------------------------------------------------------------- guard


def _compose(name: str, overrides: list[str]) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base=None):
        cfg = compose(config_name=name, overrides=overrides)
    GlobalHydra.instance().clear()
    return cfg


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("name", _CV_CONFIGS)
def test_guard_admits_the_folds_on_l1_and_l4_at_seed_zero(name: str, fold: str) -> None:
    on = [*_RUN_OVERRIDES, f"spatial_holdout.assignment={fold}"]
    guard_modeling_config(_compose(name, on), name)
    for overrides, match in (
        (["seed=1"], "seed 0 only"),
        (["evaluate_test=true"], "test 2025 stays sealed"),
        (["+data.patch_cache.source=prebuilt"], "job_local"),
        (["spatial_holdout.enabled=false"], "enabled must be true"),
    ):
        with pytest.raises(ValueError, match=match):
            guard_modeling_config(_compose(name, [*on, *overrides]), name)
    # v1 stays admitted at any seed, as before
    guard_modeling_config(_compose(name, [*_RUN_OVERRIDES, "seed=2"]), name)


@pytest.mark.parametrize("name", _OTHER_CONFIGS)
def test_guard_refuses_the_folds_on_every_other_arm(name: str) -> None:
    assert len(_OTHER_CONFIGS) == 7
    for fold in FOLDS:
        cfg = _compose(name, [*_RUN_OVERRIDES, f"spatial_holdout.assignment={fold}"])
        with pytest.raises(ValueError, match="only 'v1' is admitted"):
            guard_modeling_config(cfg, name)


def test_guard_refuses_unknown_assignments() -> None:
    for name in _CV_CONFIGS:
        for assignment in ("cv5-fold5", "cv5-fold-1", "cv5", "cv5-fold0.json", "v2"):
            cfg = _compose(name, [*_RUN_OVERRIDES, f"spatial_holdout.assignment={assignment}"])
            with pytest.raises(ValueError, match="only 'v1' is admitted"):
                guard_modeling_config(cfg, name)
    on = ["+spatial_holdout.enabled=true", "+spatial_holdout.assignment=cv5-fold0"]
    with pytest.raises(ValueError, match="only admitted on"):
        assert_spatial_holdout(_compose("v6_l1_locked", [*_RUN_OVERRIDES, *on]), "v6_l1_locked")


def test_the_arm_list_is_l1_and_l4() -> None:
    arms = {V6_ABLATION_ARMS[a].config_name for a in sh.SPATIAL_HOLDOUT_CV_ARMS}
    assert {sh.SPATIAL_HOLDOUT_CONFIG_ARMS[c] for c in _CV_CONFIGS} == set(
        sh.SPATIAL_HOLDOUT_CV_ARMS
    )
    assert arms == {"v6_l1_locked", "v6_l4_locked"}
    assert set(sh.SPATIAL_HOLDOUT_CV_ARMS) <= set(V6_ABLATION_ARMS)
