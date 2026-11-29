"""Spatial holdout cross-validation ``cv5``: evaluation (folds, K and G over the folds, out-of-fold)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
from test_scene_bootstrap import SCHEMA, write_export

from blst.data.training.contracts import cell_id
from blst.evaluate import cli as evaluate_cli
from blst.evaluate import holdout as ev
from blst.model import spatial_holdout as sh

FOLDS = sh.SPATIAL_HOLDOUT_CV_ASSIGNMENTS
_V1 = sh.ASSIGNMENT_DIR / "v1.json"


# ------------------------------------------------------------------------ evaluation

CELLS = 100
BASE = {"L1": 1.0, "L4": 0.95}
SEEN_SHIFT = -0.02


def _shift(arm: str, fold: int) -> float:
    """What the fold model of ``arm`` adds to its error on the fold's own (unseen) anchors."""
    return 0.5 + 0.01 * fold if arm == "L1" else 0.45 + 0.02 * fold


@pytest.fixture(scope="module")
def folds() -> dict[str, sh.SpatialHoldoutAssignment]:
    # 6 x 9 anchors = six complete blocks: fold 0 holds two of them, folds 1-4 one each
    anchors = {(r * 16, c * 16): sh.AnchorCounts(3, 1) for r in range(6) for c in range(9)}
    built = sh.build_fold_assignments(anchors, patch_index={"root": "synthetic"})
    return dict(zip(FOLDS, built, strict=True))


def _fold_of(folds: dict[str, sh.SpatialHoldoutAssignment], anchor: sh.Anchor) -> int:
    (owner,) = (f.fold for f in folds.values() if anchor in f.holdout_anchors)
    assert owner is not None
    return owner


def _scenes(folds: dict[str, sh.SpatialHoldoutAssignment]) -> dict[str, list[sh.Anchor]]:
    every = sorted(folds[FOLDS[0]].anchors)
    return {**{f"scene{i}": every for i in range(4)}, "scene4": every[:20]}


def _sha(fold: sh.SpatialHoldoutAssignment) -> str:
    return hashlib.sha256(sh.assignment_bytes(fold)).hexdigest()


def _write_record(path: Path, name: str, sha256: str, *, evidence: bool = True) -> Path:
    """The run record next to an export: ``<stem>.evidence.json`` (evidence) or the raw summary."""
    block = {"assignment": name, "assignment_sha256": sha256, "holdout_anchors": 54}
    body = (
        {"full": {"summary": {"spatial_holdout": block}}}
        if evidence
        else {"spatial_holdout": block}
    )
    target = path.with_suffix(".evidence.json")
    target.write_text(json.dumps(body))
    return target


def _export(
    path: Path,
    folds: dict[str, sh.SpatialHoldoutAssignment],
    *,
    arm: str,
    fold: int | None = None,
    seed: int = 0,
    drop: str | None = None,
    recorded: str | None = None,
) -> Path:
    cols: dict[str, list] = {name: [] for name in SCHEMA.names}
    for index, (scene, anchors) in enumerate(_scenes(folds).items()):
        for row, col in anchors:
            patch_id = f"{scene}:{cell_id(row, col)}"
            if patch_id == drop:
                continue
            mae = BASE[arm] + 0.1 * index + 0.01 * seed
            if fold is not None:
                own = _fold_of(folds, (row, col)) == fold
                mae += _shift(arm, fold) if own else SEEN_SHIFT
            values = {
                "schema_version": 2,
                "arm": arm,
                "seed": seed,
                "run_id": path.stem,
                "checkpoint": "best",
                "patch_id": patch_id,
                "scene_id": scene,
                "scene_date": None,
                "split": "validation",
                "abs_error_sum": mae * CELLS,
                "valid_cells": CELLS,
                "ssim_sum": 5.0,
                "ssim_windows": 10,
                "filled_feature_pixels": None,
            }
            for key, value in values.items():
                cols[key].append(value)
    write_export(path, pa.table(cols, schema=SCHEMA))
    if fold is not None:  # the run's own record names the fold it trained without
        named = recorded or f"cv5-fold{fold}"
        _write_record(path, named, _sha(folds[named]))
    return path


def _runs(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment], *, skip: tuple[str, ...] = ()
) -> tuple[dict[str, list[ev.Run]], dict[str, dict[str, list[ev.Run]]]]:
    matrix = {
        arm: ev.load_runs(
            [
                _export(tmp_path / f"matrix-{arm}-s{s}.parquet", folds, arm=arm, seed=s)
                for s in (0, 1)
            ]
        )
        for arm in ("L1", "L4")
    }
    holdout: dict[str, dict[str, list[ev.Run]]] = {}
    for name, fold in folds.items():
        for arm in ("L1", "L4"):
            if f"{name}/{arm}" in skip:
                continue
            path = tmp_path / f"{name}-{arm}.parquet"
            _export(path, folds, arm=arm, fold=fold.fold)
            holdout.setdefault(name, {})[arm] = ev.load_fold_runs([path])
    return matrix, holdout


def _expected_oof(folds: dict[str, sh.SpatialHoldoutAssignment], arm: str) -> float:
    """Mean over scenes of the scene's mean error when every patch comes from its own-fold model."""
    values = []
    for index, anchors in enumerate(_scenes(folds).values()):
        values.append(
            np.mean([BASE[arm] + 0.1 * index + _shift(arm, _fold_of(folds, a)) for a in anchors])
        )
    return float(np.mean(values))


def _expected_matrix(folds: dict[str, sh.SpatialHoldoutAssignment], arm: str) -> float:
    return float(np.mean([BASE[arm] + 0.1 * i for i in range(5)]))


def test_cv_evaluation_recovers_the_planted_folds_and_out_of_fold_effects(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    matrix, holdout = _runs(tmp_path, folds)
    result = ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=300)
    assert result["kind"] == "spatial_holdout_cv" and result["missing"] == {}
    assert result["bootstrap"]["n_bootstrap"] == 300 and result["bootstrap"]["rng_seed"] == 0
    for k, name in enumerate(FOLDS):
        fold = result["folds"][name]
        assert fold["anchors"] == len(folds[name].holdout) and fold["evaluation"] is not None
        evaluation = fold["evaluation"]
        for stratum in (ev.UNSEEN, ev.UNSEEN_INTERIOR, ev.UNSEEN_EDGE):
            assert evaluation["G"]["L1"][stratum]["point"] == pytest.approx(_shift("L1", k))
            assert evaluation["G"]["L4"][stratum]["point"] == pytest.approx(_shift("L4", k))
            assert evaluation["K"][stratum]["point"] == pytest.approx(
                BASE["L4"] + _shift("L4", k) - BASE["L1"] - _shift("L1", k)
            )
        # the matrix side is the seed-0 run (the seed-1 export would add 0.01)
        assert evaluation["G"]["L1"][ev.UNSEEN]["seeds"] == [0]
        assert evaluation["mae"]["holdout/L1"][ev.SEEN]["point"] == pytest.approx(
            evaluation["mae"]["matrix/L1"][ev.SEEN]["point"] + SEEN_SHIFT
        )
    k_points = [BASE["L4"] + _shift("L4", k) - BASE["L1"] - _shift("L1", k) for k in range(5)]
    summary = result["fold_summary"]
    assert summary["K"]["n_folds"] == 5 and summary["K"]["folds"] == list(FOLDS)
    assert summary["K"]["mean"] == pytest.approx(np.mean(k_points))
    assert (summary["K"]["min"], summary["K"]["max"]) == pytest.approx(
        (min(k_points), max(k_points))
    )
    g_l1 = [_shift("L1", k) for k in range(5)]
    assert summary["G"]["L1"]["mean"] == pytest.approx(np.mean(g_l1))
    assert (summary["G"]["L1"]["min"], summary["G"]["L1"]["max"]) == pytest.approx((0.5, 0.54))

    oof = result["out_of_fold"]
    assert oof["complete"] is True and oof["patches"] == 54 * 4 + 20
    for arm in ("L1", "L4"):
        assert oof["mae"][arm]["point"] == pytest.approx(_expected_oof(folds, arm))
        assert oof["G_cv"][arm]["point"] == pytest.approx(
            _expected_oof(folds, arm) - _expected_matrix(folds, arm)
        )
        assert oof["G_cv"][arm]["n_scenes"] == 5
    assert oof["K_cv"]["point"] == pytest.approx(
        _expected_oof(folds, "L4") - _expected_oof(folds, "L1")
    )
    low, high = oof["K_cv"]["ci_95"]
    assert low <= oof["K_cv"]["point"] <= high
    text = ev.render_cv_markdown(result)
    assert "## Out of fold" in text and "K_cv = L4 - L1" in text and "# Fold cv5-fold4" in text
    json_path, md_path = ev.write_outputs(result, tmp_path / "out" / "cv5")
    assert json.loads(json_path.read_text())["kind"] == "spatial_holdout_cv"
    assert md_path.read_text() == text


def test_cv_out_of_fold_uses_the_model_that_did_not_train_on_the_patch(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    # A fold model that is bad on its unseen anchors and perfect elsewhere: if the summary used
    # any other fold's model for a patch, the out-of-fold error would fall below the planted one.
    matrix, holdout = _runs(tmp_path, folds)
    result = ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=100)
    seen_only = BASE["L1"] + SEEN_SHIFT + np.mean([0.1 * i for i in range(5)])
    assert result["out_of_fold"]["mae"]["L1"]["point"] > seen_only + 0.4


def test_missing_folds_are_listed_and_the_out_of_fold_summary_is_incomplete(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    skip = ("cv5-fold3/L4", "cv5-fold1/L1", "cv5-fold1/L4")
    matrix, holdout = _runs(tmp_path, folds, skip=skip)
    result = ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=100)
    assert result["missing"] == {"cv5-fold1": ["L1", "L4"], "cv5-fold3": ["L4"]}
    assert result["folds"]["cv5-fold1"]["evaluation"] is None
    assert result["folds"]["cv5-fold3"]["evaluation"] is not None  # L1 alone is still evaluated
    oof = result["out_of_fold"]
    assert oof["complete"] is False and set(oof) == {"complete", "reason"}
    assert "cv5-fold1 lacks L1, L4" in oof["reason"] and "cv5-fold3 lacks L4" in oof["reason"]
    # the spread names the folds it covers instead of pretending to cover five
    assert result["fold_summary"]["K"]["folds"] == ["cv5-fold0", "cv5-fold2", "cv5-fold4"]
    assert result["fold_summary"]["G"]["L1"]["n_folds"] == 4
    assert result["fold_summary"]["G"]["L4"]["n_folds"] == 3
    assert any("cv5-fold1" in note for note in result["notes"])
    text = ev.render_cv_markdown(result)
    assert "Incomplete, not computed" in text and "Missing:" in text
    nothing = ev.evaluate_cv(folds, matrix=matrix, holdout={}, n_bootstrap=100)
    assert nothing["fold_summary"] == {} and nothing["out_of_fold"]["complete"] is False


def test_cv_refuses_inconsistent_inputs(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    matrix, holdout = _runs(tmp_path, folds)
    kwargs = {"n_bootstrap": 50}
    # an anchor with validation patches must be unseen in exactly one fold
    stolen = sorted(folds["cv5-fold2"].holdout_anchors)[0]
    twice = dataclasses.replace(
        folds["cv5-fold1"],
        holdout=(
            *folds["cv5-fold1"].holdout,
            next(h for h in folds["cv5-fold2"].holdout if (h.row, h.col) == stolen),
        ),
    )
    with pytest.raises(ev.SpatialHoldoutEvalError, match="exactly one fold"):
        ev.evaluate_cv({**folds, "cv5-fold1": twice}, matrix=matrix, holdout=holdout, **kwargs)
    never = dataclasses.replace(folds["cv5-fold2"], holdout=folds["cv5-fold2"].holdout[1:])
    with pytest.raises(ev.SpatialHoldoutEvalError, match="exactly one fold"):
        ev.evaluate_cv({**folds, "cv5-fold2": never}, matrix=matrix, holdout=holdout, **kwargs)
    other_index = dataclasses.replace(folds["cv5-fold4"], patch_index={"root": "elsewhere"})
    with pytest.raises(ev.SpatialHoldoutEvalError, match="another anchor table or patch index"):
        ev.evaluate_cv(
            {**folds, "cv5-fold4": other_index}, matrix=matrix, holdout=holdout, **kwargs
        )
    with pytest.raises(ev.SpatialHoldoutEvalError, match="needs the assignments"):
        ev.evaluate_cv(
            {k: v for k, v in folds.items() if k != "cv5-fold4"},
            matrix=matrix,
            holdout=holdout,
            **kwargs,
        )
    with pytest.raises(ev.SpatialHoldoutEvalError, match="unknown fold"):
        ev.evaluate_cv(folds, matrix=matrix, holdout={"cv5-fold9": holdout["cv5-fold0"]}, **kwargs)
    with pytest.raises(ev.SpatialHoldoutEvalError, match="exactly one matrix seed-0 run of L4"):
        ev.evaluate_cv(folds, matrix={"L1": matrix["L1"]}, holdout=holdout, **kwargs)
    doubled = {
        **holdout,
        "cv5-fold0": {**holdout["cv5-fold0"], "L1": holdout["cv5-fold0"]["L1"] * 2},
    }
    with pytest.raises(ev.SpatialHoldoutEvalError, match="one seed-0 run of each"):
        ev.evaluate_cv(folds, matrix=matrix, holdout=doubled, **kwargs)
    seed_one = ev.load_fold_runs(
        [_export(tmp_path / "s1.parquet", folds, arm="L1", fold=0, seed=1)]
    )
    wrong_seed = {**holdout, "cv5-fold0": {**holdout["cv5-fold0"], "L1": seed_one}}
    with pytest.raises(ev.SpatialHoldoutEvalError, match="one seed-0 run of each"):
        ev.evaluate_cv(folds, matrix=matrix, holdout=wrong_seed, **kwargs)
    extra_arm = {**holdout, "cv5-fold0": {**holdout["cv5-fold0"], "L2": holdout["cv5-fold0"]["L1"]}}
    with pytest.raises(ev.SpatialHoldoutEvalError, match="one seed-0 run of each"):
        ev.evaluate_cv(folds, matrix=matrix, holdout=extra_arm, **kwargs)


def test_cv_out_of_fold_needs_the_same_patches_as_the_matrix_model(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    matrix, holdout = _runs(tmp_path, folds)
    held = sorted(folds["cv5-fold2"].holdout_anchors)[0]
    short = _export(
        tmp_path / "short.parquet",
        folds,
        arm="L1",
        fold=2,
        drop=f"scene0:{cell_id(*held)}",
    )
    holdout["cv5-fold2"]["L1"] = ev.load_fold_runs([short])
    with pytest.raises(ev.SpatialHoldoutEvalError, match="different patches"):
        ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=50)


def test_cv_command_line(
    tmp_path: Path,
    folds: dict[str, sh.SpatialHoldoutAssignment],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The synthetic folds replace the committed assignments and their archived hashes.
    monkeypatch.setattr(sh, "load_assignment", lambda p: folds[Path(p).stem])
    monkeypatch.setattr(ev, "ARCHIVED_ASSIGNMENT_SHA256", {n: _sha(f) for n, f in folds.items()})
    cli = SimpleNamespace(main=lambda argv: evaluate_cli.main(["holdout", *argv]))
    for s in (0, 1):
        for arm in ("L1", "L4"):
            _export(tmp_path / f"m-{arm}-{s}.parquet", folds, arm=arm, seed=s)
    fold_args: list[str] = []
    for name, fold in folds.items():
        if name == "cv5-fold4":
            continue  # one fold is missing
        files = [
            str(_export(tmp_path / f"{name}-{arm}.parquet", folds, arm=arm, fold=fold.fold))
            for arm in ("L1", "L4")
        ]
        fold_args += ["--fold-export", name, *files]
    argv = [
        "--matrix-export",
        *map(str, sorted(tmp_path.glob("m-*.parquet"))),
        *fold_args,
        "--n-bootstrap",
        "100",
        "--output-prefix",
        str(tmp_path / "res" / "cv"),
    ]
    assert cli.main(argv) == 0
    result = json.loads((tmp_path / "res" / "cv.json").read_text())
    assert result["missing"] == {"cv5-fold4": ["L1", "L4"]}
    assert result["out_of_fold"]["complete"] is False
    assert "Incomplete, not computed" in capsys.readouterr().out
    # an unknown or repeated fold, or the plain holdout option next to the folds, is refused
    bad = ["--fold-export", "cv5-fold9", str(tmp_path / "cv5-fold0-L1.parquet")]
    assert (
        cli.main(["--matrix-export", *argv[1:3], *bad, "--output-prefix", str(tmp_path / "x")]) == 2
    )
    swapped = [
        "--fold-export",
        "cv5-fold0",
        *(str(tmp_path / f"cv5-fold1-{a}.parquet") for a in ("L1", "L4")),
    ]
    assert (
        cli.main(
            [
                "--matrix-export",
                *map(str, sorted(tmp_path.glob("m-*.parquet"))),
                *swapped,
                "--output-prefix",
                str(tmp_path / "x"),
            ]
        )
        == 2
    )
    assert "run record names 'cv5-fold1'" in capsys.readouterr().err
    twice = [*fold_args[:4], *fold_args[:4]]
    assert (
        cli.main(["--matrix-export", *argv[1:3], *twice, "--output-prefix", str(tmp_path / "x")])
        == 2
    )
    with pytest.raises(SystemExit):
        cli.main(
            [
                "--matrix-export",
                *argv[1:3],
                "--holdout-export",
                *fold_args[2:3],
                *fold_args[:4],
                "--output-prefix",
                str(tmp_path / "x"),
            ]
        )


# ----------------------------------------------- the run's own record names the fold


def test_a_fold_export_filed_under_another_fold_is_refused(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    matrix, holdout = _runs(tmp_path, folds)
    swapped = _export(tmp_path / "swap.parquet", folds, arm="L1", fold=1)
    holdout["cv5-fold0"]["L1"] = ev.load_fold_runs([swapped])  # a fold-1 run filed as fold 0
    with pytest.raises(ev.SpatialHoldoutEvalError, match="swap.parquet.*cv5-fold0.*cv5-fold1"):
        ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=50)


def test_a_fold_export_whose_record_has_another_hash_is_refused(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    matrix, holdout = _runs(tmp_path, folds)
    # the expected hash is the committed file's: the command line passes it in
    with pytest.raises(ev.SpatialHoldoutEvalError, match="sha256"):
        ev.evaluate_cv(
            folds,
            matrix=matrix,
            holdout=holdout,
            fold_sha256={name: "1" * 64 for name in folds},
            n_bootstrap=50,
        )
    forged = _export(tmp_path / "forged.parquet", folds, arm="L4", fold=2)
    _write_record(forged, "cv5-fold2", "0" * 64)  # the name matches, the file the run read does not
    holdout["cv5-fold2"]["L4"] = ev.load_fold_runs([forged])
    with pytest.raises(ev.SpatialHoldoutEvalError, match="forged.parquet.*sha256"):
        ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=50)


def test_a_fold_export_without_a_record_or_with_a_v1_record_is_refused(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    matrix, holdout = _runs(tmp_path, folds)
    bare = _export(tmp_path / "bare.parquet", folds, arm="L1", fold=3)
    bare.with_suffix(".evidence.json").unlink()
    with pytest.raises(ev.SpatialHoldoutEvalError, match="bare.parquet.*run record"):
        ev.load_fold_runs([bare])
    # a job that ran on an old image trained v1 under the fold label: its record says v1
    old = _export(tmp_path / "old.parquet", folds, arm="L1", fold=3)
    _write_record(old, "v1", "2" * 64)
    holdout["cv5-fold3"]["L1"] = ev.load_fold_runs([old])
    with pytest.raises(ev.SpatialHoldoutEvalError, match="old.parquet.*'v1'.*cv5-fold3"):
        ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=50)
    # runs read without a record (plain load_runs) are not accepted in cross-validation
    holdout["cv5-fold3"]["L1"] = ev.load_runs([bare])
    with pytest.raises(ev.SpatialHoldoutEvalError, match="no recorded assignment"):
        ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=50)


def test_the_record_may_be_the_raw_run_summary(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    path = _export(tmp_path / "raw.parquet", folds, arm="L1", fold=4)
    _write_record(path, "cv5-fold4", _sha(folds["cv5-fold4"]), evidence=False)
    (run,) = ev.load_fold_runs([path])
    assert (run.assignment, run.assignment_sha256) == ("cv5-fold4", _sha(folds["cv5-fold4"]))
    broken = _export(tmp_path / "broken.parquet", folds, arm="L1", fold=4)
    broken.with_suffix(".evidence.json").write_text(json.dumps({"full": {"summary": {}}}))
    with pytest.raises(ev.SpatialHoldoutEvalError, match="broken.parquet.*spatial_holdout"):
        ev.load_fold_runs([broken])


def test_cv_overpass_sensitivity_is_opt_in(
    tmp_path: Path,
    folds: dict[str, sh.SpatialHoldoutAssignment],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from blst.evaluate import overpass as spatial_error

    # the synthetic scenes are no Landsat products: let scene0 and scene1 share an overpass
    overpass = {"scene0": "o0", "scene1": "o0", "scene2": "o2", "scene3": "o3", "scene4": "o4"}
    monkeypatch.setattr(spatial_error, "overpass_id", lambda scene_id: overpass[scene_id])
    matrix, holdout = _runs(tmp_path, folds)
    plain = ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=100)
    asked = ev.evaluate_cv(
        folds, matrix=matrix, holdout=holdout, n_bootstrap=100, overpass_sensitivity=True
    )
    assert "overpass_sensitivity" not in json.dumps(plain)

    def strip(node: object) -> object:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k != "overpass_sensitivity"}
        return [strip(v) for v in node] if isinstance(node, list) else node

    assert strip(asked) == plain
    fold = asked["folds"]["cv5-fold1"]["evaluation"]
    assert fold["G"]["L1"][ev.UNSEEN]["overpass_sensitivity"]["n_overpasses"] == 4
    assert asked[ev.OUT_OF_FOLD]["K_cv"]["overpass_sensitivity"]["available"] is True
    text = ev.render_cv_markdown(asked)
    # the out-of-fold table and the table of each of the five folds
    assert text.count("Sensitivity: overpass as resampling unit") == 6
    assert "Sensitivity: overpass" not in ev.render_cv_markdown(plain)


def test_cv_g_decomposition_fails_soft_for_one_fold(
    tmp_path: Path, folds: dict[str, sh.SpatialHoldoutAssignment]
) -> None:
    matrix, holdout = _runs(tmp_path, folds)
    fold = folds["cv5-fold1"]
    seen = next(a for a in _scenes(folds)["scene0"] if a not in fold.holdout_anchors)
    # both fold models miss one seen patch that the matrix models scored (L4 - L1 stays valid)
    reference = ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=100)
    for arm in ("L1", "L4"):
        path = tmp_path / f"short-fold1-{arm}.parquet"
        _export(path, folds, arm=arm, fold=1, drop=f"scene0:{cell_id(*seen)}")
        holdout["cv5-fold1"][arm] = ev.load_fold_runs([path])
    result = ev.evaluate_cv(folds, matrix=matrix, holdout=holdout, n_bootstrap=100)
    decomposition = result["folds"]["cv5-fold1"]["evaluation"]["G_decomposition"]
    assert decomposition["L1"]["available"] is False
    assert decomposition["L1"]["seen_patches"]["only_in_matrix"] == 1
    assert decomposition["L4"]["available"] is False
    for name in ("cv5-fold0", "cv5-fold2"):
        assert result["folds"][name]["evaluation"]["G_decomposition"]["L1"]["available"] is True
    # everything but that decomposition is as with the complete export
    assert result["fold_summary"] == reference["fold_summary"]
    assert result[ev.OUT_OF_FOLD] == reference[ev.OUT_OF_FOLD]
    assert (
        result["folds"]["cv5-fold1"]["evaluation"]["G"]
        == reference["folds"]["cv5-fold1"]["evaluation"]["G"]
    )
