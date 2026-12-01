"""cloud/launch.py dry-run specs reproduce the archived Vertex runs (no network, no submit)."""

from __future__ import annotations

import importlib.util
import json
import socket
from pathlib import Path

import pytest

from blst.config import compose_config, resolved

REPO = Path(__file__).resolve().parents[2]
SHA = "070b33ce4323834b7813db4609b5052702c4505f"
HOLDOUT_SHA = "3dd308c" + "0" * 33
CV_SHA = "dd6805d" + "0" * 33


@pytest.fixture(scope="module")
def launch():
    spec = importlib.util.spec_from_file_location("blst_cloud_launch", REPO / "cloud" / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def archived():
    return json.loads((REPO / "provenance" / "resolved_configs.json").read_text())


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("BLST_DATA_ROOT", "gs://<data-bucket>")  # the form stored in provenance

    def refuse(*args, **kwargs):
        raise AssertionError("network access in a cloud/launch.py test")

    monkeypatch.setattr(socket, "socket", refuse)


def _dry_run(launch, capsys, *argv):
    assert launch.main([*argv, "--source-sha", SHA]) == 0
    return json.loads(capsys.readouterr().out)


def _container(spec):
    return spec["job_spec"]["worker_pool_specs"][0]["container_spec"]


def _composed(spec):
    config, *overrides = _container(spec)["args"][1:]
    return resolved(compose_config("modeling", config, overrides))


def test_l4_seed2_matches_archived_run(launch, capsys, archived):
    (spec,) = _dry_run(launch, capsys, "matrix", "--arm", "L4", "--seed", "2")
    label = f"v6m-{SHA[:7]}-l4-seed2-ep40-cos"
    assert spec["display_name"] == label
    assert _container(spec)["args"][:2] == ["train", "v6_l4_locked"]
    composed = _composed(spec)
    assert composed["evaluate_test"] is False  # test 2025 stays off by default
    expected = dict(archived[label], evaluate_test=False)
    assert composed == expected


def test_evaluate_test_is_opt_in_and_matrix_only(launch, capsys, archived):
    (spec,) = _dry_run(launch, capsys, "matrix", "--arm", "L4", "--seed", "2", "--evaluate-test")
    assert _composed(spec) == archived[spec["display_name"]]
    with pytest.raises(SystemExit):
        launch.main(["holdout", "--evaluate-test", "--source-sha", SHA])


def test_all_27_matrix_labels(launch, capsys, archived):
    specs = _dry_run(launch, capsys, "matrix")
    labels = {s["display_name"] for s in specs}
    assert len(specs) == len(labels) == 27
    assert labels == {k for k in archived if k.startswith("v6m-")}


def test_holdout_and_cv_labels_and_configs(launch, capsys, archived):
    holdout = launch.plan(
        launch.parser().parse_args(["holdout", "--source-sha", HOLDOUT_SHA]), launch.load_matrix()
    )
    labels = {s["display_name"]: s for s in holdout}
    assert len(labels) == 27
    archived_holdout = {k for k in archived if k.startswith("v6sh-3dd308c-")}
    assert archived_holdout <= set(labels)
    for label in sorted(archived_holdout)[:3]:
        assert _composed(labels[label]) == archived[label]

    cv = launch.plan(
        launch.parser().parse_args(["cv", "--source-sha", CV_SHA]), launch.load_matrix()
    )
    cv_labels = {s["display_name"]: s for s in cv}
    assert set(cv_labels) == {k for k in archived if k.startswith("v6cv-") and "-cv5-" in k}
    label = "v6cv-dd6805d-l4-cv5-fold3-seed0-ep40-cos-notest"
    assert _composed(cv_labels[label]) == archived[label]


def test_submit_is_never_called_by_a_dry_run(launch, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(launch, "submit", lambda *a, **k: calls.append(a))
    _dry_run(launch, capsys, "matrix")
    assert calls == []
    # --submit with the placeholder defaults is refused before anything is created.
    with pytest.raises(SystemExit):
        launch.main(["matrix", "--source-sha", SHA, "--submit"])
    assert calls == []
