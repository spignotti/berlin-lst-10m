"""cloud/launch.py TESSERA modes and the TESSERA configs: offline, no submit."""

from __future__ import annotations

import importlib.util
import json
import socket
from pathlib import Path

import pytest

from blst.config import compose_config
from blst.model.guards import guard_modeling_config
from blst.model.spatial_holdout import TESSERA_CONFIG, TESSERA_SPATIAL_HOLDOUT_CONFIG

REPO = Path(__file__).resolve().parents[2]
SHA = "dd6805d" + "0" * 33
_OK = ["evaluate_test=false", "+data.patch_cache.source=prebuilt"]


@pytest.fixture(scope="module")
def launch():
    spec = importlib.util.spec_from_file_location("blst_cloud_launch", REPO / "cloud" / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("BLST_DATA_ROOT", "gs://<data-bucket>")

    def refuse(*args, **kwargs):
        raise AssertionError("network access in a cloud/launch.py test")

    monkeypatch.setattr(socket, "socket", refuse)


def _dry_run(launch, capsys, *argv):
    assert launch.main([*argv, "--source-sha", SHA]) == 0
    return json.loads(capsys.readouterr().out)


def _container(spec):
    return spec["job_spec"]["worker_pool_specs"][0]["container_spec"]


def _env(spec):
    return {e["name"]: e["value"] for e in _container(spec)["env"]}


@pytest.mark.parametrize(
    ("mode", "config", "label_part", "mode_dir"),
    [
        ("tessera", TESSERA_CONFIG, "tessera-temporal", "tessera"),
        (
            "tessera-spatial-holdout",
            TESSERA_SPATIAL_HOLDOUT_CONFIG,
            "tessera",
            "tessera-spatial-holdout",
        ),
    ],
)
def test_specs_carry_the_archived_labels_and_bounds(
    launch, capsys, mode, config, label_part, mode_dir
):
    specs = _dry_run(launch, capsys, mode)
    assert [s["display_name"] for s in specs] == [
        f"v6cv-dd6805d-{label_part}-seed{seed}-ep40-cos-notest" for seed in (0, 1, 2)
    ]
    for seed, spec in enumerate(specs):
        label = spec["display_name"]
        output_root = f"data/runs/{mode_dir}/{label}/seed-{seed}"
        assert _container(spec)["args"] == [
            "train",
            config,
            f"seed={seed}",
            "trainer.max_epochs=40",
            f"output_root={output_root}",
            "trainer.lr_schedule.name=cosine",
            "evaluate_test=false",
            "+data.patch_cache.source=prebuilt",
        ]
        assert spec["job_spec"]["scheduling"]["timeout"] == "20400s"
        env = _env(spec)
        assert env["BLST_OUTPUT_ROOT"] == output_root
        assert env["BLST_VALIDATION_EXPORT_URI"].endswith(
            f"{label}/eval_validation_patches.parquet"
        )


def test_every_spec_composes_and_passes_the_guards(launch, capsys):
    for mode in launch.TESSERA_MODES:
        for spec in _dry_run(launch, capsys, mode, "--seed", "1"):
            config, *overrides = _container(spec)["args"][1:]
            guard_modeling_config(compose_config("modeling", config, overrides), config)


def test_selection_and_refusals(launch, capsys):
    (spec,) = _dry_run(launch, capsys, "tessera", "--seed", "2")
    assert spec["display_name"].endswith("tessera-temporal-seed2-ep40-cos-notest")
    for argv in (
        ["tessera", "--evaluate-test"],
        ["tessera-spatial-holdout", "--evaluate-test"],
        ["tessera", "--arm", "L4"],
        ["tessera", "--seed", "3"],
    ):
        with pytest.raises(SystemExit):
            launch.main([*argv, "--source-sha", SHA])


def test_config_inherits_tessera_arm_and_adds_only_the_option_and_the_output_root() -> None:
    base = compose_config("modeling", TESSERA_CONFIG)
    holdout = compose_config("modeling", TESSERA_SPATIAL_HOLDOUT_CONFIG)
    assert dict(holdout.spatial_holdout) == {"enabled": True, "assignment": "v1"}
    assert holdout.output_root != base.output_root and "holdout" in holdout.output_root
    rest = {k: v for k, v in holdout.items() if k not in ("spatial_holdout", "output_root")}
    assert rest == {k: v for k, v in base.items() if k != "output_root"}


def test_guard_admits_the_tessera_holdout_with_the_prebuilt_cache() -> None:
    cfg = compose_config("modeling", TESSERA_SPATIAL_HOLDOUT_CONFIG, _OK)
    guard_modeling_config(cfg, TESSERA_SPATIAL_HOLDOUT_CONFIG)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            ["evaluate_test=true", "+data.patch_cache.source=prebuilt"],
            "evaluate_test must be false",
        ),
        (["evaluate_test=false"], "patch_cache.source must be prebuilt"),
        (
            [*_OK, "+data.patch_cache.allow_job_local_fallback=true"],
            "allow_job_local_fallback must be false",
        ),
        ([*_OK, "spatial_holdout.assignment=cv5-fold0"], "only 'v1' is admitted"),
        ([*_OK, "spatial_holdout.enabled=false"], "enabled must be true"),
    ],
)
def test_guard_refuses_what_the_tessera_holdout_does_not_admit(overrides, match) -> None:
    cfg = compose_config("modeling", TESSERA_SPATIAL_HOLDOUT_CONFIG, overrides)
    with pytest.raises(ValueError, match=match):
        guard_modeling_config(cfg, TESSERA_SPATIAL_HOLDOUT_CONFIG)


def test_the_option_is_refused_on_the_ordinary_tessera_config() -> None:
    cfg = compose_config("modeling", TESSERA_SPATIAL_HOLDOUT_CONFIG, _OK)
    with pytest.raises(ValueError, match="only admitted on"):
        guard_modeling_config(cfg, TESSERA_CONFIG)
    guard_modeling_config(
        compose_config("modeling", TESSERA_CONFIG, ["evaluate_test=false"]), TESSERA_CONFIG
    )
