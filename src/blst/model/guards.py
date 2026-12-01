"""Fail-closed config-identity guards for the v6 modeling runs.

The runner calls :func:`guard_modeling_config` before the run-log session opens
the output path and before any source read, so a drifted invocation cannot create
a run directory, touch the data bucket or start a paid GPU job. The guards read
only the resolved config and raise on any deviation from the frozen contract:
the v6 ablation lock (nine arms), the spatial-holdout variants, the locked
aggregation, and the closed test year (``evaluate_test`` is an explicit opt-in).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from omegaconf import DictConfig, OmegaConf

from blst.data.features.contracts import FEATURE_SCHEMA_VERSION_V6
from blst.data.training.contracts import split_for_year
from blst.model.aggregation import (
    AGGREGATION_ARITHMETIC,
    resolve_aggregation_method,
)
from blst.model.channels import (
    V6_ABLATION_ARMS,
    V6_ABLATION_LOCKED_CONFIG_NAMES,
    feature_order_for,
    schema_version_from_config,
    selection_from_config,
)
from blst.model.contracts import (
    REAL_PATCH_CELLS,
    REAL_PATCH_PX,
)
from blst.model.lr_schedule import lr_schedule_from_config
from blst.model.spatial_holdout import (
    CV_PARTITION,
    SPATIAL_HOLDOUT_ASSIGNMENT,
    SPATIAL_HOLDOUT_CONFIG_ARMS,
    SPATIAL_HOLDOUT_CV_ARMS,
    SPATIAL_HOLDOUT_CV_ASSIGNMENTS,
    SPATIAL_HOLDOUT_CV_SEED,
    TESSERA_CONFIG,
    TESSERA_SPATIAL_HOLDOUT_CONFIG,
    load_assignment,
    resolve_assignment_path,
    spatial_holdout_from_config,
)
from blst.util import data_root

_ALLOWED_CONTRACT_LOSSES = frozenset({"masked_l1", "thermal_aware"})
_ALLOWED_FEATURE_ORDERS = frozenset(
    {"v3_first_c", "v3_named_subset", "v6_registry", "v6_named_subset"}
)


def contract_invariants(cfg: DictConfig) -> None:
    """Assert the declared frozen contract invariants; fail closed on drift.

    ``configs/modeling/_base.yaml`` declares the frozen geometry, temporal
    split, loss, and feature order so they are visible in every
    resolved config. They are not free parameters: a mismatch with the
    contract constants raises instead of silently training on a drifted
    geometry or loss. The v6 ablation configs declare ``thermal_aware`` for the L5
    arm; it is still checked against the resolved channel selection. The split mapping itself stays a policy
    constant and is only probed here for the two holdout years.
    """
    declared = cfg.get("contract")
    if declared is None:
        raise ValueError("config is missing the frozen 'contract' block")
    expected_geometry: dict[str, object] = {
        "split": "temporal",
        "patch_px": REAL_PATCH_PX,
        "patch_cells": REAL_PATCH_CELLS,
    }
    for key, value in expected_geometry.items():
        actual = declared.get(key)
        if actual != value:
            raise ValueError(
                f"contract.{key} = {actual!r} contradicts the frozen contract value {value!r}"
            )
    loss = declared.get("loss")
    if loss not in _ALLOWED_CONTRACT_LOSSES:
        raise ValueError(
            f"contract.loss = {loss!r} is not one of {sorted(_ALLOWED_CONTRACT_LOSSES)}"
        )
    feature_order = declared.get("feature_order")
    if feature_order not in _ALLOWED_FEATURE_ORDERS:
        raise ValueError(
            "contract.feature_order = "
            f"{feature_order!r} is not one of {sorted(_ALLOWED_FEATURE_ORDERS)}"
        )
    selection = selection_from_config(cfg)
    schema_version = schema_version_from_config(cfg)
    expected_order = feature_order_for(selection, schema_version)
    if feature_order != expected_order:
        raise ValueError(
            f"contract.feature_order = {feature_order!r} does not match the resolved "
            f"channel selection ({expected_order!r}, C={selection.n_active})"
        )
    if not bool(cfg.get("ablation_lock", False)) and loss != "masked_l1":
        raise ValueError("thermal_aware loss is only admitted on ablation_lock configs")
    ablation_lock = bool(cfg.get("ablation_lock", False))
    release = cfg.get("ablation_release")
    if feature_order in ("v6_registry", "v6_named_subset"):
        if schema_version != FEATURE_SCHEMA_VERSION_V6:
            raise ValueError(
                f"{feature_order} requires feature schema version {FEATURE_SCHEMA_VERSION_V6}"
            )
        if ablation_lock:
            if release != "v6":
                raise ValueError(
                    f"{feature_order} is not an ablation-lock profile outside the v6 lock"
                )
        elif feature_order == "v6_named_subset":
            raise ValueError("v6_named_subset is only admitted on the v6 ablation lock")
    else:
        if release == "v6":
            raise ValueError(
                f"ablation_release 'v6' requires a v6 feature order; got {feature_order!r}"
            )
        if not ablation_lock and feature_order != "v3_first_c":
            raise ValueError("v3_named_subset is only admitted on ablation_lock configs")
    if split_for_year(2024) != "validation" or split_for_year(2025) != "test":
        raise RuntimeError("temporal split contract no longer maps 2024/2025 as frozen")


# The first lock used 12 GiB for C=10. Scale the floor linearly with channel count so
# larger ablation subsets cannot silently reuse an undersized job-local cache.
_C10_CACHE_BYTES = 12_884_901_888
_C10_CACHE_CHANNELS = 10


def _check_ablation_channels(
    problems: list[str],
    cfg: DictConfig,
    *,
    label: str,
    expected_names: list[str],
    expected_loss: str,
) -> None:
    selection = selection_from_config(cfg)
    if list(selection.names) != expected_names:
        problems.append(
            f"active channels for {label} must be {expected_names}; got {list(selection.names)}"
        )
    actual_loss = OmegaConf.select(cfg, "contract.loss")
    if actual_loss != expected_loss:
        problems.append(f"contract.loss={actual_loss!r} (expected {expected_loss!r} for {label})")
    cache_bytes = OmegaConf.select(cfg, "data.cache_max_bytes")
    min_cache = int(_C10_CACHE_BYTES * (selection.n_active / _C10_CACHE_CHANNELS))
    if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, int) or cache_bytes < min_cache:
        problems.append(
            f"data.cache_max_bytes={cache_bytes!r} "
            f"(expected an int >= {min_cache} for C={selection.n_active})"
        )


def assert_tessera_training_lock(cfg: DictConfig) -> None:
    """Fail closed unless the config is the TESSERA seed arm on the v6 lock."""
    from blst.data.embeddings.product import tessera_product_prefix

    problems: list[str] = []
    if cfg.get("ablation_lock") is not True or cfg.get("ablation_release") != "v6":
        problems.append("tessera arm must keep the v6 ablation lock")
    if not bool(OmegaConf.select(cfg, "data.tessera_enabled")):
        problems.append("data.tessera_enabled must be true")
    root = str(OmegaConf.select(cfg, "data.tessera_embeddings_root") or "")
    if root != tessera_product_prefix():
        problems.append(f"data.tessera_embeddings_root={root!r}")
    arm = V6_ABLATION_ARMS.get("L4")
    if arm is None:
        problems.append("L4 arm missing")
    else:
        _check_ablation_channels(
            problems,
            cfg,
            label="tessera arm",
            expected_names=list(arm.channels),
            expected_loss=arm.loss,
        )
    for key, expected in _v6_lock_expected().items():
        actual = OmegaConf.select(cfg, key)
        if actual != expected or isinstance(actual, bool) != isinstance(expected, bool):
            problems.append(f"{key}={actual!r} (expected {expected!r})")
    if evaluate_test_from_config(cfg):
        problems.append("evaluate_test must be false (test 2025 stays closed)")
    if list(cfg.data.get("splits") or []) != ["train", "validation"]:
        problems.append("tessera data.splits must be exactly ['train', 'validation']")
    output_root = str(cfg.get("output_root", ""))
    if not output_root or output_root.startswith("gs://") or "/runs/" not in output_root:
        problems.append(f"output_root={output_root!r}")
    if problems:
        raise ValueError("tessera training lock is off-contract: " + "; ".join(problems))


def assert_ablation_lock(cfg: DictConfig) -> None:
    """Fail closed unless the config is a v6 ablation arm on the pinned lock."""
    release = cfg.get("ablation_release")
    if release != "v6":
        raise ValueError(f"ablation_release={release!r} is not a known ablation release")
    _assert_ablation_lock_v6(cfg)


@dataclass(frozen=True)
class EarlyStoppingSpec:
    """Validated ``early_stopping`` block (admitted on the v6 ablation configs only)."""

    enabled: bool
    patience: int
    min_delta: float

    def payload(self) -> dict[str, object]:
        return {"enabled": self.enabled, "patience": self.patience, "min_delta": self.min_delta}


def early_stopping_from_config(cfg: DictConfig) -> EarlyStoppingSpec:
    """Read and type-check ``early_stopping``; a missing block means disabled."""
    block = cfg.get("early_stopping")
    if block is None:
        return EarlyStoppingSpec(False, 10, 0.0)
    enabled = block.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"early_stopping.enabled must be a bool, got {enabled!r}")
    patience = block.get("patience", 10)
    if not _is_plain_int(patience) or patience < 1:
        raise ValueError(f"early_stopping.patience must be an int >= 1, got {patience!r}")
    min_delta = block.get("min_delta", 0.0)
    if (
        isinstance(min_delta, bool)
        or not isinstance(min_delta, (int, float))
        or not math.isfinite(min_delta)
        or min_delta < 0
    ):
        raise ValueError(
            f"early_stopping.min_delta must be a finite number >= 0, got {min_delta!r}"
        )
    return EarlyStoppingSpec(enabled, int(patience), float(min_delta))


def evaluate_test_from_config(cfg: DictConfig) -> bool:
    """Read ``evaluate_test``; missing means the 2025 test split stays closed.

    The archived repository defaulted to scoring the test year once. Here the test
    split is an explicit opt-in: only ``evaluate_test: true`` lets any code open it.
    """
    value = cfg.get("evaluate_test", False)
    if not isinstance(value, bool):
        raise ValueError(f"evaluate_test must be a bool, got {value!r}")
    return value


CACHE_BUILD_WORKERS_MAX = 4


def cache_build_workers_from_config(cfg: DictConfig) -> int:
    """Read ``data.cache_build_workers``; missing means the serial reference path.

    An operational setting only: it bounds the reader threads that fill the
    job-local cache and never changes the cached content, so it is not pinned
    by the scientific locks and not part of any policy hash.
    """
    value = OmegaConf.select(cfg, "data.cache_build_workers", default=1)
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= CACHE_BUILD_WORKERS_MAX
    ):
        raise ValueError(
            f"data.cache_build_workers must be an int in [1, {CACHE_BUILD_WORKERS_MAX}], "
            f"got {value!r}"
        )
    return value


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _v6_lock_expected() -> dict[str, object]:
    """Exact pins of the v6 ablation lock.

    ``seed`` and ``trainer.max_epochs`` are parameters (validated separately),
    everything else must match exactly. ``trainer.lr_schedule.name``
    (constant|cosine) is a run parameter too; its ``warmup_epochs`` and
    ``eta_min`` are pinned in :func:`_assert_ablation_lock_v6`. The roots are
    read from ``$BLST_DATA_ROOT`` at call time, like the configs do.
    """
    root = data_root()
    return {
        "data.kind": "real",
        "data.mode": "stream",
        "data.max_patches_per_split": None,
        "data.shuffle_train": True,
        "data.batch_size": 4,
        "data.num_workers": 0,
        "data.pin_memory": False,
        "data.feature_schema_version": FEATURE_SCHEMA_VERSION_V6,
        "model.depth": 4,
        "model.base_width": 32,
        "trainer.learning_rate": 1.0e-3,
        "trainer.weight_decay": 0.0,
        "trainer.precision": "16-mixed",
        "trainer.accelerator": "gpu",
        "wandb.mode": "online",  # recorded in every archived config; no longer used by the code
        "aggregation": "arithmetic",
        "data_release_id": "training/v3",
        "features_root": f"{root}/features/v6",
        "training_root": f"{root}/training/v3",
        "patch_index_root": f"{root}/training/patch-index/v3",
        "ard_root": f"{root}/ard/full/2017-2026-s2-mosaic-v10",
    }


def _assert_ablation_lock_v6(cfg: DictConfig) -> None:
    """Fail closed unless the config is a v6 ablation arm on the pinned lock."""
    problems: list[str] = []
    if cfg.get("ablation_lock") is not True:
        problems.append("ablation_lock marker is not true")
    arm_id = cfg.get("ablation_arm")
    arm = V6_ABLATION_ARMS.get(arm_id) if isinstance(arm_id, str) else None
    if arm is None:
        problems.append(f"ablation_arm={arm_id!r} (expected one of {sorted(V6_ABLATION_ARMS)})")
    for key in ("ablation_stage", "ablation_isolation"):
        if cfg.get(key) is not None:
            problems.append(f"{key}={cfg.get(key)!r} (expected null on a v6 arm)")
    # ``stage1_residual_prior`` keeps its archived name: it is part of every stored config.
    if cfg.get("stage1_residual_prior") is not True:
        problems.append("ablation configs require the frozen residual prior")
    for marker in ("stage1_lock", "stage1_full", "stage1_probe"):
        if bool(cfg.get(marker, False)):
            problems.append(f"ablation config must not carry {marker}")
    for key, expected in _v6_lock_expected().items():
        actual = OmegaConf.select(cfg, key)
        if actual != expected or isinstance(actual, bool) != isinstance(expected, bool):
            problems.append(f"{key}={actual!r} (expected {expected!r})")
    devices = OmegaConf.select(cfg, "trainer.devices")
    if not _is_plain_int(devices) or devices != 1:
        problems.append(f"trainer.devices={devices!r} (expected 1)")
    if list(cfg.data.get("splits") or []) != ["train", "validation"]:
        problems.append("ablation data.splits must be exactly ['train', 'validation']")
    if list(cfg.data.get("scene_ids") or []):
        problems.append("ablation data.scene_ids must be empty")
    seed = cfg.get("seed")
    if not _is_plain_int(seed) or seed < 0:
        problems.append(f"seed={seed!r} (expected an int >= 0)")
    max_epochs = OmegaConf.select(cfg, "trainer.max_epochs")
    if not _is_plain_int(max_epochs) or max_epochs < 1:
        problems.append(f"trainer.max_epochs={max_epochs!r} (expected an int >= 1)")
    try:
        early_stopping_from_config(cfg)
        evaluate_test_from_config(cfg)
    except ValueError as exc:
        problems.append(str(exc))
    if OmegaConf.select(cfg, "trainer.lr_schedule") is None:
        problems.append("trainer.lr_schedule block is missing")
    else:
        try:
            lr_schedule_from_config(cfg)
        except ValueError as exc:
            problems.append(str(exc))
        warmup = OmegaConf.select(cfg, "trainer.lr_schedule.warmup_epochs")
        if not _is_plain_int(warmup) or warmup != 2:
            problems.append(f"trainer.lr_schedule.warmup_epochs={warmup!r} (expected 2)")
        eta_min = OmegaConf.select(cfg, "trainer.lr_schedule.eta_min")
        if isinstance(eta_min, bool) or not isinstance(eta_min, (int, float)) or eta_min != 0.0:
            problems.append(f"trainer.lr_schedule.eta_min={eta_min!r} (expected 0.0)")
    if arm is not None:
        _check_ablation_channels(
            problems,
            cfg,
            label=f"v6 arm {arm.arm_id}",
            expected_names=list(arm.channels),
            expected_loss=arm.loss,
        )
        expected_order = "v6_registry" if len(arm.channels) == 22 else "v6_named_subset"
        try:
            actual_order = feature_order_for(
                selection_from_config(cfg), schema_version_from_config(cfg)
            )
        except ValueError as exc:
            problems.append(str(exc))
        else:
            if actual_order != expected_order:
                problems.append(
                    f"resolved feature order {actual_order!r} (expected {expected_order!r})"
                )
        if OmegaConf.select(cfg, "contract.feature_order") != expected_order:
            problems.append(
                f"contract.feature_order={OmegaConf.select(cfg, 'contract.feature_order')!r} "
                f"(expected {expected_order!r})"
            )
    output_root = str(cfg.get("output_root", ""))
    segments = output_root.split("/")
    seed_segment = f"seed-{seed}" if _is_plain_int(seed) else None
    if (
        not output_root
        or output_root.startswith("gs://")
        or "/runs/" not in output_root
        or seed_segment is None
        or seed_segment not in segments
    ):
        problems.append(
            f"output_root={output_root!r} (expected a job-local path under data/runs/ "
            f"with a 'seed-{seed}' segment)"
        )
    if problems:
        raise ValueError("v6 ablation lock is off-contract: " + "; ".join(problems))


_LOCKED_AGGREGATION_CONFIGS = frozenset(
    {
        *V6_ABLATION_LOCKED_CONFIG_NAMES,
        *SPATIAL_HOLDOUT_CONFIG_ARMS,
    }
)


def assert_aggregation_arithmetic_for_locked(cfg: DictConfig, config_name: str | None) -> None:
    """Locked v6 profiles must keep arithmetic aggregation."""
    if config_name not in _LOCKED_AGGREGATION_CONFIGS:
        return
    method = resolve_aggregation_method(cfg.get("aggregation"))
    if method != AGGREGATION_ARITHMETIC:
        raise ValueError(
            f"config {config_name!r} is locked to aggregation='arithmetic'; got {method!r}"
        )


_PATCH_CACHE_KEYS = frozenset(
    {"source", "uri_root", "allow_job_local_fallback", "download_workers", "download_retries"}
)


def _check_patch_cache(cfg: DictConfig) -> None:
    """Validate ``data.patch_cache`` when present (the prebuilt-cache selection)."""
    data_cfg = cfg.get("data")
    raw = data_cfg.get("patch_cache") if data_cfg is not None else None
    if raw is None:
        return
    container = OmegaConf.to_container(raw, resolve=True) if isinstance(raw, DictConfig) else raw
    if not isinstance(container, dict):
        raise ValueError("data.patch_cache must be a mapping")
    values = {str(key): value for key, value in container.items()}
    unknown = sorted(set(values) - _PATCH_CACHE_KEYS)
    if unknown:
        raise ValueError(f"unknown data.patch_cache key(s) {unknown}")
    source = values.get("source")
    if source not in ("job_local", "prebuilt"):
        raise ValueError(
            f"data.patch_cache.source must be 'job_local' or 'prebuilt', got {source!r}"
        )
    fallback = values.get("allow_job_local_fallback", False)
    if not isinstance(fallback, bool):
        raise ValueError(
            f"data.patch_cache.allow_job_local_fallback must be a bool, got {fallback!r}"
        )
    if "uri_root" in values:
        uri_root = values["uri_root"]
        if not isinstance(uri_root, str) or not (
            uri_root.startswith("gs://") or uri_root.startswith("/")
        ):
            raise ValueError(
                f"data.patch_cache.uri_root must be a gs:// URI or absolute path, got {uri_root!r}"
            )
    for key in ("download_workers", "download_retries"):
        value = values.get(key, 1)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"data.patch_cache.{key} must be an int >= 1, got {value!r}")


def assert_spatial_holdout(cfg: DictConfig, config_name: str | None) -> None:
    """Admit the spatial holdout option on its ten configs only, and pin them.

    The assignment is ``v1``; the cross-validation folds ``cv5-fold0`` ... ``cv5-fold4``
    are admitted on the L1 and L4 configs at seed 0 only.

    A holdout config repeats one matrix arm on the v6 lock (checked by
    ``assert_ablation_lock``); on top of that the option must be on, the
    committed assignment must load, the test split stays unscored and the patch
    cache is built in the job (a prebuilt cache holds the published scaler).

    The TESSERA config (``tessera_arm_spatial_holdout``, assignment ``v1`` only, no
    cross-validation fold) is the exception: it reads the published prebuilt cache, whose
    features the data module re-scales, and never falls back to a job-local build.
    """
    assignment = spatial_holdout_from_config(cfg)
    expected_arm = SPATIAL_HOLDOUT_CONFIG_ARMS.get(config_name or "")
    tessera = config_name == TESSERA_SPATIAL_HOLDOUT_CONFIG
    if expected_arm is None and not tessera:
        if assignment is not None:
            raise ValueError(
                "spatial_holdout.enabled=true is only admitted on "
                f"{sorted([*SPATIAL_HOLDOUT_CONFIG_ARMS, TESSERA_SPATIAL_HOLDOUT_CONFIG])}; "
                f"got config {config_name!r}"
            )
        return
    problems: list[str] = []
    if assignment is None:
        problems.append("spatial_holdout.enabled must be true")
    else:
        fold_run = assignment in SPATIAL_HOLDOUT_CV_ASSIGNMENTS and expected_arm in (
            SPATIAL_HOLDOUT_CV_ARMS
        )
        if assignment != SPATIAL_HOLDOUT_ASSIGNMENT and not fold_run:
            problems.append(
                f"spatial_holdout.assignment={assignment!r} (only {SPATIAL_HOLDOUT_ASSIGNMENT!r} "
                f"is admitted; the cross-validation folds {list(SPATIAL_HOLDOUT_CV_ASSIGNMENTS)} "
                f"only on the arms {list(SPATIAL_HOLDOUT_CV_ARMS)})"
            )
        # The launcher puts a fold in the run label and so in the output root; a fold named
        # there must be the configured one (a wrong override fails before training).
        labelled = set(re.findall(rf"{CV_PARTITION}-fold\d+", str(cfg.get("output_root", ""))))
        if labelled and labelled != {assignment}:
            problems.append(
                f"output_root names {sorted(labelled)} but the assignment is {assignment!r}"
            )
        if fold_run and cfg.get("seed") != SPATIAL_HOLDOUT_CV_SEED:
            problems.append(
                f"a cross-validation fold runs seed {SPATIAL_HOLDOUT_CV_SEED} only, "
                f"got seed={cfg.get('seed')!r}"
            )
        try:
            load_assignment(resolve_assignment_path(assignment))
        except (OSError, ValueError) as exc:
            problems.append(f"spatial_holdout.assignment={assignment!r} does not load: {exc}")
    if cfg.get("ablation_release") != "v6" or cfg.get("ablation_arm") != expected_arm:
        problems.append(
            f"ablation_release/arm={cfg.get('ablation_release')!r}/{cfg.get('ablation_arm')!r} "
            f"(expected 'v6'/{expected_arm!r})"
        )
    if evaluate_test_from_config(cfg):
        problems.append("evaluate_test must be false (test 2025 stays sealed)")
    source = OmegaConf.select(cfg, "data.patch_cache.source", default="job_local")
    if tessera:
        if source != "prebuilt":
            problems.append("data.patch_cache.source must be prebuilt (launcher: --patch-cache)")
        if OmegaConf.select(cfg, "data.patch_cache.allow_job_local_fallback", default=False):
            problems.append("data.patch_cache.allow_job_local_fallback must be false")
    elif source != "job_local":
        problems.append("data.patch_cache.source must be job_local")
    if problems:
        raise ValueError(
            f"spatial holdout config {config_name!r} is off-contract: " + "; ".join(problems)
        )


def guard_modeling_config(cfg: DictConfig, config_name: str | None) -> None:
    """Run the config-identity guards before any run directory or source read.

    The runner calls this before the run-log session opens the output path, so a
    drifted invocation cannot create a run directory or begin a paid GPU run.
    Re-invoked by :func:`run_modeling` for programmatic callers; the guards are
    pure assertions and idempotent.

    ``config_name`` is the Hydra config the run was composed from. The markers of the
    closed stage-1 work (``stage1_probe``, ``stage1_full``, ...) are refused outright.
    """
    for marker in (
        "stage1_probe",
        "stage1_full",
        "stage1_efficiency",
        "stage1_efficiency_fit",
        "stage1_verification",
    ):
        if bool(cfg.get(marker, False)):
            raise ValueError(f"{marker} belongs to closed work and is not admitted here")
    cache_build_workers_from_config(cfg)
    _check_patch_cache(cfg)
    holdout_config = config_name in SPATIAL_HOLDOUT_CONFIG_ARMS
    v6_config = config_name in V6_ABLATION_LOCKED_CONFIG_NAMES or holdout_config
    _ablation_names = (*V6_ABLATION_LOCKED_CONFIG_NAMES, *SPATIAL_HOLDOUT_CONFIG_ARMS)
    tessera_config = config_name in (TESSERA_CONFIG, TESSERA_SPATIAL_HOLDOUT_CONFIG)
    if (
        bool(cfg.get("stage1_residual_prior", False))
        and config_name not in _ablation_names
        and not tessera_config
    ):
        raise ValueError(
            "stage1_residual_prior is the residual-prior representation of the v6 arms "
            f"but is set on config {config_name!r}; refusing to run"
        )
    if (
        bool(cfg.get("ablation_lock", False))
        and config_name not in _ablation_names
        and not tessera_config
    ):
        raise ValueError(
            f"ablation_lock is the v6 arm marker but is set on config {config_name!r}; "
            "refusing to run"
        )
    if early_stopping_from_config(cfg).enabled and not v6_config:
        raise ValueError("early_stopping.enabled=true is only admitted on the v6 arm configs")
    release = cfg.get("ablation_release")
    if config_name in V6_ABLATION_LOCKED_CONFIG_NAMES:
        arm_id = cfg.get("ablation_arm")
        arm = V6_ABLATION_ARMS.get(arm_id) if isinstance(arm_id, str) else None
        if release != "v6" or arm is None or arm.config_name != config_name:
            raise ValueError(
                f"config {config_name!r} requires ablation_release='v6' and its own "
                f"ablation_arm; got release={release!r} arm={arm_id!r}"
            )
    elif release is not None and not tessera_config and not holdout_config:
        raise ValueError(
            f"ablation_release={release!r} is only admitted on the v6 arm configs; "
            f"got config {config_name!r}"
        )
    if tessera_config:
        assert_tessera_training_lock(cfg)
    assert_spatial_holdout(cfg, config_name)
    if config_name in _ablation_names:
        assert_ablation_lock(cfg)
    assert_aggregation_arithmetic_for_locked(cfg, config_name)


__all__ = [
    "CACHE_BUILD_WORKERS_MAX",
    "EarlyStoppingSpec",
    "assert_ablation_lock",
    "assert_aggregation_arithmetic_for_locked",
    "assert_spatial_holdout",
    "assert_tessera_training_lock",
    "cache_build_workers_from_config",
    "contract_invariants",
    "early_stopping_from_config",
    "evaluate_test_from_config",
    "guard_modeling_config",
]
