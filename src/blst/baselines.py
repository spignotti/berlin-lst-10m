"""``blst-baseline``: the two reference arms of every result table.

- ``naive <config> [overrides]``: the prior-expand baseline (``blst.model.baseline``)
  over the train and validation patches.
- ``forest <config> [overrides]``: the random-forest residual baseline
  (``blst.model.random_forest``), one forest per v6 ladder rung L1-L4, fitted on a
  seeded reservoir of train cells and scored on every validation patch.

Both compose ``configs/modeling/<config>.yaml`` with Hydra overrides, the same way
``blst-train`` does (``baseline_v6``, ``random_forest_v6``, ``random_forest_v6_smoke``).
They read the published patch index under ``$BLST_DATA_ROOT`` and write only under
``output_root``.

The 2025 test split stays closed: a config may list only the train and validation
splits, and test is added only with ``evaluate_test=true`` (default false). The
archived full random-forest run (``random-forest-v6-full``) scored the test year once
with that switch; the validation-only run (``random-forest-v6-val-full``) did not.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from omegaconf import DictConfig, OmegaConf

from blst.config import compose_config
from blst.data.features.contracts import FEATURE_SCHEMA_VERSION_V6
from blst.io import RunLogSession, log_event
from blst.model import baseline as naive
from blst.model.aggregation import resolve_aggregation_method
from blst.model.channels import (
    ActiveChannelSelection,
    resolve_schema_selection,
    schema_version_from_config,
)
from blst.model.evaluation_exports import (
    EvaluationIdentity,
    patch_export_filename,
    write_patch_export,
)
from blst.model.guards import evaluate_test_from_config
from blst.model.patches import (
    PatchRef,
    RealPatchReader,
    RealSourceConfig,
    assert_scaler_spec_matches,
    load_patch_refs,
)
from blst.model.random_forest import (
    CONFIG_FILE,
    N_V6_CHANNELS,
    PROBE_FILE,
    TRAIN_ROWS_FILE,
    EvalSplit,
    ForestSpec,
    StageResult,
    StageSelection,
    build_report,
    collect_eval_split,
    collect_train_pool,
    git_revision_for,
    load_model,
    model_file_name,
    probe_residuals,
    resolve_report_ssim_data_range,
    resolve_stage_selection,
    score_stage,
    stage_matrix,
    summarize_records,
    verify_replay,
    write_model,
    write_report,
    write_train_rows,
)
from blst.util import data_root

_logger = logging.getLogger(__name__)

TEST_SPLIT = "test"
_REPLAY_ROWS = 2048
_PROBE_SCALARS = ("patch_id", "split", "filled_feature_pixels")
_SPLIT_YEARS = {"train": range(2017, 2024), "validation": (2024,), TEST_SPLIT: (2025,)}

# The v3 data chain (features/v6, feature schema 5), relative to the data root.
V6_CHAIN = {
    "data_release_id": "training/v3",
    "features_root": "features/v6",
    "training_root": "training/v3",
    "patch_index_root": "training/patch-index/v3",
    "ard_root": "ard/full/2017-2026-s2-mosaic-v10",
}


def check_v6_chain(cfg: DictConfig) -> None:
    """Fail closed unless the config reads exactly the v3 data chain under the data root."""
    if schema_version_from_config(cfg) != FEATURE_SCHEMA_VERSION_V6:
        raise ValueError(f"baselines need data.feature_schema_version={FEATURE_SCHEMA_VERSION_V6}")
    root = data_root()
    expected = {
        key: value if key == "data_release_id" else f"{root}/{value}"
        for key, value in V6_CHAIN.items()
    }
    drift = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
    if drift:
        raise ValueError(f"baselines require the v3 data chain; mismatched roots: {drift}")


def resolve_splits(cfg: DictConfig, allowed: tuple[str, ...]) -> tuple[str, ...]:
    """Return the configured splits, plus test only when ``evaluate_test`` is true."""
    raw = cfg.get("splits")
    splits = tuple(str(s) for s in (raw if raw is not None else allowed))
    if splits != allowed:
        raise ValueError(
            f"splits must be exactly {list(allowed)}, got {list(splits)}; "
            "the 2025 test split is added only with evaluate_test=true"
        )
    if evaluate_test_from_config(cfg):
        return (*splits, TEST_SPLIT)
    return splits


def source_config(cfg: DictConfig) -> RealSourceConfig:
    """Build the published-source config from the resolved Hydra config."""
    required = ("patch_index_root", "training_root", "features_root", "ard_root")
    missing = [key for key in required if not cfg.get(key)]
    if missing:
        raise ValueError(f"baselines require {missing} in the config")
    return RealSourceConfig(
        patch_index_root=str(cfg.patch_index_root),
        training_root=str(cfg.training_root),
        features_root=str(cfg.features_root),
        ard_root=str(cfg.ard_root),
        aggregation=resolve_aggregation_method(cfg.get("aggregation")),
    )


def _check_years(refs: Sequence[PatchRef]) -> None:
    for ref in refs:
        if ref.year not in _SPLIT_YEARS.get(ref.split, ()):
            raise ValueError(f"split/year drift for patch {ref.patch_id}")


def _take_first(refs: list[PatchRef], limit: object) -> list[PatchRef]:
    """Bound a split's refs to the first ``limit`` indexed rows (None = all)."""
    if limit is None:
        return refs
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("patch bound must be an integer or null")
    if limit < 0:
        raise ValueError(f"patch bound must be >= 0, got {limit}")
    return refs[:limit]


# ── naive prior-expand baseline ──────────────────────────────────────────


def run_naive(cfg: DictConfig, *, run_id: str) -> int:
    """Evaluate the naive baseline and write its report and per-patch exports."""
    output_root = str(cfg.output_root)
    splits = resolve_splits(cfg, ("train", "validation"))
    scene_ids = tuple(str(s) for s in (cfg.get("scene_ids") or [])) or None
    max_patches = cfg.get("max_patches_per_split")
    source = source_config(cfg)
    ssim_range = naive.resolve_report_ssim_data_range(source)
    log_event(
        _logger,
        logging.INFO,
        "config",
        run_id=run_id,
        output_root=output_root,
        splits=list(splits),
        scene_ids=list(scene_ids or []),
        max_patches_per_split=max_patches,
        data_range_k=ssim_range.data_range_k,
    )
    refs = naive.load_refs(
        source,
        splits=splits,
        scene_ids=scene_ids,
        max_patches_per_split=None if max_patches is None else int(max_patches),
    )
    _check_years(refs)
    reader = RealPatchReader(source)
    assert_scaler_spec_matches(
        reader.scaler,
        schema_version=FEATURE_SCHEMA_VERSION_V6,
        selection=resolve_schema_selection(FEATURE_SCHEMA_VERSION_V6, n_active_channels=None),
    )
    requested = Counter(ref.split for ref in refs)
    records, summaries = naive.evaluate_baseline(
        reader, refs, ssim_range=ssim_range, requested_per_split=dict(requested)
    )
    report = naive.build_report(
        cfg=source,
        records=records,
        summaries=summaries,
        exclusions=dict(reader.exclusions),
        git_revision=naive.git_revision_for(output_root, run_id),
        ssim_range=ssim_range,
    )
    uri = naive.write_report(report, f"{output_root.rstrip('/')}/baseline_report.json")

    print(f"Baseline - run {run_id} ({report.method})")
    for split in sorted(summaries):
        summary = summaries[split]
        mae = "n/a" if summary.mae is None else f"{summary.mae:.4f}"
        ssim = "n/a" if summary.ssim is None else f"{summary.ssim:.4f}"
        print(
            f"  {split:<11} patches {summary.evaluated_patches}/"
            f"{summary.requested_patches} | cells {summary.valid_cells} | "
            f"MAE {mae} K | SSIM {ssim} ({summary.ssim_windows} windows)"
        )
    for reason, count in sorted(reader.exclusions.items()):
        print(f"  Excluded [{reason}]: {count}")
    print(f"  Report: {uri}")

    # Every indexed row of a requested split must be evaluated or excluded.
    for split, summary in summaries.items():
        accounted = summary.evaluated_patches + sum(summary.exclusions.values())
        if accounted != summary.requested_patches:
            print(
                f"  FAIL: {split} accounting {accounted} != requested {summary.requested_patches}"
            )
            return 1
    if not any(summary.valid_cells > 0 for summary in summaries.values()):
        print("  FAIL: no valid cell evaluated in any split")
        return 1

    seed_raw = cfg.get("seed")
    identity = EvaluationIdentity(
        arm=naive.METHOD,
        seed=None if seed_raw is None else int(seed_raw),
        run_id=run_id,
        checkpoint=None,
    )
    for split in ("validation", TEST_SPLIT):
        if split not in summaries or summaries[split].evaluated_patches == 0:
            continue
        export_path = write_patch_export(
            [asdict(r) for r in records if r.split == split],
            Path(output_root) / patch_export_filename(split),
            identity=identity,
            split=split,
            ssim_range=ssim_range,
        )
        print(f"  Patch export [{split}]: {export_path}")
    return 0


# ── random-forest residual baseline ──────────────────────────────────────


def run_forest(cfg: DictConfig, *, run_id: str) -> int:
    """Fit the stage forests, score the eval splits, and write the artifacts."""
    started = time.monotonic()
    output_root = str(cfg.output_root)
    splits = resolve_splits(cfg, ("validation",))
    skip_test = TEST_SPLIT not in splits
    stages: list[StageSelection] = [resolve_stage_selection(int(s)) for s in cfg.get("stages", ())]
    spec = ForestSpec.from_config(cfg)
    seed = int(cfg.get("seed", 0))
    max_cells = int(cfg.get("max_cells", 500_000))
    max_train_patches = cfg.get("max_train_patches")
    max_patches = cfg.get("max_patches_per_split")
    probe_count = int(cfg.get("probe_patches_per_split", 1))
    profile = str(cfg.get("profile", ""))
    if probe_count < 1:
        raise ValueError(f"probe_patches_per_split must be >= 1, got {probe_count}")
    if profile not in ("full", "smoke"):
        raise ValueError("profile must be full or smoke")
    if seed != 0 or max_cells < 1 or max_cells > 500_000:
        raise ValueError("seed must be 0 and the reservoir cap must be <= 500000")
    if [stage.stage for stage in stages] != [1, 2, 3, 4]:
        raise ValueError("RF requires exactly stages 1, 2, 3, 4")
    if profile == "full" and (
        max_train_patches is not None or max_patches is not None or max_cells != 500_000
    ):
        raise ValueError("full RF requires all patches and max_cells=500000")
    Path(output_root).mkdir(parents=True, exist_ok=True)
    if any(Path(output_root).glob("random_forest_*")):
        raise ValueError("RF output root already contains artifacts; choose a fresh root")

    # Validate the SSIM artifact before any data read.
    source = source_config(cfg)
    ssim_range = resolve_report_ssim_data_range(source)

    with TemporaryDirectory(prefix="cache-", dir=output_root) as cache_root:
        log_event(
            _logger,
            logging.INFO,
            "config",
            run_id=run_id,
            output_root=output_root,
            splits=list(splits),
            skip_test=skip_test,
            stages=[stage.stage for stage in stages],
            seed=seed,
            max_cells=max_cells,
            max_train_patches=max_train_patches,
            max_patches_per_split=max_patches,
            n_estimators=spec.n_estimators,
            max_depth=spec.max_depth,
            n_jobs=spec.n_jobs,
            data_range_k=ssim_range.data_range_k,
        )
        refs = load_patch_refs(source, splits=("train", *splits))
        _check_years(refs)
        train_refs = _take_first([ref for ref in refs if ref.split == "train"], max_train_patches)
        if not train_refs:
            raise ValueError("no train patch is in scope")
        eval_refs = {
            split: _take_first([ref for ref in refs if ref.split == split], max_patches)
            for split in splits
        }
        reader = RealPatchReader(source)
        for stage in stages:
            assert_scaler_spec_matches(
                reader.scaler,
                schema_version=FEATURE_SCHEMA_VERSION_V6,
                selection=ActiveChannelSelection(names=stage.names, indices=stage.indices),
            )
        Path(output_root, CONFIG_FILE).write_text(OmegaConf.to_yaml(cfg), encoding="utf-8")

        pool = collect_train_pool(
            reader, train_refs, max_cells=max_cells, seed=seed, n_feature_channels=N_V6_CHANNELS
        )
        if pool.selected_cells == 0:
            raise RuntimeError("the train pool selected no cell")
        rows_sha256 = write_train_rows(pool.keys, f"{output_root}/{TRAIN_ROWS_FILE}")
        log_event(
            _logger,
            logging.INFO,
            "train_pool",
            requested=pool.requested_patches,
            read=pool.read_patches,
            exclusions=pool.exclusions,
            candidate_cells=pool.candidate_cells,
            duplicate_cells=pool.duplicate_cells,
            selected_cells=pool.selected_cells,
            overlapping_windows=pool.overlapping_windows,
            rows_sha256=rows_sha256,
            seconds=round(pool.seconds, 1),
        )

        # Fit one stage at a time, serialize it and replay the artifact before dropping
        # the in-memory forest; scoring reloads one artifact at a time, so at most one
        # forest is resident.
        stage_results: dict[int, StageResult] = {}
        for stage in stages:
            model = spec.build()
            fit_started = time.monotonic()
            matrix = stage_matrix(pool.features, pool.prior_100m, stage)
            model.fit(matrix, pool.residual_k)
            fit_seconds = time.monotonic() - fit_started
            model_path = f"{output_root}/{model_file_name(stage.stage)}"
            model_sha256 = write_model(model, model_path)
            replay = verify_replay(model, model_path, matrix, rows=_REPLAY_ROWS)
            if not replay["identical"]:
                raise RuntimeError(f"stage {stage.stage}: serialized forest does not replay")
            stage_results[stage.stage] = StageResult(
                stage=stage.stage,
                channels=stage.names,
                n_active_channels=stage.n_active_channels,
                feature_order=stage.feature_order,
                model_file=model_file_name(stage.stage),
                model_sha256=model_sha256,
                fit_seconds=fit_seconds,
                replay=replay,
                splits={},
                patches=[],
            )
            log_event(
                _logger,
                logging.INFO,
                "stage_fit",
                stage=stage.stage,
                n_active_channels=stage.n_active_channels,
                fit_seconds=round(fit_seconds, 1),
                model_sha256=model_sha256,
            )
            del model, matrix

        caches: dict[str, EvalSplit] = {}
        for split in splits:
            caches[split] = collect_eval_split(
                reader, eval_refs[split], split=split, cache_root=cache_root
            )

        stage_probes: dict[int, dict[str, dict[int, np.ndarray]]] = {}
        for stage in stages:
            forest = load_model(f"{output_root}/{model_file_name(stage.stage)}")
            summaries = {}
            for split in splits:
                cache = caches[split]
                records = score_stage(
                    cache, forest, stage, ssim_range=ssim_range, aggregation=source.aggregation
                )
                summaries[split] = summarize_records(
                    records, requested=cache.requested_patches, exclusions=cache.exclusions
                )
                stage_results[stage.stage].patches.extend(records)
                stage_probes.setdefault(stage.stage, {})[split] = probe_residuals(
                    cache, forest, stage, _probe_indices(cache, probe_count)
                )
                log_event(
                    _logger,
                    logging.INFO,
                    "stage_scores",
                    stage=stage.stage,
                    split=split,
                    evaluated=summaries[split].evaluated_patches,
                    valid_cells=summaries[split].valid_cells,
                )
            stage_results[stage.stage].splits = summaries
            del forest

        probes = _write_probes(caches, stage_probes, probe_count, output_root, splits)
        report = build_report(
            cfg=source,
            ssim_range=ssim_range,
            spec=spec,
            scope={
                "run_id": run_id,
                "eval_splits": {split: len(eval_refs[split]) for split in splits},
                "profile": profile,
                "max_cells": max_cells,
                "seed": seed,
                "train_patches": len(train_refs),
                "max_train_patches": max_train_patches,
                "max_patches_per_split": max_patches,
                **({"test_split": "skipped"} if skip_test else {}),
            },
            pool=pool,
            max_cells=max_cells,
            seed=seed,
            rows_file=TRAIN_ROWS_FILE,
            rows_sha256=rows_sha256,
            stage_results=stage_results,
            probes=probes,
            resolved_config=CONFIG_FILE,
            cache_bytes=sum(
                Path(file).stat().st_size for c in caches.values() for file in c.feature_files
            ),
            runtime_seconds=time.monotonic() - started,
            git_revision=git_revision_for(output_root, run_id),
        )
        uri = write_report(report, f"{output_root}/random_forest_report.json")

        print(f"Random forest residual baseline - run {run_id}")
        print(
            f"  train pool {pool.selected_cells} rows from {pool.read_patches}/"
            f"{pool.requested_patches} patches ({pool.candidate_cells} candidate cells)"
        )
        for stage in stages:
            result = stage_results[stage.stage]
            for split in splits:
                summary = result.splits[split]
                mae = "n/a" if summary.mae is None else f"{summary.mae:.4f}"
                print(
                    f"  stage {stage.stage} {split:<11} patches {summary.evaluated_patches}/"
                    f"{summary.requested_patches} | cells {summary.valid_cells} | MAE {mae} K"
                )
        print(f"  Report: {uri}")

        failures = check_accounting(stage_results, splits, caches)
        for failure in failures:
            print(f"  FAIL: {failure}")
        if failures:
            return 1
        for stage in stages:
            identity = EvaluationIdentity(
                arm=f"random_forest_stage{stage.stage}",
                seed=seed,
                run_id=run_id,
                checkpoint=model_file_name(stage.stage),
            )
            for split in splits:
                write_patch_export(
                    [asdict(r) for r in stage_results[stage.stage].patches if r.split == split],
                    Path(output_root)
                    / patch_export_filename(split, prefix=f"eval_stage{stage.stage}"),
                    identity=identity,
                    split=split,
                    ssim_range=ssim_range,
                )
        return 0


def _probe_indices(cache: EvalSplit, per_split: int) -> list[int]:
    """Return the deterministic probe positions of one cached split."""
    return list(range(min(per_split, len(cache.patch_ids))))


def _write_probes(
    caches: dict[str, EvalSplit],
    stage_probes: dict[int, dict[str, dict[int, np.ndarray]]],
    probe_count: int,
    output_root: str,
    splits: tuple[str, ...],
) -> dict:
    """Write native features, physical prior and per-pixel residual replay probes."""
    entries: list[dict[str, str]] = []
    scalars: dict[str, list] = {key: [] for key in _PROBE_SCALARS}
    matrices: dict[str, list[np.ndarray]] = {
        "features": [],
        "prior_100m": [],
        "target_100m": [],
        "mask_100m": [],
    }
    residuals: dict[int, list[np.ndarray]] = {stage: [] for stage in stage_probes}
    for split in splits:
        cache = caches[split]
        for index in _probe_indices(cache, probe_count):
            entries.append({"patch_id": cache.patch_ids[index], "split": split})
            scalars["patch_id"].append(cache.patch_ids[index])
            scalars["split"].append(split)
            scalars["filled_feature_pixels"].append(cache.filled_feature_pixels[index])
            matrices["features"].append(np.load(cache.feature_files[index], allow_pickle=False))
            matrices["prior_100m"].append(cache.prior_100m[index])
            matrices["target_100m"].append(cache.target_100m[index])
            matrices["mask_100m"].append(cache.mask_100m[index])
            for stage in stage_probes:
                residuals[stage].append(stage_probes[stage][split][index])
    stacked: dict[str, np.ndarray] = {key: np.array(values) for key, values in scalars.items()}
    stacked.update({key: np.stack(values) for key, values in matrices.items()})
    stacked.update({f"residual_stage{s}": np.stack(v) for s, v in residuals.items()})
    probe_path = f"{output_root}/{PROBE_FILE}"
    np.savez(probe_path, **stacked)
    return {
        "file": PROBE_FILE,
        "sha256": sha256(Path(probe_path).read_bytes()).hexdigest(),
        "patches": entries,
    }


def check_accounting(
    stage_results: dict[int, StageResult],
    splits: tuple[str, ...],
    caches: dict[str, EvalSplit],
) -> list[str]:
    """Return the failures of the run's own audit (empty when it closes)."""
    failures: list[str] = []
    first = min(stage_results)
    for stage, result in sorted(stage_results.items()):
        for split in splits:
            summary = result.splits[split]
            accounted = summary.evaluated_patches + sum(summary.exclusions.values())
            if accounted != summary.requested_patches:
                failures.append(
                    f"stage {stage} {split}: accounted {accounted} != "
                    f"requested {summary.requested_patches}"
                )
            if summary.evaluated_patches != len(caches[split].patch_ids):
                failures.append(f"stage {stage} {split}: evaluated patches != cached patches")
            if summary.valid_cells != int(caches[split].mask_100m.sum()):
                failures.append(f"stage {stage} {split}: valid cells differ from the cached mask")
            if summary.valid_cells <= 0:
                failures.append(f"stage {stage} {split}: no valid cell evaluated")
            ids = [r.patch_id for r in result.patches if r.split == split]
            reference = [r.patch_id for r in stage_results[first].patches if r.split == split]
            if ids != reference:
                failures.append(
                    f"stage {stage} {split}: scored patch IDs differ from stage {first}"
                )
    return failures


_RUNNERS = {"naive": ("baseline", run_naive), "forest": ("random_forest", run_forest)}


def main(argv: list[str] | None = None) -> int:
    """``blst-baseline naive|forest <config> [overrides]``."""
    parser = argparse.ArgumentParser(prog="blst-baseline", description=__doc__.split("\n\n")[0])
    parser.add_argument("arm", choices=sorted(_RUNNERS), help="naive or forest")
    parser.add_argument("config_name", help="name of a file in configs/modeling")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides such as output_root=...")
    args = parser.parse_args(argv)

    cfg = compose_config("modeling", args.config_name, args.overrides)
    pipeline, runner = _RUNNERS[args.arm]
    # Guard before the session opens (or creates) the output path.
    check_v6_chain(cfg)
    resolve_splits(cfg, ("train", "validation") if args.arm == "naive" else ("validation",))
    run_id = uuid4().hex[:8]
    level = getattr(logging, str(cfg.get("logging_level", "INFO")).upper(), logging.INFO)
    with RunLogSession(str(cfg.output_root), pipeline=pipeline, run_id=run_id, level=level):
        return runner(cfg, run_id=run_id)


if __name__ == "__main__":
    raise SystemExit(main())
