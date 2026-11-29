"""Synthetic end-to-end run on a CPU: data stages -> train -> evaluate -> product.

Everything is generated here, offline and tiny: two training scenes (2018, 2019), three
validation scenes (2024) and no test scene, each a 22-channel v6 feature stack on a 320 x 320 px
canonical EPSG:25833 grid at 10 m with a 32 x 32 cell Landsat-like target at 100 m. The 2025
test split is never built, read or scored.

Stages that run the real code on the synthetic files:

- feature contract: ``data.features.validate`` metadata and pixel checks (band count, dtype, CRS,
  canonical grid, channel order, value ranges, mask semantics);
- training eligibility: ``compute_eligibility`` (target validity and full 10 m support);
- scaler fit: ``fit_scaler`` on the train-eligible cells, then ``load_scaler`` with its policy hash;
- patch index admission: ``build_patch_index`` (split-aware admission thresholds), published
  with ``publish_patch_index`` and read back by ``load_patch_refs`` (marker, manifest checks);
- reader, scaler application, prior blocks and job-local patch cache: ``RealPatchDataModule``
  built by ``build_real_datamodule``;
- training: ``run_real_training`` (the path ``blst-train`` takes) on the composed
  ``v6_l4_locked`` config, three seeds, two epochs, fp32 on CPU;
- evaluation: the per-patch validation export written by the run, a naive-prior reference export,
  and ``compare_arms`` (paired scene bootstrap, small B);
- product: ``load_rescore_task`` (strict checkpoint load against the locked hyper-parameters) and
  ``run_scene`` with the block1000 prior, masked output and 160 px tiles, to a GeoTIFF.

Stubbed, and why:

- the published-release layer (completion markers, policy hashes of ``training/v3``, the
  ledger parquet, the manifest and the 100 m eligibility COG writer): the real publishers address
  cloud storage and the pinned bucket release, so the files are written directly in the same
  layout; ``_verify_source_release`` is bypassed because it pins the cloud release hash;
- ``resolve_run_identity``/``enforce_run_lock``/``persist_run_identity``: they need git state and
  the container environment;
- ``resolve_run_ssim_data_range``: the committed SSIM artifact is bound to the real patch index
  fingerprints, so the run uses the committed value without that check;
- the acquisition, ARD, static, dynamic and feature-composition stages (STAC, CDS, Earthdata,
  bucket reads): the 22-channel stacks and Landsat targets are drawn directly, in range;
- the locked width: ``model.base_width`` is 4 instead of 32 and the precision is 32-true, because
  AMP 16-mixed is GPU only. Depth 4, masked L1, residual prior, AdamW and the cosine schedule
  with warmup are the locked values.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from odc.geo.geobox import GeoBox
from omegaconf import DictConfig, OmegaConf
from rasterio.transform import Affine

from blst import train as train_module
from blst.data.features.contracts import FEATURE_SCHEMA_VERSION_V6, feature_schema
from blst.data.features.paths import feature_cog, feature_mask_cog
from blst.data.features.validate import _check_metadata, _check_pixels
from blst.data.inventory import ResolvedScene
from blst.data.training import patch_index as patch_index_module
from blst.data.training.contracts import (
    CANON_GRID_ORIGIN_X,
    CANON_GRID_ORIGIN_Y,
    expected_training_policy_hash,
    split_for_year,
)
from blst.data.training.eligibility import compute_eligibility
from blst.data.training.paths import (
    eligibility_cog,
    manifest_parquet,
    patch_index_completion,
    release_completion,
    scaler_json,
)
from blst.data.training.patch_index import (
    MIN_ELIGIBLE_CELLS,
    build_patch_index,
    publish_patch_index,
)
from blst.data.training.report import SceneTrainingResult
from blst.data.training.scaler import fit_scaler
from blst.evaluate.bootstrap import compare_arms, load_patch_exports
from blst.model.channels import selection_from_config
from blst.model.contracts import REAL_PATCH_CELLS, REAL_PATCH_PX
from blst.model.evaluation_exports import (
    EvaluationIdentity,
    patch_export_filename,
    score_batch_patches,
    write_patch_export,
)
from blst.model.guards import guard_modeling_config
from blst.model.metrics import pool_10m_to_100m
from blst.model.patches import (
    RealSourceConfig,
    assert_scaler_matches_config,
    load_patch_refs,
    load_scaler,
    patch_index_fingerprints,
)
from blst.model.ssim_range import load_ssim_data_range
from blst.model.task import RealLSTTask, reconstruct_prior_kelvin
from blst.product.inference import (
    PRIOR_BLOCK1000,
    InferenceProvenance,
    run_scene,
    scene_product_paths,
)
from blst.product.runtime import compose_inference_config, load_rescore_task
from blst.train import build_real_datamodule, run_real_training
from blst.util import sha256_file

pytestmark = pytest.mark.e2e

CELLS = 32  # 100 m cells per scene side
PX = CELLS * 10  # 10 m pixels per scene side
SEEDS = (0, 1, 2)
MAX_EPOCHS = 2
BASE_WIDTH = 4
TRAIN_SCENES = {
    "LC08_L2SP_193023_20180714_20200831_02_T1": 2018,
    "LC08_L2SP_193023_20190716_20200830_02_T1": 2019,
}
VALIDATION_SCENES = {
    "LC09_L2SP_193023_20240712_20240713_02_T1": 2024,
    "LC09_L2SP_193023_20240728_20240729_02_T1": 2024,
    "LC08_L2SP_193023_20240805_20240814_02_T1": 2024,
}
SCENES = {**TRAIN_SCENES, **VALIDATION_SCENES}
# One 16 x 16 patch (row block, column block) per validation scene is made too gappy to admit.
SPOILED_PATCH = {"LC08_L2SP_193023_20240805_20240814_02_T1": (1, 1)}


def _transform(res: float) -> Affine:
    return Affine(res, 0.0, CANON_GRID_ORIGIN_X, 0.0, -res, CANON_GRID_ORIGIN_Y)


def _write_tif(path: Path, array: np.ndarray, res: float, dtype: str, descriptions=None) -> None:
    array = array if array.ndim == 3 else array[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[1],
        width=array.shape[2],
        count=array.shape[0],
        dtype=dtype,
        crs="EPSG:25833",
        transform=_transform(res),
    ) as dst:
        dst.write(array.astype(dtype))
        if descriptions:
            dst.descriptions = tuple(descriptions)


# Plausible interior of each channel's contract range (the contract range itself is the bound).
_PLAUSIBLE = {
    "building_height_mean": (0.0, 30.0),
    "vegetation_height_mean": (0.0, 25.0),
    "imperviousness": (0.0, 100.0),
    "t2m_scene": (285.0, 300.0),
    "ssrd_scene": (100.0, 800.0),
    "wind_speed_10m_scene": (0.0, 8.0),
    "tp_0_72h": (0.0, 20.0),
}


def _feature_stack(rng: np.random.Generator, target_100m: np.ndarray, valid_10m: np.ndarray):
    """22 channels in contract range; ``valid_10m == 0`` pixels are NaN in every channel."""
    schema = feature_schema(FEATURE_SCHEMA_VERSION_V6)
    # A block-wise field tied to the 100 m target gives the model something to learn from.
    field = np.repeat(np.repeat((target_100m - 300.0) / 10.0, 10, axis=0), 10, axis=1)
    bands = np.empty((schema.n_channels, PX, PX), dtype=np.float32)
    for i, channel in enumerate(schema.channels):
        lo, hi = channel.valid_range
        if channel.family == "shadow":
            band = (rng.random((PX, PX)) < 0.3).astype(np.float32)
        else:
            lo, hi = _PLAUSIBLE.get(channel.name, (max(lo, -1.0 if lo < 0 else lo), min(hi, 1.0)))
            lo, hi = lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)
            noise = rng.random((PX, PX))
            smooth = 0.5 + 0.1 * np.clip(field, -2.0, 2.0)
            band = lo + (hi - lo) * np.clip(0.6 * smooth + 0.4 * noise, 0.0, 1.0)
        bands[i] = band
    bands[:, valid_10m == 0] = np.nan
    return bands


@dataclass
class World:
    root: Path
    features_root: str
    ard_root: str
    training_root: str
    patch_index_root: str
    scaler_payload: dict
    validation_report: dict
    index_rows: list[dict]
    eligible_cells: dict[str, int]


def _build_world(root: Path) -> World:
    rng = np.random.default_rng(20261129)
    features_root = root / "features" / "v6"
    ard_root = root / "ard"
    training_root = root / "training" / "v3"
    patch_index_root = root / "training" / "patch-index" / "v3"
    schema = feature_schema(FEATURE_SCHEMA_VERSION_V6)
    analysis_10 = GeoBox((PX, PX), _transform(10.0), "EPSG:25833")

    ledger_rows: list[dict] = []
    manifest_rows: list[dict] = []
    results: list[SceneTrainingResult] = []
    eligible_cells: dict[str, int] = {}
    feature_report: dict[str, dict] = {}
    for scene_id, year in SCENES.items():
        split = split_for_year(year)
        assert split in ("train", "validation")  # no test scene exists in the synthetic world
        # --- Landsat-like 100 m target and QA flag -------------------------------------
        base = 300.0 + 6.0 * np.sin(np.linspace(0.0, 3.0, CELLS))[:, None]
        st = (base + 2.0 * rng.standard_normal((CELLS, CELLS))).astype(np.float32)
        flag = np.zeros((CELLS, CELLS), dtype=np.uint8)
        flag[rng.random((CELLS, CELLS)) < 0.004] = 1  # a few clouded cells
        spoiled = SPOILED_PATCH.get(scene_id)
        if spoiled is not None:
            r0, c0 = spoiled[0] * REAL_PATCH_CELLS, spoiled[1] * REAL_PATCH_CELLS
            flag[r0 : r0 + 5, c0 : c0 + 6] = 1  # 30 cells -> below the strict threshold
        # --- feature_valid mask and stack ----------------------------------------------
        valid_10m = np.ones((PX, PX), dtype=np.uint8)
        valid_10m[rng.random((PX, PX)) < 0.0002] = 0  # scattered holes break a few cells' support
        stack = _feature_stack(rng, st, valid_10m)
        _write_tif(Path(feature_cog(str(features_root), scene_id)), stack, 10.0, "float32",
                   schema.names)  # fmt: skip
        _write_tif(Path(feature_mask_cog(str(features_root), scene_id)), valid_10m, 10.0, "uint8")
        cog = ard_root / "landsat" / f"{scene_id}_lst.tif"
        flg = ard_root / "landsat" / f"{scene_id}_flag.tif"
        _write_tif(cog, st, 100.0, "float32")
        _write_tif(flg, flag, 100.0, "uint8")
        ledger_rows.append(
            {
                "source": "landsat-c2-l2",
                "scene_id": scene_id,
                "status": "done",
                "path_cog": str(cog),
                "path_flag": str(flg),
            }
        )

        # --- feature contract checks (real validator functions) -----------------------
        errors: list[str] = []
        checked = _check_metadata(
            feature_cog(str(features_root), scene_id),
            feature_mask_cog(str(features_root), scene_id),
            errors,
        )
        assert checked is not None
        stats: dict = {}
        _check_pixels(
            feature_cog(str(features_root), scene_id),
            feature_mask_cog(str(features_root), scene_id),
            np.ones((PX, PX), dtype=np.uint8),
            errors,
            stats,
            schema.channels,
        )
        assert errors == [], errors
        feature_report[scene_id] = stats

        # --- training eligibility (real) ------------------------------------------------
        scene = ResolvedScene(
            scene_id=scene_id,
            year=year,
            s2_scene_id=f"S2_{scene_id[-12:-4]}",
            geometry_id="synthetic",
            landsat_cog=str(cog),
            landsat_flag=str(flg),
            s2_cog="",
            s2_flag="",
            dynamic={},
            static_derived={},
            static_derived_meta={},
            static_sources={},
        )
        eligibility = compute_eligibility(
            scene=scene,
            analysis_10=analysis_10,
            mask_uri=feature_mask_cog(str(features_root), scene_id),
        )
        assert eligibility.errors == []
        assert eligibility.eligible.shape == (CELLS, CELLS)
        eligible_cells[scene_id] = eligibility.eligible_cells
        # Stub: the real publisher writes this COG with the release contract and a marker.
        _write_tif(
            Path(eligibility_cog(str(training_root), scene_id)),
            eligibility.eligible.astype(np.uint8),
            100.0,
            "uint8",
        )
        results.append(
            SceneTrainingResult(
                scene_id=scene_id,
                year=year,
                s2_scene_id=scene.s2_scene_id,
                split=split,
                status="done",
                sensor="landsat",
                eligible_cells=eligibility.eligible_cells,
                target_valid_cells=eligibility.target_valid_cells,
            )
        )
        manifest_rows.append(
            {
                "scene_id": scene_id,
                "year": year,
                "split": split,
                "status": "done",
                "exclusion_reason": "",
                "s2_scene_id": scene.s2_scene_id,
                "eligibility_mask": eligibility_cog(str(training_root), scene_id),
            }
        )

    # --- scaler fit on train-eligible pixels only (real), then the release layer (stub) --
    payload = fit_scaler(
        results,
        features_root=str(features_root),
        output_root=str(training_root),
        grid_10m=analysis_10,
        schema=schema,
    )
    train_scene_ids = {r.scene_id for r in results if r.split == "train"}
    assert train_scene_ids == set(TRAIN_SCENES)
    payload["v3_config_hash"] = "synthetic-v6-ledger-hash"
    payload["policy_hash"] = expected_training_policy_hash(payload)
    training_root.mkdir(parents=True, exist_ok=True)
    Path(scaler_json(str(training_root))).write_text(json.dumps(payload, indent=2))
    Path(release_completion(str(training_root))).write_text(
        json.dumps({"policy_hash": payload["policy_hash"]})
    )
    pq.write_table(pa.Table.from_pylist(manifest_rows), manifest_parquet(str(training_root)))
    ard_root.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(ledger_rows), str(ard_root / "ledger.parquet"))
    return World(
        root=root,
        features_root=str(features_root),
        ard_root=str(ard_root),
        training_root=str(training_root),
        patch_index_root=str(patch_index_root),
        scaler_payload=payload,
        validation_report=feature_report,
        index_rows=[],
        eligible_cells=eligible_cells,
    )


def _publish_patch_index(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real admission and publication; only the pinned-release hash check is bypassed."""
    monkeypatch.setattr(
        patch_index_module,
        "_verify_source_release",
        lambda _root: str(world.scaler_payload["policy_hash"]),
    )
    build = build_patch_index(source_root=world.training_root)
    publish_patch_index(build, output_root=world.patch_index_root, run_id="synthetic")
    world.index_rows = build.rows


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    built = _build_world(tmp_path_factory.mktemp("synthetic-world"))
    with pytest.MonkeyPatch.context() as patch:
        _publish_patch_index(built, patch)
    return built


# ----------------------------------------------------------------------- data stages


def test_data_stages_admit_the_expected_patches(world: World) -> None:
    rows = world.index_rows
    assert rows, "no patch admitted"
    assert {r["split"] for r in rows} == {"train", "validation"}
    assert {int(r["year"]) for r in rows} <= {2018, 2019, 2024}
    # Admission thresholds: strict 244/256 for validation; train default is the same fraction.
    assert min(int(r["n_eligible"]) for r in rows) >= MIN_ELIGIBLE_CELLS
    # The spoiled validation patch is not in the index; the intact patches of that scene are.
    spoiled_scene = next(iter(SPOILED_PATCH))
    spoiled_anchor = (REAL_PATCH_CELLS, REAL_PATCH_CELLS)
    scene_rows = [r for r in rows if r["scene_id"] == spoiled_scene]
    assert scene_rows
    assert spoiled_anchor not in {(int(r["row"]), int(r["col"])) for r in scene_rows}
    # A scaler fit on the train scenes only, with the 22-channel roster and a finite z-score.
    channels = world.scaler_payload["channels"]
    assert [c["channel_name"] for c in channels] == list(
        feature_schema(FEATURE_SCHEMA_VERSION_V6).names
    )
    for channel in channels:
        if channel["transform"] != "identity":
            assert np.isfinite(channel["mean"]) and channel["std"] > 0.0
    scaler = load_scaler(world.training_root)
    assert len(scaler.channels) == 22
    fingerprints = patch_index_fingerprints(world.patch_index_root)
    assert int(fingerprints["patches_total"]) == len(rows)
    refs = load_patch_refs(
        RealSourceConfig(
            world.patch_index_root, world.training_root, world.features_root, world.ard_root
        ),
        splits=("train", "validation"),
    )
    assert len(refs) == len(rows)
    assert not [r for r in refs if r.split == "test"]
    assert Path(patch_index_completion(world.patch_index_root)).is_file()


# ------------------------------------------------------------------ train and evaluate


def _cpu_config(world: World, seed: int, output_root: Path) -> DictConfig:
    """The locked v6 L4 profile, guarded as in a real run, then moved onto the CPU world."""
    cfg = compose_inference_config("v6_l4_locked", seed=seed)  # guards + contract invariants
    guard_modeling_config(cfg, "v6_l4_locked")
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(cfg, DictConfig)
    assert cfg.model.depth == 4 and cfg.contract.loss == "masked_l1"
    assert cfg.stage1_residual_prior is True and cfg.trainer.lr_schedule.name == "cosine"
    assert selection_from_config(cfg).n_active == 22
    cfg.model.base_width = BASE_WIDTH
    cfg.trainer.max_epochs = MAX_EPOCHS
    cfg.trainer.accelerator = "cpu"
    cfg.trainer.precision = "32-true"
    cfg.trainer.lr_schedule.warmup_epochs = 1  # cosine with warmup, shortened to two epochs
    cfg.data.batch_size = 2
    cfg.data.mode = "stream"
    cfg.data.cache_build_workers = 1
    cfg.data.cache_root = str(output_root.parent / "cache")
    cfg.data.cache_max_bytes = 1 << 30
    cfg.features_root = world.features_root
    cfg.ard_root = world.ard_root
    cfg.training_root = world.training_root
    cfg.patch_index_root = world.patch_index_root
    cfg.output_root = str(output_root)
    assert cfg.evaluate_test is False
    return cfg


@dataclass
class TrainedRun:
    cfg: DictConfig
    output_root: Path
    checkpoint: Path
    export: Path


@pytest.fixture(scope="module")
def trained(world: World, tmp_path_factory: pytest.TempPathFactory) -> dict[int, TrainedRun]:
    """Three seeds of the locked L4 profile through ``run_real_training`` on the CPU world."""
    base = tmp_path_factory.mktemp("synthetic-runs")
    identity = SimpleNamespace(to_payload=lambda: {"git_commit": "synthetic"})
    runs: dict[int, TrainedRun] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train_module, "resolve_run_identity", lambda *a, **k: identity)
        patch.setattr(train_module, "enforce_run_lock", lambda cfg, ident: None)
        patch.setattr(train_module, "persist_run_identity", lambda root, ident: None)
        patch.setattr(
            train_module,
            "resolve_run_ssim_data_range",
            lambda cfg, *, expected_fingerprints: load_ssim_data_range(),
        )
        for seed in SEEDS:
            output_root = base / f"seed-{seed}" / "out"
            output_root.parent.mkdir(parents=True)
            cfg = _cpu_config(world, seed, output_root)
            result = run_real_training(cfg, run_id=f"synthetic-{seed}")
            assert result.run_ok
            runs[seed] = TrainedRun(
                cfg=cfg,
                output_root=output_root,
                checkpoint=Path(result.best_checkpoint),
                export=output_root / patch_export_filename("validation"),
            )
    return runs


def test_training_wrote_validation_artifacts_and_kept_test_closed(
    world: World, trained: dict[int, TrainedRun]
) -> None:
    n_validation = sum(1 for r in world.index_rows if r["split"] == "validation")
    for seed, run in trained.items():
        summary = json.loads((run.output_root / "full_summary.json").read_text())
        assert summary["evaluate_test"] is False
        assert summary["test"] == {"skipped": True}
        assert summary["epochs_completed"] == MAX_EPOCHS
        assert summary["residual_prior"] is True
        assert np.isfinite(summary["best_metric"]) and summary["best_metric"] > 0.0
        assert abs(summary["reload_recomputed"] - summary["best_metric"]) < 1e-3 * max(
            1.0, summary["best_metric"]
        )
        assert np.isfinite(summary["residual_identity_mae_k"])
        assert summary["lr_schedule"]["name"] == "cosine"
        scope = json.loads((run.output_root / "data_scope.json").read_text())
        assert set(scope["patches_per_split"]) == {"train", "validation"}  # no test split
        assert scope["patches_per_split"]["validation"] == n_validation
        table = pq.read_table(run.export)
        assert table.num_rows == n_validation
        assert set(table.column("split").to_pylist()) == {"validation"}
        assert set(table.column("seed").to_pylist()) == {seed}
        assert set(table.column("arm").to_pylist()) == {"L4"}
        assert not list(run.output_root.rglob("*test*patches*"))
        # The checkpoint reloads strictly with the locked hyper-parameters (width aside).
        task = RealLSTTask.load_from_checkpoint(str(run.checkpoint), map_location="cpu")
        assert task.n_active_channels == 22 and task.residual_prior is True
        assert task.hparams["loss_name"] == "masked_l1"
        assert task.hparams["depth"] == 4


def _naive_export(world: World, run: TrainedRun, path: Path) -> Path:
    """Reference arm: the pooled 1000 m prior with a zero correction (``naive_prior_expand``)."""
    module = build_real_datamodule(run.cfg, cache_root=None, cache_max_bytes=0)
    module.setup()
    ssim_range = load_ssim_data_range()
    rows: list[dict[str, object]] = []
    for batch in module.val_dataloader():
        pooled = pool_10m_to_100m(
            reconstruct_prior_kelvin(batch.lst_prior), "arithmetic", batch.mask_100m
        )
        rows.extend(
            score_batch_patches(
                pooled, batch.target_100m, batch.mask_100m, batch.metadata,
                data_range_k=ssim_range.data_range_k,
            )
        )  # fmt: skip
    return write_patch_export(
        rows,
        path,
        identity=EvaluationIdentity("naive_prior_expand", 0, "naive-synthetic", None),
        split="validation",
        ssim_range=ssim_range,
    )


def test_evaluate_scene_bootstrap_on_the_validation_exports(
    world: World, trained: dict[int, TrainedRun], tmp_path: Path
) -> None:
    naive = _naive_export(world, trained[0], tmp_path / "naive_validation_patches.parquet")
    arm_l4 = load_patch_exports([trained[s].export for s in SEEDS], split="validation")
    arm_naive = load_patch_exports([naive], split="validation")
    result = compare_arms(arm_l4, arm_naive, metric="mae_100m", n_bootstrap=200, rng_seed=0)
    payload = pa.Table.to_pydict(arm_l4)
    n_scenes = len(set(payload["scene_id"]))
    assert n_scenes == len(VALIDATION_SCENES)
    assert not set(payload["scene_id"]) & set(TRAIN_SCENES)
    assert len(result.scenes) == n_scenes and not result.dropped_scenes
    assert result.split == "validation"
    assert np.isfinite([result.point_estimate, result.ci_low, result.ci_high]).all()
    assert result.ci_low <= result.point_estimate <= result.ci_high
    # Only validation exports can be loaded: the loader refuses any other split.
    with pytest.raises(Exception, match="validation"):
        load_patch_exports([trained[0].export], split="test")


# --------------------------------------------------------------------------- product


def test_product_block1000_masked_160px_tiles_to_geotiff(
    world: World, trained: dict[int, TrainedRun], tmp_path: Path
) -> None:
    run = trained[0]
    cfg = run.cfg
    scene_id = next(iter(VALIDATION_SCENES))
    scaler = load_scaler(world.training_root)
    assert_scaler_matches_config(cfg, scaler)
    selection = selection_from_config(cfg)
    ssim_range = load_ssim_data_range()
    # Strict load, with the hyper-parameter comparison against the (CPU-sized) config.
    from blst.product.runtime import ssim_range_for_checkpoint

    ssim_range = ssim_range_for_checkpoint(run.checkpoint, ssim_range)
    task = load_rescore_task(run.checkpoint, cfg, ssim_range)
    provenance = InferenceProvenance(
        checkpoint_uri=str(run.checkpoint),
        checkpoint_sha256=sha256_file(str(run.checkpoint)),
        config_name="v6_l4_locked",
        arm="L4",
        seed=0,
        code_commit="synthetic",
        scaler_sha256=sha256_file(f"{world.training_root}/scaler.json"),
    )
    out_dir = str(tmp_path / "product")
    payload = run_scene(
        task,
        scene_id=scene_id,
        features_uri=feature_cog(world.features_root, scene_id),
        feature_valid_uri=feature_mask_cog(world.features_root, scene_id),
        landsat_cog=str(Path(world.ard_root) / "landsat" / f"{scene_id}_lst.tif"),
        landsat_flag=str(Path(world.ard_root) / "landsat" / f"{scene_id}_flag.tif"),
        scaler=scaler,
        selection=selection,
        out_dir=out_dir,
        provenance=provenance,
        prior_mode=PRIOR_BLOCK1000,
        tile_px=REAL_PATCH_PX,
        stride_px=REAL_PATCH_PX,
        batch_size=int(cfg.data.batch_size),
        mask_native_invalid=True,
    )
    tif, sidecar = scene_product_paths(out_dir, scene_id)
    assert Path(sidecar).is_file()
    with rasterio.open(tif) as src:
        assert src.crs.to_string() == "EPSG:25833"
        assert (src.height, src.width) == (PX, PX)
        assert src.count == 1 and src.dtypes[0] == "float32"
        assert abs(src.transform.a) == 10.0 and abs(src.transform.e) == 10.0
        assert (src.transform.xoff, src.transform.yoff) == (
            CANON_GRID_ORIGIN_X,
            CANON_GRID_ORIGIN_Y,
        )
        lst = src.read(1)
    valid = np.isfinite(lst)
    assert valid.any()
    assert payload["output_valid_px"] == int(valid.sum())
    assert payload["prior_mode"] == PRIOR_BLOCK1000 and payload["mask_native_invalid"] is True
    assert payload["tile_px"] == 160 and payload["stride_px"] == 160
    assert 150.0 <= float(lst[valid].min()) and float(lst[valid].max()) <= 400.0  # LST range
    # Masked: no prediction on 10 m pixels whose native 100 m cell is invalid (cloud or flag).
    with rasterio.open(Path(world.ard_root) / "landsat" / f"{scene_id}_flag.tif") as src:
        flag = src.read(1)
    cloudy = np.repeat(np.repeat(flag != 0, 10, axis=0), 10, axis=1)
    assert cloudy.any() and not valid[cloudy].any()
    with rasterio.open(feature_mask_cog(world.features_root, scene_id)) as src:
        feature_valid = src.read(1)
    assert not valid[feature_valid == 0].any()
    # Evaluation never touched a test split anywhere in the runs.
    for run in trained.values():
        assert not (run.output_root / "eval_test_patches.parquet").exists()
