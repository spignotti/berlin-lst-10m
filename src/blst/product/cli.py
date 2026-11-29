"""``blst-product``: Berlin-wide 10 m inference, overpass mosaics and the reproduction check.

Subcommands
-----------
``scene``   run a locked v6 checkpoint on feature-stack scenes (``--mosaic`` also writes the
            per-overpass mosaics, as the final products were made).
``mosaic``  mean-mosaic existing scene products of one output directory per overpass.
``check``   compare scene inference on validation patches with a per-patch export; refuses
            every split other than validation.

The product form is the default: prior ``block1000``, output masked where the 100 m
Landsat cell is not native-valid, 160 px tiles with stride 160.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from blst.io import RunLogSession, ensure_gdal_gcs_auth, log_event
from blst.model.channels import selection_from_config
from blst.model.patches import (
    assert_scaler_matches_config,
    load_scaler,
    patch_index_fingerprints,
)
from blst.model.prebuilt_cache import running_code_commit
from blst.product.inference import (
    INFERENCE_CONFIGS,
    PRIOR_BLOCK1000,
    PRIOR_MODES,
    InferenceProvenance,
    feature_uris,
    resolve_scene_landsat,
    run_scene,
    scaler_sha256,
    scene_product_paths,
    scenes_with_done_features,
    seed_from_checkpoint_name,
)
from blst.product.mosaic import (
    acquisition_year,
    group_scenes_by_overpass,
    write_overpass_mosaic,
)
from blst.product.reproduction import run_reproduction
from blst.product.runtime import (
    compose_inference_config,
    load_rescore_task,
    require_device,
    resolve_checkpoint,
    ssim_range_for_checkpoint,
)
from blst.train import real_source_config, resolve_run_ssim_data_range

_logger = logging.getLogger(__name__)


def select_scene_ids(
    features_root: str,
    *,
    scenes: Sequence[str] | None,
    year: int | None,
) -> list[str]:
    """Return the scene ids to run. Exactly one of ``scenes`` or ``year`` is set.

    ``year`` keeps ledger rows whose ``feature_stack`` status is ``done`` and
    whose acquisition year matches. An unparseable id raises. An empty year
    raises.
    """
    if (scenes is None) == (year is None):
        raise ValueError("pass exactly one of scenes or year")
    if scenes is not None:
        if not scenes:
            raise ValueError("scenes is empty")
        if len(set(scenes)) != len(tuple(scenes)):
            raise ValueError("duplicate scene id in scenes")
        return [str(scene_id) for scene_id in scenes]
    matched = [
        scene_id
        for scene_id in scenes_with_done_features(features_root)
        if acquisition_year(scene_id) == year
    ]
    if not matched:
        raise RuntimeError(f"no done feature_stack scene for year {year} under {features_root}")
    return matched


def _mosaic_all(scene_ids: Sequence[str], out_dir: str) -> None:
    for members in group_scenes_by_overpass(scene_ids).values():
        member_tifs = [scene_product_paths(out_dir, scene_id)[0] for scene_id in members]
        tif_path, json_path = write_overpass_mosaic(member_tifs, out_dir)
        print(tif_path)
        print(json_path)


def _run_scenes(args: argparse.Namespace) -> int:
    if (args.scenes is None) == (args.year is None):
        raise SystemExit("pass exactly one of --scenes or --year")
    device = require_device(args.device)
    seed = seed_from_checkpoint_name(args.checkpoint)
    cfg = compose_inference_config(args.config_name, seed=seed)
    features_root = args.features_root or str(cfg.features_root)
    ard_root = args.ard_root or str(cfg.ard_root)
    scene_ids = select_scene_ids(features_root, scenes=args.scenes, year=args.year)
    ensure_gdal_gcs_auth()
    source = real_source_config(cfg)
    scaler = load_scaler(source.training_root)
    assert_scaler_matches_config(cfg, scaler)
    selection = selection_from_config(cfg)
    checkpoint_path, checkpoint_sha = resolve_checkpoint(
        args.checkpoint, Path(args.out) / "_checkpoints"
    )
    fingerprints = patch_index_fingerprints(source.patch_index_root)
    ssim_range = resolve_run_ssim_data_range(cfg, expected_fingerprints=fingerprints)
    ssim_range = ssim_range_for_checkpoint(checkpoint_path, ssim_range)
    task = load_rescore_task(checkpoint_path, cfg, ssim_range)
    provenance = InferenceProvenance(
        checkpoint_uri=args.checkpoint,
        checkpoint_sha256=checkpoint_sha,
        config_name=args.config_name,
        arm=str(cfg.ablation_arm),
        seed=seed,
        code_commit=running_code_commit() or "unknown",
        scaler_sha256=scaler_sha256(source.training_root),
    )
    bbox = None if args.bbox is None else (args.bbox[0], args.bbox[1], args.bbox[2], args.bbox[3])
    written: list[str] = []
    with RunLogSession(args.out, pipeline="berlin-inference", run_id=uuid4().hex[:8]):
        log_event(
            _logger,
            logging.INFO,
            "berlin_inference_start",
            config_name=args.config_name,
            arm=provenance.arm,
            seed=seed,
            prior_mode=args.prior_mode,
            scenes=scene_ids,
            device=str(device),
        )
        for scene_id in scene_ids:
            features_uri, feature_valid_uri = feature_uris(features_root, scene_id)
            landsat_cog, landsat_flag = resolve_scene_landsat(ard_root, scene_id)
            run_scene(
                task,
                scene_id=scene_id,
                features_uri=features_uri,
                feature_valid_uri=feature_valid_uri,
                landsat_cog=landsat_cog,
                landsat_flag=landsat_flag,
                scaler=scaler,
                selection=selection,
                out_dir=args.out,
                provenance=provenance,
                prior_mode=args.prior_mode,
                bbox=bbox,
                device=device,
                batch_size=int(cfg.data.batch_size),
                mask_native_invalid=args.mask_native_invalid,
            )
            tif_path, _json_path = scene_product_paths(args.out, scene_id)
            written.append(tif_path)
            print(tif_path)
        if args.mosaic:
            _mosaic_all(scene_ids, args.out)
        log_event(
            _logger,
            logging.INFO,
            "berlin_inference_done",
            scenes=len(scene_ids),
            products=len(written),
        )
    return 0


def _run_mosaic(args: argparse.Namespace) -> int:
    scene_ids = args.scenes
    if scene_ids is None:
        suffix = ".lst10m.tif"
        found = sorted(Path(args.out).glob(f"*/*{suffix}"))
        scene_ids = [path.name[: -len(suffix)] for path in found]
        if args.year is not None:
            scene_ids = [s for s in scene_ids if acquisition_year(s) == args.year]
    if not scene_ids:
        raise SystemExit(f"no scene products found under {args.out}")
    _mosaic_all(scene_ids, args.out)
    return 0


def _run_check(args: argparse.Namespace) -> int:
    return run_reproduction(
        checkpoint=args.checkpoint,
        config_name=args.config_name,
        patch_ids=args.patch_ids,
        export=args.export,
        out=args.out,
        device=args.device,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blst-product",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scene = sub.add_parser("scene", help="run inference on feature-stack scenes")
    scene.add_argument("--checkpoint", required=True, help="local path or gs:// best.ckpt")
    scene.add_argument("--config-name", required=True, choices=INFERENCE_CONFIGS)
    scene.add_argument("--scenes", nargs="+", help="Landsat scene ids")
    scene.add_argument("--year", type=int, help="acquisition year of done feature scenes")
    scene.add_argument("--features-root", help="default: the locked config's features root")
    scene.add_argument("--ard-root", help="default: the locked config's ARD root")
    scene.add_argument("--prior-mode", choices=PRIOR_MODES, default=PRIOR_BLOCK1000)
    scene.add_argument("--bbox", nargs=4, type=int, metavar=("COL0", "ROW0", "WIDTH", "HEIGHT"))
    scene.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    scene.add_argument("--out", required=True)
    scene.add_argument("--mosaic", action="store_true", help="also write per-overpass mosaics")
    scene.add_argument(
        "--mask-native-invalid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="NaN wherever the 100 m Landsat cell is not native-valid (the product form)",
    )
    scene.set_defaults(func=_run_scenes)

    mosaic = sub.add_parser("mosaic", help="mean-mosaic scene products per overpass")
    mosaic.add_argument("--out", required=True, help="directory holding <scene>/<scene>.lst10m.tif")
    mosaic.add_argument("--scenes", nargs="+", help="default: every product under --out")
    mosaic.add_argument("--year", type=int, help="only scenes acquired in this year")
    mosaic.set_defaults(func=_run_mosaic)

    check = sub.add_parser("check", help="reproduce a validation export (validation only)")
    check.add_argument("--checkpoint", required=True)
    check.add_argument("--config-name", required=True, choices=INFERENCE_CONFIGS)
    check.add_argument("--patch-ids", nargs="+", required=True)
    check.add_argument("--export", required=True, help="per-patch parquet")
    check.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    check.add_argument("--out", required=True)
    check.set_defaults(func=_run_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
