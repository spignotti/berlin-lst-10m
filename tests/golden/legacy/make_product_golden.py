"""Write the product golden fixture with the OLD code (run under the old repository's venv).

The new ``blst.product`` code must compute what ``berlin_lst_downscaling.modeling.inference`` and
``.mosaic`` computed. This script builds small deterministic synthetic inputs
(``tests/golden/product_inputs.py``: two scenes of one overpass on the canonical 10 m lattice, a 100 m Landsat-like array with invalid cells, a seeded small U-Net), runs the old
tile planner, prior builder, scene inference (final product form: block1000 prior, native-invalid
masking, 160 px tiles with stride 160) and overpass mosaic, and stores the results in
``tests/golden/data/product_synthetic.npz`` for ``test_product_parity.py``.

Usage (needs the old repository, read only):

    BLST_LEGACY_REPO=<old repo> <old repo>/.venv/bin/python tests/golden/legacy/make_product_golden.py

Environment:
  BLST_LEGACY_REPO  checkout of the old working repository (required; nothing runs without it).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import torch

HERE = Path(__file__).resolve().parent


def _load_inputs():
    spec = importlib.util.spec_from_file_location(
        "product_inputs", HERE.parent / "product_inputs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    legacy = os.environ.get("BLST_LEGACY_REPO")
    if not legacy:
        print("BLST_LEGACY_REPO is not set; refusing to run (it names the old repository).")
        return 2
    sys.path.insert(0, str(Path(legacy).expanduser() / "src"))
    from affine import Affine
    from odc.geo.geobox import GeoBox

    from berlin_lst_downscaling.modeling.channels import ActiveChannelSelection
    from berlin_lst_downscaling.modeling.inference import (
        InferenceProvenance,
        build_prior_10m,
        plan_tiles,
        run_scene,
        scene_product_paths,
    )
    from berlin_lst_downscaling.modeling.mosaic import write_overpass_mosaic
    from berlin_lst_downscaling.modeling.patches import ScalerChannel, ScalerSpec
    from berlin_lst_downscaling.modeling.real_task import RealLSTTask

    inp = _load_inputs()
    scaler = ScalerSpec(
        channel_order=tuple(c[0] for c in inp.SCALER),
        channels=tuple(
            ScalerChannel(index=i + 1, name=n, transform=t, mean=m, std=s)
            for i, (n, t, m, s) in enumerate(inp.SCALER)
        ),
        policy_hash="synthetic",
    )
    selection = ActiveChannelSelection(
        names=tuple(inp.SCALER[i][0] for i in inp.SELECTED), indices=tuple(inp.SELECTED)
    )
    torch.manual_seed(inp.MODEL["init_seed"])
    task = RealLSTTask(
        n_active_channels=len(inp.SELECTED),
        base_width=inp.MODEL["base_width"],
        depth=inp.MODEL["depth"],
        residual_prior=True,
        ssim_data_range_k=30.0,
    ).eval()
    inp.randomize_parameters(task)
    provenance = InferenceProvenance(
        checkpoint_uri="synthetic",
        checkpoint_sha256="0" * 64,
        config_name="v6_l4_locked",
        arm="L4",
        seed=0,
        code_commit="synthetic",
        scaler_sha256="0" * 64,
    )

    out: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = inp.write_inputs(root)
        st, flag, transform_100 = inp.read_landsat(root)
        grid_a = GeoBox(
            (inp.BBOX_A[3], inp.BBOX_A[2]),
            Affine(10.0, 0.0, inp.ORIGIN_X, 0.0, -10.0, inp.ORIGIN_Y),
            "EPSG:25833",
        )
        out["prior_block1000"] = build_prior_10m(st, flag, transform_100, grid_a, "block1000")
        out["prior_native100"] = build_prior_10m(st, flag, transform_100, grid_a, "native100")

        cases = [(190, 170, 160, 160), (1000, 830, 160, 160), (300, 300, 80, 80),
                 (190, 170, 160, 80), (50, 50, 160, 160), (161, 480, 160, 160)]  # fmt: skip
        plans = [
            [(t.row0, t.col0, t.out_row0, t.out_row1, t.out_col0, t.out_col1)
             for t in plan_tiles(*case)]
            for case in cases
        ]  # fmt: skip
        out["plan_cases"] = np.asarray(cases, dtype=np.int64)
        out["plan_tiles"] = np.asarray([x for plan in plans for x in plan], dtype=np.int64)
        out["plan_counts"] = np.asarray([len(plan) for plan in plans], dtype=np.int64)

        product_dir = root / "products"
        common = dict(
            tile_px=inp.TILE_PX, stride_px=inp.STRIDE_PX, device="cpu", batch_size=2,
            scaler=scaler, selection=selection, out_dir=str(product_dir), provenance=provenance,
        )  # fmt: skip
        reports = {}
        for scene_id, bbox in ((inp.SCENE_A, inp.BBOX_A), (inp.SCENE_B, inp.BBOX_B)):
            p = paths[scene_id]
            payload = run_scene(
                task, scene_id=scene_id, features_uri=p["features"],
                feature_valid_uri=p["feature_valid"], landsat_cog=p["landsat_cog"],
                landsat_flag=p["landsat_flag"], prior_mode="block1000",
                mask_native_invalid=True, bbox=bbox, **common,
            )  # fmt: skip
            reports[scene_id] = payload
            with rasterio.open(scene_product_paths(str(product_dir), scene_id)[0]) as src:
                if scene_id == inp.SCENE_A:
                    out["pred_a_masked"] = src.read(1)
        # Variants on scene A that are summarised by counts only (keeps the fixture small).
        counts = {}
        for label, mode, mask in (("block_unmasked", "block1000", False),
                                  ("native_unmasked", "native100", False)):  # fmt: skip
            p = paths[inp.SCENE_A]
            payload = run_scene(
                task, scene_id=inp.SCENE_A, features_uri=p["features"],
                feature_valid_uri=p["feature_valid"], landsat_cog=p["landsat_cog"],
                landsat_flag=p["landsat_flag"], prior_mode=mode, mask_native_invalid=mask, bbox=inp.BBOX_A,
                **{**common, "out_dir": str(root / label)},
            )  # fmt: skip
            counts[label] = payload
        tif_a, _ = write_overpass_mosaic(
            [scene_product_paths(str(product_dir), s)[0] for s in (inp.SCENE_A, inp.SCENE_B)],
            str(product_dir),
        )
        with rasterio.open(tif_a) as src:
            out["mosaic"] = src.read(1)
            out["mosaic_transform"] = np.asarray(src.transform)[:6]
        qa = json.loads(next((product_dir / "overpass").glob("*.json")).read_text())
        keys = ("output_valid_px", "feature_valid_px", "prior_valid_px", "value_min_k",
                "value_max_k", "mean_abs_output_minus_prior_10m", "native_100m", "prior_100m")  # fmt: skip
        out["reports_json"] = np.asarray(
            json.dumps(
                {
                    "scenes": {s: {k: r[k] for k in keys} for s, r in reports.items()},
                    "variants": {k: {x: r[x] for x in keys} for k, r in counts.items()},
                    "mosaic_qa": qa,
                },
                sort_keys=True,
            )
        )
    target = HERE.parent / "data" / "product_synthetic.npz"
    target.parent.mkdir(exist_ok=True)
    np.savez_compressed(target, **out)
    print(f"wrote {target.name}: {target.stat().st_size} bytes")
    for k, v in out.items():
        print(k, getattr(v, "shape", None), getattr(v, "dtype", None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
