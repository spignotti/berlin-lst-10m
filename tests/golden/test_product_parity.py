"""The new product code computes what the old inference and mosaic code computed.

``data/product_synthetic.npz`` comes from the OLD code (``legacy/make_product_golden.py``, run
under the old working repository's environment) on the deterministic inputs of
``product_inputs.py``: two scenes of one overpass, a 100 m Landsat-like array with invalid
cells, a seeded noise-parameter U-Net. Here the NEW code runs the same inputs: the 100 m prior
(block1000 and native100), the tile plan, scene inference in the product form (block1000,
masked where the Landsat cell is not native-valid, 160 px tiles, stride 160) and the overpass
mosaic.

Tolerance: ``TOLERANCE_K`` (1e-5 K) on every Kelvin value; counts, NaN patterns and tile plans
must match exactly. Both sides are float32 CPU forward passes of identical code, so the
difference is expected to be 0 on the machine that wrote the fixture; the margin only absorbs a
different BLAS build.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from affine import Affine
from odc.geo.geobox import GeoBox

from blst.model.channels import ActiveChannelSelection
from blst.model.patches import ScalerChannel, ScalerSpec
from blst.model.task import RealLSTTask
from blst.product.inference import (
    InferenceProvenance,
    build_prior_10m,
    plan_tiles,
    run_scene,
    scene_product_paths,
)
from blst.product.mosaic import write_overpass_mosaic

HERE = Path(__file__).resolve().parent
TOLERANCE_K = 1e-5

_spec = importlib.util.spec_from_file_location("product_inputs", HERE / "product_inputs.py")
assert _spec is not None and _spec.loader is not None
inp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inp)

REPORT_KEYS = (
    "output_valid_px", "feature_valid_px", "prior_valid_px", "value_min_k", "value_max_k",
    "mean_abs_output_minus_prior_10m", "native_100m", "prior_100m",
)  # fmt: skip


@pytest.fixture(scope="module")
def golden():
    return np.load(HERE / "data" / "product_synthetic.npz")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run the new code once on the synthetic inputs; return everything the tests compare."""
    root = tmp_path_factory.mktemp("product")
    paths = inp.write_inputs(root)
    st, flag, transform_100 = inp.read_landsat(root)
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
    out_dir = root / "products"
    common = dict(
        tile_px=inp.TILE_PX, stride_px=inp.STRIDE_PX, device="cpu", batch_size=2,
        scaler=scaler, selection=selection, provenance=provenance,
    )  # fmt: skip

    def scene(scene_id, bbox, *, mode="block1000", mask=True, out=out_dir):
        p = paths[scene_id]
        return run_scene(
            task, scene_id=scene_id, features_uri=p["features"],
            feature_valid_uri=p["feature_valid"], landsat_cog=p["landsat_cog"],
            landsat_flag=p["landsat_flag"], prior_mode=mode, mask_native_invalid=mask,
            bbox=bbox, out_dir=str(out), **common,
        )  # fmt: skip

    reports = {
        inp.SCENE_A: scene(inp.SCENE_A, inp.BBOX_A),
        inp.SCENE_B: scene(inp.SCENE_B, inp.BBOX_B),
    }
    variants = {
        "block_unmasked": scene(inp.SCENE_A, inp.BBOX_A, mask=False, out=root / "block_unmasked"),
        "native_unmasked": scene(
            inp.SCENE_A, inp.BBOX_A, mode="native100", mask=False, out=root / "native_unmasked"
        ),
    }
    with rasterio.open(scene_product_paths(str(out_dir), inp.SCENE_A)[0]) as src:
        pred_a = src.read(1)
    tif, json_path = write_overpass_mosaic(
        [scene_product_paths(str(out_dir), s)[0] for s in (inp.SCENE_A, inp.SCENE_B)],
        str(out_dir),
    )
    with rasterio.open(tif) as src:
        mosaic, mosaic_transform = src.read(1), src.transform
    grid = GeoBox(
        (inp.BBOX_A[3], inp.BBOX_A[2]),
        Affine(10.0, 0.0, inp.ORIGIN_X, 0.0, -10.0, inp.ORIGIN_Y),
        "EPSG:25833",
    )
    return {
        "prior_block1000": build_prior_10m(st, flag, transform_100, grid, "block1000"),
        "prior_native100": build_prior_10m(st, flag, transform_100, grid, "native100"),
        "pred_a": pred_a,
        "mosaic": mosaic,
        "mosaic_transform": np.asarray(mosaic_transform)[:6],
        "reports": reports,
        "variants": variants,
        "qa": json.loads(Path(json_path).read_text()),
    }


def _assert_close(got: np.ndarray, want: np.ndarray, label: str) -> None:
    assert got.shape == want.shape, label
    assert np.array_equal(np.isfinite(got), np.isfinite(want)), f"{label}: NaN pattern differs"
    finite = np.isfinite(want)
    diff = float(np.abs(got[finite] - want[finite]).max()) if finite.any() else 0.0
    assert diff <= TOLERANCE_K, f"{label}: max abs diff {diff} K"


def _close_json(got: object, want: object, label: str) -> None:
    if isinstance(want, dict):
        assert isinstance(got, dict) and set(got) == set(want), label
        for key in want:
            _close_json(got[key], want[key], f"{label}.{key}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), label
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            _close_json(g, w, f"{label}[{i}]")
    elif isinstance(want, float):
        assert got is not None and abs(got - want) <= TOLERANCE_K, f"{label}: {got} != {want}"
    else:
        assert got == want, f"{label}: {got!r} != {want!r}"


def test_tile_plans_match(golden) -> None:
    cases = golden["plan_cases"]
    expected = golden["plan_tiles"]
    counts = golden["plan_counts"]
    offset = 0
    for case, count in zip(cases, counts, strict=True):
        plan = plan_tiles(*[int(v) for v in case])
        got = np.asarray(
            [(t.row0, t.col0, t.out_row0, t.out_row1, t.out_col0, t.out_col1) for t in plan]
        )
        assert len(plan) == int(count), tuple(case)
        assert np.array_equal(got, expected[offset : offset + int(count)]), tuple(case)
        offset += int(count)
    assert offset == len(expected)


def test_priors_match(golden, run) -> None:
    _assert_close(run["prior_block1000"], golden["prior_block1000"], "prior block1000")
    _assert_close(run["prior_native100"], golden["prior_native100"], "prior native100")


def test_scene_product_matches(golden, run) -> None:
    _assert_close(run["pred_a"], golden["pred_a_masked"], "scene A masked product")
    assert int(np.isfinite(run["pred_a"]).sum()) == run["reports"][inp.SCENE_A]["output_valid_px"]


def test_scene_reports_match(golden, run) -> None:
    want = json.loads(str(golden["reports_json"]))
    got_scenes = {s: {k: r[k] for k in REPORT_KEYS} for s, r in run["reports"].items()}
    got_variants = {s: {k: r[k] for k in REPORT_KEYS} for s, r in run["variants"].items()}
    _close_json(got_scenes, want["scenes"], "scenes")
    _close_json(got_variants, want["variants"], "variants")


def test_overpass_mosaic_matches(golden, run) -> None:
    _assert_close(run["mosaic"], golden["mosaic"], "overpass mosaic")
    assert np.array_equal(run["mosaic_transform"], golden["mosaic_transform"])
    _close_json(run["qa"], json.loads(str(golden["reports_json"]))["mosaic_qa"], "mosaic qa")
