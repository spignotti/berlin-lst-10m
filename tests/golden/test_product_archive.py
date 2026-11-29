"""The new product pipeline reproduces archived products (validation 2024 and 2026 scenes).

These tests need local copies of archived run files and skip, naming what is missing, otherwise.

Archive root: ``$BLST_ARCHIVE`` (default ``~/vertex-runs``), holding
  inference/val-mirror/v6/<scene>/            feature stack + feature_valid of the 2024 validation scene
  inference/reproduction/l4-seed2/<scene>/    old 160 px window product + inference.json
  inference/val2024-fullscene-s160/l4/<scene>/  old full-scene product (masked, stride 160)
  final/checkpoints/<run>/best.ckpt           the final checkpoints
  final/products/block1000-masked/l4/2026/    the 2026 L4 products

Inputs that are NOT in the archive and must be downloaded once:
  BLST_SCALER_JSON    the training release's ``scaler.json`` (training root of the config).
  BLST_LANDSAT_DIR    a folder with ``<scene>.tif`` and ``<scene>.flag.tif`` of the 2024
                      validation scene (the Landsat ARD folder of that scene).
  BLST_FEATURES_2026  root of the 2026 inference feature stacks (``<scene>/<scene>.tif`` and
                      ``<scene>/<scene>.feature_valid.tif``).
  BLST_LANDSAT_2026_DIR  like BLST_LANDSAT_DIR, for the 2026 scene.
  BLST_FULLSCENE=1    also run the two full-scene recomputations (CPU, several minutes each).

Tolerance: ``PIXEL_TOLERANCE_K`` on pixel values (the old runs used the same code on CPU or
MPS), exact equality of valid-pixel counts and NaN patterns, ``MAE_TOLERANCE_K`` on the stored
native/prior 100 m MAE.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch

from blst.model.channels import selection_from_config
from blst.model.patches import assert_scaler_matches_config, load_scaler
from blst.product.inference import (
    InferenceProvenance,
    feature_uris,
    run_scene,
    scene_product_paths,
)
from blst.product.runtime import compose_inference_config
from blst.train import task_from_config

REPO = Path(__file__).resolve().parents[2]
PIXEL_TOLERANCE_K = 1e-3
MAE_TOLERANCE_K = 1e-4
CHECKPOINT = "v6m-070b33c-l4-seed2-ep40-cos"
SCENE_2024 = "LC09_L2SP_193023_20240629_02_T1"
SCENE_2026 = "LC09_L2SP_193023_20260502_02_T1"

pytestmark = pytest.mark.archive


def _archive() -> Path:
    return Path(os.environ.get("BLST_ARCHIVE", Path.home() / "vertex-runs")).expanduser()


def _env_path(name: str, what: str, *, is_file: bool = False) -> Path:
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"set {name} to {what}")
    path = Path(value).expanduser()
    if not (path.is_file() if is_file else path.is_dir()):
        pytest.skip(f"{name}={path} does not exist; it must be {what}")
    return path


def _need(path: Path, what: str) -> Path:
    if not path.exists():
        pytest.skip(f"archive file missing: {path} ({what}; set BLST_ARCHIVE)")
    return path


def _fullscene_enabled() -> None:
    if os.environ.get("BLST_FULLSCENE") != "1":
        pytest.skip("full-scene recomputation takes several minutes on CPU; set BLST_FULLSCENE=1")


def _prepare(scaler_json: Path):
    cfg = compose_inference_config("v6_l4_locked", seed=2)
    scaler_root = scaler_json.parent
    if scaler_json.name != "scaler.json":
        pytest.skip(f"BLST_SCALER_JSON must be the file named scaler.json, got {scaler_json.name}")
    scaler = load_scaler(str(scaler_root))
    assert_scaler_matches_config(cfg, scaler)
    selection = selection_from_config(cfg)
    ckpt_path = _need(_archive() / "final" / "checkpoints" / CHECKPOINT / "best.ckpt", "checkpoint")
    task = task_from_config(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    task.load_state_dict(ckpt["state_dict"], strict=True)
    task.eval()
    provenance = InferenceProvenance(
        checkpoint_uri="archive",
        checkpoint_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        config_name="v6_l4_locked",
        arm="L4",
        seed=2,
        code_commit="test",
        scaler_sha256="test",
    )
    return cfg, task, scaler, selection, provenance


def _recompute(
    *,
    scene: str,
    features_root: Path,
    landsat_dir: Path,
    scaler_json: Path,
    out_dir: Path,
    bbox: tuple[int, int, int, int] | None,
    mask: bool,
    stride_px: int,
) -> tuple[dict, np.ndarray]:
    cfg, task, scaler, selection, provenance = _prepare(scaler_json)
    features_uri, valid_uri = feature_uris(str(features_root), scene)
    payload = run_scene(
        task,
        scene_id=scene,
        features_uri=features_uri,
        feature_valid_uri=valid_uri,
        landsat_cog=str(landsat_dir / f"{scene}.tif"),
        landsat_flag=str(landsat_dir / f"{scene}.flag.tif"),
        scaler=scaler,
        selection=selection,
        out_dir=str(out_dir),
        provenance=provenance,
        prior_mode="block1000",
        bbox=bbox,
        tile_px=160,
        stride_px=stride_px,
        device="cpu",
        batch_size=int(cfg.data.batch_size),
        mask_native_invalid=mask,
    )
    with rasterio.open(scene_product_paths(str(out_dir), scene)[0]) as src:
        return payload, src.read(1)


def _compare(new: np.ndarray, stored_tif: Path, stored: dict, payload: dict) -> None:
    with rasterio.open(stored_tif) as src:
        old = src.read(1)
    assert new.shape == old.shape
    assert np.array_equal(np.isfinite(new), np.isfinite(old)), "NaN pattern differs"
    finite = np.isfinite(old)
    diff = float(np.abs(new[finite] - old[finite]).max()) if finite.any() else 0.0
    assert diff <= PIXEL_TOLERANCE_K, f"max abs pixel diff {diff} K"
    assert payload["output_valid_px"] == stored["output_valid_px"]
    for key in ("native_100m", "prior_100m"):
        assert payload[key]["count"] == stored[key]["count"], key
        assert abs(payload[key]["mae"] - stored[key]["mae"]) <= MAE_TOLERANCE_K, key


def test_validation_2024_window_reproduces_stored_product(tmp_path: Path) -> None:
    """The 160 px window of the reproduction check, block1000, unmasked, one tile."""
    scaler_json = _env_path("BLST_SCALER_JSON", "the training release's scaler.json", is_file=True)
    landsat = _env_path("BLST_LANDSAT_DIR", f"a folder with {SCENE_2024}.tif and .flag.tif")
    base = _archive() / "inference"
    features = _need(base / "val-mirror" / "v6" / SCENE_2024, "2024 validation feature stack")
    stored_dir = _need(base / "reproduction" / "l4-seed2" / SCENE_2024, "stored window product")
    stored = json.loads((stored_dir / f"{SCENE_2024}.inference.json").read_text())
    payload, new = _recompute(
        scene=SCENE_2024,
        features_root=features.parent,
        landsat_dir=landsat,
        scaler_json=scaler_json,
        out_dir=tmp_path,
        bbox=tuple(stored["bbox"]),
        mask=bool(stored.get("mask_native_invalid", False)),
        stride_px=160,
    )
    _compare(new, stored_dir / f"{SCENE_2024}.lst10m.tif", stored, payload)


def test_validation_2024_fullscene_reproduces_stored_product(tmp_path: Path) -> None:
    """The full scene, block1000, masked, stride 160 (the final product form)."""
    _fullscene_enabled()
    scaler_json = _env_path("BLST_SCALER_JSON", "the training release's scaler.json", is_file=True)
    landsat = _env_path("BLST_LANDSAT_DIR", f"a folder with {SCENE_2024}.tif and .flag.tif")
    base = _archive() / "inference"
    features = _need(base / "val-mirror" / "v6" / SCENE_2024, "2024 validation feature stack")
    stored_dir = _need(
        base / "val2024-fullscene-s160" / "l4" / SCENE_2024, "stored full-scene product"
    )
    stored = json.loads((stored_dir / f"{SCENE_2024}.inference.json").read_text())
    assert stored["mask_native_invalid"] is True and stored["stride_px"] == 160
    payload, new = _recompute(
        scene=SCENE_2024,
        features_root=features.parent,
        landsat_dir=landsat,
        scaler_json=scaler_json,
        out_dir=tmp_path,
        bbox=None,
        mask=True,
        stride_px=160,
    )
    _compare(new, stored_dir / f"{SCENE_2024}.lst10m.tif", stored, payload)


def _products_2026() -> dict[str, tuple[int, str]]:
    rows = (REPO / "provenance" / "products_2026.tsv").read_text().splitlines()[1:]
    out: dict[str, tuple[int, str]] = {}
    for row in rows:
        path, size, prefix = row.split("\t")
        out[path] = (int(size), prefix)
    return out


def _stored_2026_dir() -> Path:
    return _need(
        _archive() / "final" / "products" / "block1000-masked" / "l4" / "2026" / SCENE_2026,
        "stored 2026 scene product",
    )


def test_stored_2026_product_matches_provenance() -> None:
    """The archived 2026 scene product is the file the provenance list names."""
    stored_dir = _stored_2026_dir()
    tif = stored_dir / f"{SCENE_2026}.lst10m.tif"
    size, prefix = _products_2026()[f"./l4/2026/{SCENE_2026}/{SCENE_2026}.lst10m.tif"]
    assert tif.stat().st_size == size
    assert hashlib.sha256(tif.read_bytes()).hexdigest()[: len(prefix)] == prefix
    info = json.loads((stored_dir / f"{SCENE_2026}.inference.json").read_text())
    recorded = json.loads((REPO / "provenance" / "final_model.json").read_text())["checkpoints"]
    assert info["checkpoint_sha256"] == recorded[CHECKPOINT]["sha256_measured"]
    assert (info["prior_mode"], info["mask_native_invalid"]) == ("block1000", True)
    assert (info["tile_px"], info["stride_px"]) == (160, 160)


def test_2026_scene_reproduces_stored_product(tmp_path: Path) -> None:
    """Recompute the 2026 L4 scene from its inputs; compare with the stored raster and its hash."""
    _fullscene_enabled()
    scaler_json = _env_path("BLST_SCALER_JSON", "the training release's scaler.json", is_file=True)
    features = _env_path("BLST_FEATURES_2026", "the 2026 inference feature-stack root")
    landsat = _env_path("BLST_LANDSAT_2026_DIR", f"a folder with {SCENE_2026}.tif and .flag.tif")
    stored_dir = _stored_2026_dir()
    stored = json.loads((stored_dir / f"{SCENE_2026}.inference.json").read_text())
    payload, new = _recompute(
        scene=SCENE_2026,
        features_root=features,
        landsat_dir=landsat,
        scaler_json=scaler_json,
        out_dir=tmp_path,
        bbox=None,
        mask=True,
        stride_px=160,
    )
    _compare(new, stored_dir / f"{SCENE_2026}.lst10m.tif", stored, payload)
    _size, prefix = _products_2026()[f"./l4/2026/{SCENE_2026}/{SCENE_2026}.lst10m.tif"]
    produced = Path(scene_product_paths(str(tmp_path), SCENE_2026)[0])
    if hashlib.sha256(produced.read_bytes()).hexdigest()[: len(prefix)] != prefix:
        warnings.warn(
            "pixels match but the COG bytes differ from the archived file (GDAL build)",
            stacklevel=1,
        )
