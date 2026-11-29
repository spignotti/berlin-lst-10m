"""Config, device and checkpoint loading for the product commands.

The locked v6 arm is composed the way the matrix runs were launched, then
guarded. The checkpoint is loaded strictly and its hyper-parameters are
compared with that config before any scene is read.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path

import torch
from omegaconf import DictConfig

from blst.config import compose_config
from blst.model.aggregation import resolve_aggregation_method
from blst.model.channels import V6_ABLATION_ARMS, selection_from_config
from blst.model.guards import contract_invariants, guard_modeling_config
from blst.model.lr_schedule import lr_schedule_from_config
from blst.model.ssim_range import SsimDataRange
from blst.model.task import RealLSTTask
from blst.product.inference import INFERENCE_CONFIGS
from blst.util import sha256_file

EXPECTED_MAX_EPOCHS = 40
EXPECTED_LR_SCHEDULE = "cosine"


def require_device(name: str) -> torch.device:
    """Return the requested device. An unavailable device raises; nothing falls back."""
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device cuda was requested but CUDA is not available")
    if name == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("device mps was requested but MPS is not available")
    if name not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"device must be cpu, mps, or cuda, got {name!r}")
    return torch.device(name)


def compose_inference_config(config_name: str, *, seed: int) -> DictConfig:
    """Compose a locked v6 arm the way the matrix run did, then guard it.

    Roots stay at the lock. Callers apply a features or ARD override only after
    this returns, and only for the files they open. ``evaluate_test`` is forced
    off: nothing in the product path scores a test split.
    """
    if config_name not in INFERENCE_CONFIGS:
        raise ValueError(f"config must be one of {INFERENCE_CONFIGS}, got {config_name!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    output_root = f"data/runs/berlin-inference/{config_name}/seed-{seed}"
    overrides = [
        f"seed={seed}",
        f"trainer.max_epochs={EXPECTED_MAX_EPOCHS}",
        f"trainer.lr_schedule.name={EXPECTED_LR_SCHEDULE}",
        "evaluate_test=false",
        f"output_root={output_root}",
    ]
    cfg = compose_config("modeling", config_name, overrides)
    guard_modeling_config(cfg, config_name)
    contract_invariants(cfg)
    if str(cfg.ablation_arm) not in {"L1", "L4"}:
        raise RuntimeError(f"{config_name}: arm {cfg.ablation_arm!r} is not L1 or L4")
    if V6_ABLATION_ARMS[str(cfg.ablation_arm)].config_name != config_name:
        raise RuntimeError(f"{config_name} does not match arm {cfg.ablation_arm}")
    return cfg


def fetch_checkpoint(uri: str, dest: Path) -> str:
    """Download a ``gs://`` checkpoint pinned to the generation just observed; return its sha256."""
    from google.cloud import storage as gcs

    if not uri.startswith("gs://"):
        raise ValueError(f"checkpoint URI must be gs://, got {uri!r}")
    bucket_name, _, key = uri[len("gs://") :].partition("/")
    if not bucket_name or not key:
        raise ValueError(f"checkpoint URI has no bucket/key: {uri!r}")
    blob = gcs.Client().bucket(bucket_name).get_blob(key)
    if blob is None:
        raise FileNotFoundError(uri)
    generation, expected_size = blob.generation, blob.size
    if generation is None or expected_size is None:
        raise RuntimeError(f"{uri}: object metadata lacks generation or size")
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(str(dest), if_generation_match=generation)
    size = dest.stat().st_size
    if size != expected_size:
        raise RuntimeError(f"{uri}: downloaded {size} bytes, object has {expected_size}")
    return sha256_file(str(dest))


def resolve_checkpoint(uri: str, dest_dir: Path) -> tuple[Path, str]:
    """Return a local checkpoint path and its sha256. ``gs://`` is downloaded first."""
    if uri.startswith("gs://"):
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / Path(uri).name
        return dest, fetch_checkpoint(uri, dest)
    path = Path(uri)
    if not path.is_file():
        raise FileNotFoundError(uri)
    return path, sha256_file(str(path))


def ssim_range_for_checkpoint(path: Path, ssim_range: SsimDataRange) -> SsimDataRange:
    """Rebind the SSIM artifact path to the one the checkpoint recorded, if the content agrees.

    The checkpoint's ``ssim_data_range`` hyper-parameter holds the artifact's absolute path
    (``/app/...`` in the training image). The path is replaced only when every other field,
    including ``artifact_sha256``, is equal; otherwise the range is returned unchanged and the
    hyper-parameter comparison in :func:`load_rescore_task` fails as it should.
    """
    # Own Lightning checkpoints carry hyperparameter objects, so weights_only stays off.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters") if isinstance(ckpt, dict) else None
    stored = hparams.get("ssim_data_range") if isinstance(hparams, Mapping) else None
    if not isinstance(stored, Mapping) or stored.get("artifact_sha256") is None:
        return ssim_range

    def without_path(payload: Mapping[str, object]) -> dict[str, object]:
        return {key: value for key, value in payload.items() if key != "artifact_path"}

    if without_path(stored) != without_path(ssim_range.payload()):
        return ssim_range
    return dataclasses.replace(ssim_range, artifact_path=str(stored.get("artifact_path")))


def load_rescore_task(path: Path, cfg: DictConfig, ssim_range: SsimDataRange) -> RealLSTTask:
    """Load the checkpoint strictly and compare its hyperparameters with the locked config."""
    task = RealLSTTask.load_from_checkpoint(str(path), map_location="cpu", strict=True)
    hparams = task.hparams
    expected: dict[str, object] = {
        "n_active_channels": selection_from_config(cfg).n_active,
        "base_width": int(cfg.model.base_width),
        "depth": int(cfg.model.depth),
        "learning_rate": float(cfg.trainer.learning_rate),
        "weight_decay": float(cfg.trainer.weight_decay),
        "residual_prior": bool(cfg.get("stage1_residual_prior", False)),
        "loss_name": str(cfg.contract.loss),
        "aggregation": resolve_aggregation_method(cfg.get("aggregation")),
        "lr_schedule": lr_schedule_from_config(cfg).payload(),
        "ssim_data_range": ssim_range.payload(),
    }
    for field, want in expected.items():
        if field not in hparams:
            raise RuntimeError(f"{path.name}: checkpoint hparams lack {field!r}")
        got = hparams[field]
        if field == "aggregation":
            got = resolve_aggregation_method(got)
        elif field in ("lr_schedule", "ssim_data_range"):
            got = dict(got) if got is not None else None
        if got != want:
            raise RuntimeError(f"{path.name}: hparam {field!r} is {got!r}, config says {want!r}")
    task.eval()
    return task
