"""3.9 Residual U-Net and its training; `load` gives the predictor that prediction and maps use."""

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import urlopen

import numpy as np
import torch
import yaml

from blst import report
from blst.channels import channels
from blst.model.unet import ResidualUNet
from blst.narrate import step
from blst.patches.scaler import apply

if TYPE_CHECKING:
    from blst.inputs import Window
    from blst.settings import Settings


def build(cfg: "Settings", in_channels: int) -> ResidualUNet:
    """A fresh network for a variant with in_channels input channels (plus the coarse input)."""
    m = cfg.model
    return ResidualUNet(in_channels, m.base_channels, m.depth, m.coarse_offset_k, m.coarse_scale_k)


def save(path: Path, net: ResidualUNet, state: dict) -> None:
    """Plain state dict plus what rebuilds the network."""
    shape = {"in_channels": net.unet.stem[0].in_channels - 1, "base": net.unet.stem[0].out_channels}
    shape |= {"depth": net.unet.depth, "offset_k": net.offset_k, "scale_k": net.scale_k}
    torch.save({"network": shape, "state_dict": state}, path)


def device() -> torch.device:
    """cuda, else mps, else cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load(cfg: "Settings", run: str, ema: bool = False) -> Callable[..., np.ndarray]:
    """predict(window or list of windows) -> LST at 10 m in K, from runs/<run>/ (ema: averaged)."""
    folder = cfg.paths.run(run)
    resolved = yaml.safe_load((folder / "config.yaml").read_text())
    norm = {k: tuple(v) for k, v in resolved["scaler"].items()}
    names = channels(resolved["runs"][run]["variant"])
    saved = torch.load(folder / ("model_ema.ckpt" if ema else "model.ckpt"), map_location="cpu")
    shape = saved["network"]
    net = ResidualUNet(
        shape["in_channels"], shape["base"], shape["depth"], shape["offset_k"], shape["scale_k"]
    )
    net.load_state_dict(saved["state_dict"])
    where = device()
    net.to(where).eval()

    @torch.no_grad()
    def predict(windows: "Window | list[Window]") -> np.ndarray:
        """(10n, 10n) in K for one window, (B, 10n, 10n) for a list of windows of one size."""
        batch = windows if isinstance(windows, list) else [windows]
        if any(w.channels.shape[0] != len(names) for w in batch):
            raise ValueError(f"a window does not have the {len(names)} channels {run} takes")
        x = np.stack([apply(norm, names, w.channels) for w in batch])
        coarse = np.stack([w.coarse for w in batch])
        out = net(torch.from_numpy(x).to(where), torch.from_numpy(coarse).to(where))
        out = out.cpu().numpy()
        return out if isinstance(windows, list) else out[0]

    return predict


def fetch(cfg: "Settings", force: bool = False) -> None:
    """The trained map runs from cfg.models (a folder or a URL) into runs/."""
    if report.done(cfg, "models", force):
        return
    source, files = str(cfg.models).rstrip("/"), ("config.yaml", "model.ckpt")
    names = [r.name for r in cfg.runs.values() if r.stage == "maps"]
    for name in names:
        cfg.paths.run(name).mkdir(parents=True, exist_ok=True)
        for file in files:
            target = cfg.paths.run(name) / file
            part = target.with_suffix(".part")
            if "://" in source:
                with urlopen(f"{source}/{name}/{file}") as response, part.open("wb") as out:
                    shutil.copyfileobj(response, out)
            else:
                shutil.copyfile(Path(source) / name / file, part)
            part.replace(target)
        step(f"models: {name}")
    report.write(cfg, "models", {"source": source, "runs": names})
