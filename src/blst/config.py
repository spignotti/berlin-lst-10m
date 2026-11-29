"""Compose a named Hydra config the way the thesis runners did.

Every pipeline entry point of the thesis code was a ``@hydra.main`` function
over ``configs/<group>/<name>.yaml`` (for example ``configs/modeling`` with
``config_name="v6_l4_locked"``); the Vertex launcher and the validators
re-composed the same files with ``initialize_config_dir`` + ``compose``. This
module is that one composition step, so tests and tools see exactly the config a
run saw: same ``defaults:`` lists, same ``_self_`` ordering, same command-line
style overrides (``key=value``, ``+key=value``).

Two differences from running ``@hydra.main`` are deliberate and do not change the
returned values: the ``hydra`` node is not part of the result (``compose`` strips
it, as ``hydra.main`` did before calling the task function), and no run
directory or log file is created.

Data roots. The archived runs read from one cloud bucket. Configs here refer to it
as ``${oc.env:BLST_DATA_ROOT,'gs://YOUR-BUCKET'}/<path>``: set ``BLST_DATA_ROOT`` to
the bucket root (``gs://<bucket>``) to run against real data. The interpolation is
written inline instead of through a shared top-level key so that no key is added
to any resolved config; resolved values therefore stay identical to the archived
ones once the variable is set.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

CONFIG_DIR_ENV = "BLST_CONFIG_DIR"
DATA_ROOT_ENV = "BLST_DATA_ROOT"


def config_root() -> Path:
    """Return the ``configs`` directory: ``$BLST_CONFIG_DIR`` or ``<repo>/configs``.

    The default only works from a source checkout (src layout), which is how the
    configs are meant to be used; a wheel does not ship them.
    """
    override = os.environ.get(CONFIG_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "configs"


def compose_config(
    group: str,
    name: str,
    overrides: Sequence[str] = (),
    *,
    root: Path | str | None = None,
) -> DictConfig:
    """Compose ``<root>/<group>/<name>.yaml`` with Hydra overrides.

    Equivalent to ``@hydra.main(config_path="<root>/<group>", config_name=name)``
    followed by the same command-line overrides: ``initialize_config_dir`` on the
    group directory, then ``compose``. The result is an unresolved ``DictConfig``
    (interpolations such as ``oc.env`` are resolved on access); use
    :func:`resolved` for plain data.

    Hydra keeps global state, so a previous initialisation is cleared first.
    """
    config_dir = (Path(root) if root is not None else config_root()) / group
    if not config_dir.is_dir():
        raise FileNotFoundError(f"config group directory not found: {config_dir}")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def resolved(cfg: DictConfig) -> dict[str, Any]:
    """Return the config as plain nested containers with interpolations resolved.

    This is the form the training run stored as ``resolved_config``
    (``OmegaConf.to_container(cfg, resolve=True)``).
    """
    container = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(container, dict):
        raise TypeError(f"config root is {type(container).__name__}, expected a mapping")
    return container


def launcher_overrides(
    *,
    seed: int,
    max_epochs: int,
    output_root: str,
    lr_schedule: str = "cosine",
    skip_test: bool = False,
    assignment: str | None = None,
    prebuilt_patch_cache: bool = False,
) -> list[str]:
    """Return the Hydra overrides the Vertex launcher applied to a v6 arm config.

    Port of the override list built in ``launch_vertex_modeling.py`` for the seeded
    modes (v6 ablation arms and their spatial-holdout variants), in the same order:
    seed, epochs, output root, LR schedule, then ``evaluate_test=false`` for
    ``--skip-test``, the holdout assignment of a CV fold, and the prebuilt patch
    cache switch. Early-stopping overrides are not produced: no archived run used
    them (``early_stopping.enabled`` is false in all 64 stored configs).
    """
    overrides = [
        f"seed={seed}",
        f"trainer.max_epochs={max_epochs}",
        f"output_root={output_root}",
        f"trainer.lr_schedule.name={lr_schedule}",
    ]
    if skip_test:
        overrides.append("evaluate_test=false")
    if assignment is not None:
        overrides.append(f"spatial_holdout.assignment={assignment}")
    if prebuilt_patch_cache:
        overrides.append("+data.patch_cache.source=prebuilt")
    return overrides
