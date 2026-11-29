"""Overpass-unit sensitivity of the scene bootstrap.

Scenes of one platform, path and date (adjacent rows of one overpass) are resampled together
as one unit. This is a sensitivity next to the frozen scene rule, not a replacement. The
code is the slice of the old exploratory ``analysis.spatial_error`` module that the
validation comparison needs (``overpass_id``, ``unit_bootstrap_ci``,
``overpass_sensitivity_ci``); the draws equal those of ``bootstrap.compare_arms``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_N_BOOTSTRAP = 10_000
DEFAULT_RNG_SEED = 0
DEFAULT_LEVEL = 0.95

_BATCH_INDICES = 1_000_000  # bootstrap._BATCH_INDICES; a test pins the equivalence
_SCENE_OVERPASS = re.compile(r"^(L[A-Z]\d{2})_[A-Z0-9]+_(\d{3})\d{3}_(\d{8})_")
OVERPASS_NOTE = (
    "Sensitivity, not the frozen rule: scenes of one platform, path and date (adjacent rows of "
    "one overpass) are resampled together as one unit. The frozen rule resamples scenes."
)


class OverpassError(ValueError):
    """Raised for any invalid input or contract violation in this module."""


@dataclass(frozen=True)
class BootstrapCI:
    point: float
    ci_low: float
    ci_high: float
    n_units: int
    n_bootstrap: int
    rng_seed: int
    level: float

    def as_dict(self, unit: str = "scene") -> dict[str, Any]:
        return {
            "point_estimate": self.point,
            "ci": [self.ci_low, self.ci_high],
            "level": self.level,
            "n_units": self.n_units,
            "n_bootstrap": self.n_bootstrap,
            "rng_seed": self.rng_seed,
            "method": "percentile",
            "unit": unit,
        }


def scene_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    rng_seed: int = DEFAULT_RNG_SEED,
    level: float = DEFAULT_LEVEL,
) -> BootstrapCI:
    """Percentile interval of a per-scene statistic under scene resampling.

    Without ``weights`` the statistic is the mean of ``values`` (the scene-equal
    estimator); the draws equal those of ``scene_bootstrap.compare_arms``. With
    ``weights`` it is the ratio ``sum(w * v) / sum(w)`` (the cell-pooled
    estimator), recomputed on every resampled set of scenes.
    """
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap <= 0:
        raise OverpassError("n_bootstrap must be a positive int")
    if isinstance(rng_seed, bool) or not isinstance(rng_seed, int) or rng_seed < 0:
        raise OverpassError("rng_seed must be a non-negative int")
    if not 0.0 < level < 1.0:
        raise OverpassError("level must lie in (0, 1)")
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size < 2:
        raise OverpassError("the scene bootstrap needs at least two scenes")
    if not np.isfinite(v).all():
        raise OverpassError("scene values must be finite")
    w: np.ndarray | None = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != v.shape or not np.isfinite(w).all() or (w <= 0).any():
            raise OverpassError("weights must be finite, positive and match the values")
    n = int(v.size)
    rng = np.random.default_rng(rng_seed)
    batch = max(1, _BATCH_INDICES // n)
    reps = np.empty(n_bootstrap, dtype=np.float64)
    done = 0
    while done < n_bootstrap:
        b = min(batch, n_bootstrap - done)
        idx = rng.integers(0, n, size=(b, n))
        if w is None:
            reps[done : done + b] = v[idx].mean(axis=1)
        else:
            reps[done : done + b] = (w[idx] * v[idx]).sum(axis=1) / w[idx].sum(axis=1)
        done += b
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(reps, [alpha, 1.0 - alpha], method="linear")
    point = float(v.mean()) if w is None else float((w * v).sum() / w.sum())
    return BootstrapCI(point, float(lo), float(hi), n, n_bootstrap, rng_seed, level)


def unit_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    units: Sequence[str],
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    rng_seed: int = DEFAULT_RNG_SEED,
    level: float = DEFAULT_LEVEL,
) -> BootstrapCI:
    """Like ``scene_bootstrap_ci``, but scenes that share a unit label are drawn together.

    The estimand stays the same (mean of ``values``, or the ``weights`` ratio);
    only the resampling unit changes. With one scene per unit this is
    ``scene_bootstrap_ci``.
    """
    v = np.asarray(values, dtype=np.float64)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=np.float64)
    if v.ndim != 1 or len(units) != v.size or w.shape != v.shape:
        raise OverpassError("values, units and weights must have one entry per scene")
    codes, names = pd.factorize(np.asarray(units, dtype=object), sort=True)
    denominator = np.bincount(codes, weights=w, minlength=len(names))
    numerator = np.bincount(codes, weights=w * v, minlength=len(names))
    return scene_bootstrap_ci(
        numerator / denominator,
        weights=denominator,
        n_bootstrap=n_bootstrap,
        rng_seed=rng_seed,
        level=level,
    )


def overpass_sensitivity_ci(
    scene_ids: Sequence[str],
    values: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    rng_seed: int = DEFAULT_RNG_SEED,
) -> dict[str, Any]:
    """Scene-equal mean of ``values`` with the overpass as resampling unit (sensitivity).

    The point estimate is the scene-equal mean of the frozen rule; only the unit that
    is resampled changes (``overpass_id``). With fewer than two overpasses there is no
    interval and the entry says so instead of failing.
    """
    units = [overpass_id(scene_id) for scene_id in scene_ids]
    shared: dict[str, list[str]] = {}
    for scene_id, unit in zip(scene_ids, units, strict=True):
        shared.setdefault(unit, []).append(scene_id)
    entry: dict[str, Any] = {
        "note": OVERPASS_NOTE,
        "unit": "overpass",
        "n_scenes": len(units),
        "n_overpasses": len(shared),
        "overpasses_with_several_scenes": {
            name: sorted(ids) for name, ids in sorted(shared.items()) if len(ids) > 1
        },
    }
    if len(shared) < 2:
        return {**entry, "available": False, "reason": "fewer than two overpasses"}
    ci = unit_bootstrap_ci(values, units, n_bootstrap=n_bootstrap, rng_seed=rng_seed)
    return {**entry, "available": True, **ci.as_dict("overpass")}


def overpass_id(scene_id: str) -> str:
    """Return ``<platform>_<path>_<date>``: equal for adjacent rows of one overpass."""
    match = _SCENE_OVERPASS.match(scene_id)
    if match is None:
        raise OverpassError(f"scene id {scene_id!r} carries no Landsat path and date")
    return f"{match[1]}_{match[2]}_{match[3]}"
