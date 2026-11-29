"""Epoch curves and checkpoint-selection optimism from the retained ``epoch_metrics.json`` files.

Read-only. Accepts the local ``epoch_metrics.json`` list of a run, an evidence record with
``full.epoch_metrics`` or ``probe.epoch_metrics``, or a mapping with a top-level
``epoch_metrics``. Only ``epoch``, ``train_mae_100m`` and ``validation_mae_100m`` are
extracted; test metrics are never read or printed.

Checkpoint-selection optimism (exploratory, next to the frozen rule): ``optimism_report`` takes
the ``epoch_metrics.json`` files of the seeds of one arm and reports, per arm, the best-epoch
validation MAE (what checkpoint selection picks), the last-epoch MAE, the mean of the last five
epochs (36-40 of a 40-epoch run) and best minus last, as mean and SD over the seeds. The
selected checkpoint is the minimum of a noisy curve, so best minus last is never positive
(0 when the best epoch is the last) and shows how optimistic the selected figure is. A holdout
run selects its checkpoint on the seen anchors only, so its curve is the seen-anchor metric; the
report says so.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

Curve = list[tuple[int, float | None, float | None]]


def _epoch_list(payload: object) -> list[object]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("full", "probe"):
            section = payload.get(key)
            if isinstance(section, dict) and isinstance(section.get("epoch_metrics"), list):
                return section["epoch_metrics"]
        if isinstance(payload.get("epoch_metrics"), list):
            return payload["epoch_metrics"]
    raise ValueError("no epoch_metrics list found in the input")


def _metric(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def extract_curve(payload: object) -> Curve:
    """Return ``(epoch, train_mae_100m, validation_mae_100m)`` per epoch entry."""
    curve: Curve = []
    for entry in _epoch_list(payload):
        if not isinstance(entry, dict):
            continue
        epoch = entry.get("epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            continue
        curve.append(
            (epoch, _metric(entry.get("train_mae_100m")), _metric(entry.get("validation_mae_100m")))
        )
    return curve


def best_epoch(curve: Curve) -> tuple[int, float] | None:
    """Epoch with the lowest finite validation MAE (first on ties), or None."""
    best: tuple[int, float] | None = None
    for epoch, _train, validation in curve:
        if validation is None or not math.isfinite(validation):
            continue
        if best is None or validation < best[1]:
            best = (epoch, validation)
    return best


LAST_EPOCH = 40
LAST_WINDOW = range(36, LAST_EPOCH + 1)
HOLDOUT_NOTE = (
    "holdout run: validation_mae_100m is the seen-anchor metric the checkpoint was selected on"
)
OPTIMISM_NOTE = (
    "Exploratory, not part of the frozen rule. Best = the epoch checkpoint selection picks; "
    "best minus last (epoch 40) and best minus the mean of epochs 36-40 show how much of the "
    "selected figure is the minimum of a noisy curve. SD over seeds with ddof 1."
)


def run_optimism(curve: Curve) -> dict[str, float]:
    """Best-epoch, last-epoch and epochs 36-40 validation MAE of one 40-epoch run.

    Epochs are 1-based, as the run writes them. A curve that does not end at epoch 40 or lacks
    a finite value in epochs 36-40 raises ``ValueError`` instead of being summarised.
    """
    best = best_epoch(curve)
    if best is None:
        raise ValueError("no finite validation_mae_100m value")
    values = {epoch: validation for epoch, _train, validation in curve}
    if max(values) != LAST_EPOCH:
        raise ValueError(f"the curve ends at epoch {max(values)}, expected {LAST_EPOCH}")
    window = [values.get(epoch) for epoch in LAST_WINDOW]
    if any(v is None or not math.isfinite(v) for v in window):
        raise ValueError(f"epochs {LAST_WINDOW[0]}-{LAST_EPOCH} need a finite validation MAE")
    finite = [v for v in window if v is not None]
    last = finite[-1]
    mean_last = sum(finite) / len(finite)
    return {
        "best_epoch": float(best[0]),
        "best": best[1],
        "last": last,
        "mean_last": mean_last,
        "best_minus_last": best[1] - last,
        "best_minus_mean_last": best[1] - mean_last,
    }


def _mean_sd(values: list[float]) -> tuple[float, float | None]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else None)


def arm_optimism(runs: list[dict[str, float]]) -> dict[str, tuple[float, float | None]]:
    """Mean and SD (ddof 1; None for one seed) over the seeds of each ``run_optimism`` quantity."""
    return {key: _mean_sd([run[key] for run in runs]) for key in runs[0] if key != "best_epoch"}


def _stat(stat: tuple[float, float | None]) -> str:
    mean, sd = stat
    return f"{mean:.4f} (SD {'-' if sd is None else f'{sd:.4f}'})"


def _read_local_curve(path: str) -> Curve:
    if "://" in path:
        raise ValueError(f"{path}: local files only")
    return extract_curve(json.loads(Path(path).read_text(encoding="utf-8")))


def optimism_report(arms: dict[str, list[str]], holdout: set[str]) -> str:
    """Render the per-arm optimism table; ``arms`` maps a label to the files of its seeds."""
    lines = [OPTIMISM_NOTE]
    rows = (
        ("best epoch (selected)", "best"),
        ("last epoch (40)", "last"),
        ("mean of epochs 36-40", "mean_last"),
        ("best minus last", "best_minus_last"),
        ("best minus mean(36-40)", "best_minus_mean_last"),
    )
    for label, files in arms.items():
        runs = []
        for path in files:
            try:
                runs.append(run_optimism(_read_local_curve(path)))
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
        stats = arm_optimism(runs)
        epochs = ",".join(str(int(run["best_epoch"])) for run in runs)
        lines += ["", f"{label}: {len(runs)} seed(s), best epochs {epochs}"]
        if label in holdout:
            lines.append(f"  ({HOLDOUT_NOTE})")
        lines += [f"  {name:<24}{_stat(stats[key])}" for name, key in rows]
    return "\n".join(lines)


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def curve_table(curve: Curve) -> str:
    """The plain epoch table with the best epoch marked."""
    best = best_epoch(curve)
    if not curve or best is None:
        raise ValueError("no finite validation_mae_100m value")
    lines = ["epoch  train_mae_100m  validation_mae_100m"]
    for epoch, train, validation in curve:
        mark = " *best" if epoch == best[0] else ""
        lines.append(f"{epoch:5d}  {_cell(train):>14}  {_cell(validation):>19}{mark}")
    lines.append(f"best_epoch={best[0]} validation_mae_100m={best[1]:.4f}")
    return "\n".join(lines)


def read_curve(path: str | Path) -> Curve:
    """Epoch curve of one local file (see ``_read_local_curve``)."""
    return _read_local_curve(str(path))
