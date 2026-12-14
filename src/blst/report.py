"""Print a stage's counts and write them to reports/<stage>.json."""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from blst.settings import Settings


def commit() -> str:
    """The code version: git commit (with -dirty for uncommitted changes), or BLST_COMMIT
    where the code runs without its repository (the training container)."""
    repo = Path(__file__).resolve().parents[2]
    try:
        described = subprocess.run(
            ["git", "-C", str(repo), "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
        )
        return described.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("BLST_COMMIT", "unknown")


def done(cfg: "Settings", stage: str, force: bool) -> bool:
    """A stage with its report has finished: nothing to do unless forced."""
    if force or not cfg.paths.report(stage).exists():
        return False
    print(f"[{stage}] exists, skipped (--force to recompute)")
    return True


def fresh(cfg: "Settings", stage: str, force: bool) -> bool:
    """Whether a stage of many files recomputes the files it finds. A stage that runs again
    after it finished starts from nothing, so no file of an earlier state stays in place;
    one that was interrupted keeps what it wrote. Marks the stage as running until write()."""
    marker = cfg.paths.report(stage).with_suffix(".running")
    interrupted = marker.exists()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return force or not interrupted


def write(cfg: "Settings", stage: str, counts: dict[str, Any]) -> None:
    """Print one line per count and store them with the code version and the time;
    Snakemake tracks the stage by this file."""
    path = cfg.paths.report(stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = {"commit": commit(), "time": datetime.now(UTC).isoformat(timespec="seconds")}
    path.write_text(json.dumps(stamp | counts, indent=2, default=str) + "\n")
    path.with_suffix(".running").unlink(missing_ok=True)
    print(f"[{stage}]")
    for key, value in counts.items():
        print(f"  {key}: {value}")
    print(f"  -> {path}")
