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


def write(cfg: "Settings", stage: str, counts: dict[str, Any]) -> None:
    """Print one line per count and store them with the code version and the time;
    Snakemake tracks the stage by this file."""
    path = cfg.paths.report(stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = {"commit": commit(), "written": datetime.now(UTC).isoformat(timespec="seconds")}
    path.write_text(json.dumps(stamp | counts, indent=2, default=str) + "\n")
    print(f"[{stage}]")
    for key, value in counts.items():
        print(f"  {key}: {value}")
    print(f"  -> {path}")
