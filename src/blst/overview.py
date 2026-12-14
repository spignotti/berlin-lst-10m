"""The chain at a glance: every stage, the values a check in decisions/ fixed, what it counted."""

import json
import re
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from blst.settings import Settings

FULL = Path(__file__).resolve().parents[2] / "config" / "full.yaml"
# Sections of config/full.yaml a stage reads, where they are not named like the stage.
SECTIONS = {"train": ("model", "training"), "maps": (), "series": ("maps",)}
STAMP = ("commit", "time", "results")


def decided(sections: tuple[str, ...]) -> list[str]:
    """The lines of these sections of config/full.yaml that name a check."""
    lines, inside = [], False
    for line in FULL.read_text().splitlines():
        if top := re.match(r"(\w+):", line):
            inside = top[1] in sections
        if inside and "decisions/" in line:
            lines.append(re.sub(r"\s+", " ", line.strip().lstrip("# ")))
    return lines


def counted(cfg: "Settings", stage: str) -> str:
    """The numbers of the stage's report, or how many of its reports exist (one per run)."""
    path = cfg.paths.report(stage)
    if path.exists():
        counts = json.loads(path.read_text())
        shown = {k: v for k, v in counts.items() if k not in STAMP and not isinstance(v, dict)}
        per = [k for k, v in counts.items() if isinstance(v, dict)]
        parts = [f"{k} {v}" for k, v in list(shown.items())[:6]]
        parts += [f"per {', '.join(per[:6])}"] if per else []
        return " · ".join(parts) + f" (reports/{path.name})"
    if several := len(list(path.parent.glob(f"{stage}-*.json"))):
        return f"{several} done (reports/{stage}-*.json)"
    return "not run yet"


def show(cfg: "Settings", stages: list[tuple[str, str]]) -> None:
    """Print the stages in the order of the chain."""
    print(f"\nThe chain (settings: config/, data: {cfg.paths.root}, checks: decisions/)\n")
    wrap = textwrap.TextWrapper(width=110, subsequent_indent=" " * 21)
    for i, (name, title) in enumerate(stages, start=1):
        print(f"{i:>3}  {name:<16} {title}")
        for line in decided(SECTIONS.get(name, (name.replace("-", "_"),))):
            print(wrap.fill(f"{'':5}fixed by check  {line}"))
        print(wrap.fill(f"{'':5}counted         {counted(cfg, name)}") + "\n")
