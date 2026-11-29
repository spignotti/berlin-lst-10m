"""``blst-static``: steps 3, 4 and 4b, static sources and derived geometry (v6).

Subcommands
-----------
``sources``              step 3, static sources: imperviousness, vegetation height with canopy cover,
                         DGM terrain height and the area-exact LoD2 morphology (``static_sources``
                         config, ``v6``). Network: Berlin ATOM feeds.
``derived``              step 4, derived geometry: building/vegetation/combined DSMs, horizons and
                         sky-view factor (``static_derived`` config, ``v6``).
``lod-vintages``         step 4b, historical LoD vintages 2017/2021/2022: morphology plus the
                         per-vintage derived bundles (``lod_vintages`` config, ``v6``).
``check-ledger``         fail-closed gate: every row of a sources or derived ledger is ``done``.
``validate-lod-coverage``  independent cross-check of the LoD2 coverage evidence of a release.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from uuid import uuid4

from omegaconf import DictConfig

from blst.config import compose_config
from blst.io import RunLogSession

_COMMANDS = {
    # command -> (config group, root key for the run log, pipeline label)
    "sources": ("static_sources", "source_root", "static-sources"),
    "derived": ("static_derived", "derived_root", "static-derived"),
    "lod-vintages": ("lod_vintages", "source_root", "lod-vintages-v6"),
}


def run_step(command: str, cfg: DictConfig) -> int:
    """Run one pipeline step for a composed config inside a run-log session."""
    _group, root_key, label = _COMMANDS[command]
    run_id = uuid4().hex[:8]
    root = str(cfg[root_key])
    level = getattr(logging, str(cfg.get("logging_level", "INFO")).upper(), logging.INFO)
    with RunLogSession(root, pipeline=label, run_id=run_id, level=level):
        if command == "sources":
            from blst.data.static.source_pipeline import run_sources

            return run_sources(cfg, run_id=run_id)
        if command == "derived":
            from blst.data.static.derived_pipeline import run_derived

            return run_derived(cfg, run_id=run_id)
        from blst.data.static.lod_vintages_v6 import run_lod_vintages_v6

        return run_lod_vintages_v6(cfg, run_id=run_id)


def check_ledger(kind: str, root: str) -> int:
    """Return 0 only when the release ledger exists and every row is ``done``."""
    from blst.data.static.ledger import SecondaryLedger
    from blst.data.static.paths import derived_ledger_path

    if kind == "sources":
        ledger_uri = f"{root.rstrip('/')}/ledger.parquet"
    else:
        ledger_uri = derived_ledger_path(root)
    try:
        led = SecondaryLedger.open(ledger_uri)
    except Exception as exc:
        print(f"FAIL: cannot open static {kind} ledger at {ledger_uri}: {exc}")
        return 1

    rows = led.table.to_pylist()
    if not rows:
        print(f"FAIL: static {kind} ledger at {ledger_uri} has no rows.")
        return 1

    if kind == "sources":
        label = lambda r: f"{r.get('item_id')}"  # noqa: E731
    else:
        label = lambda r: f"{r.get('source')}/{r.get('period_or_vintage')}"  # noqa: E731
    bad = [
        f"{label(r)}: status={r.get('status')} run_id={r.get('run_id')} "
        f"last_error={r.get('last_error')}"
        for r in rows
        if r.get("status") != "done"
    ]
    if bad:
        print(f"FAIL: static {kind} ledger not all done ({len(bad)}/{len(rows)}).")
        for line in bad:
            print(f"  - {line}")
        return 1

    print(f"OK: static {kind} ledger all done ({len(rows)} rows).")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blst-static", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    for name, (_group, _key, _label) in _COMMANDS.items():
        step = sub.add_parser(name, help=f"run the {name} step (network)")
        step.add_argument("--config-name", default="v6", help="config in the group (default: v6)")
        step.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. source_root=...")

    check = sub.add_parser("check-ledger", help="fail-closed ledger gate (read-only)")
    check.add_argument("kind", choices=["sources", "derived"])
    check.add_argument("--root", required=True, help="source_root or derived_root of the release")

    sub.add_parser("validate-lod-coverage", add_help=False, help="LoD coverage evidence check")

    args, rest = parser.parse_known_args(argv)
    if args.command == "validate-lod-coverage":
        from blst.data.static.validate_lod import main as validate_main

        return validate_main(rest)
    if rest:
        parser.error(f"unrecognised arguments: {' '.join(rest)}")
    if args.command == "check-ledger":
        return check_ledger(args.kind, args.root)
    group = _COMMANDS[args.command][0]
    return run_step(args.command, compose_config(group, args.config_name, args.overrides))


if __name__ == "__main__":
    raise SystemExit(main())
