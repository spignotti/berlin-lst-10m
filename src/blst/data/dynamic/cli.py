"""``blst-dynamic``: step 5, dynamic scene products (shadows and ERA5 scene values).

Subcommands
-----------
``run``       build the shadow and ERA5 products of one dynamic config (``v6``; the 2026
              inference chain uses ``v6_inference_2026``). Network: CDS API for ERA5 months
              not yet cached, bucket reads and writes.
``validate``  read-only check of a published dynamic root (ledger, roles, band contract).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from uuid import uuid4

from omegaconf import DictConfig

from blst.config import compose_config
from blst.io import RunLogSession

_logger = logging.getLogger(__name__)


def run_dynamic_cli(cfg: DictConfig) -> int:
    """Run the dynamic pipeline for a composed config, under the run guard."""
    from blst.data.dynamic.pipeline import run_dynamic

    if not cfg.get("manifest_uri"):
        raise SystemExit("manifest_uri is required: provide the published v4 selection bundle")
    run_id = uuid4().hex[:8]
    output_root = str(cfg.output_root)
    level = getattr(logging, str(cfg.get("logging_level", "INFO")).upper(), logging.INFO)

    if cfg.get("no_run_guard", False):
        with RunLogSession(output_root, pipeline="dynamic", run_id=run_id, level=level):
            return run_dynamic(cfg, run_id=run_id)

    from blst.data.dynamic.run_guard import acquire_run_guard, release_run_guard

    lease = acquire_run_guard(output_root, run_id)
    if lease is None:
        raise SystemExit(
            f"Cannot acquire run guard for {output_root}: another dynamic run is active. "
            "Wait for it to finish or remove the lock if the owner is dead."
        )
    try:
        with RunLogSession(output_root, pipeline="dynamic", run_id=run_id, level=level):
            return run_dynamic(cfg, run_id=run_id)
    finally:
        release_run_guard(lease)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blst-dynamic", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="build the dynamic products of a config (network)")
    run.add_argument("--config-name", default="v6", help="v6 or v6_inference_2026")
    run.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. manifest_uri=...")

    sub.add_parser("validate", add_help=False, help="validate a dynamic root (see `validate -h`)")

    args, rest = parser.parse_known_args(argv)
    if args.command == "validate":
        from blst.data.dynamic.validate import main as validate_main

        return validate_main(rest)
    if rest:
        parser.error(f"unrecognised arguments: {' '.join(rest)}")
    return run_dynamic_cli(compose_config("dynamic", args.config_name, args.overrides))


if __name__ == "__main__":
    sys.exit(main())
