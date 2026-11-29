"""``blst-ard``: step 2, analysis-ready data (ARD v10) for Sentinel-2, Landsat and ECOSTRESS.

Subcommands
-----------
``seed``      copy the published Landsat/ECOSTRESS ledger rows that verify into the v10 ledger
              and write the gap list (``seed_ard_v10_reuse`` of the thesis runs).
``run``       process the manifest scenes of one ARD config (``sentinel2_mosaic_v10`` first,
              then the ``landsat_ecostress_v10`` gap pass; the 2026 inference chain uses the
              ``*_inference_2026`` configs). Network: Planetary Computer, Earthdata.
``validate``  strict release check of a ledger against its manifest (keys, counts, artifacts).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from uuid import uuid4

from omegaconf import DictConfig

from blst.config import compose_config
from blst.io import RunLogSession, log_event

_logger = logging.getLogger(__name__)


def run_ard(cfg: DictConfig) -> int:
    """Run the ARD pipeline for a composed config inside a run-log session."""
    from blst.data.ard.pipeline import run

    manifest_uri = cfg.get("manifest_uri")
    if not manifest_uri:
        raise SystemExit("manifest_uri is required: provide the published v4 selection bundle")
    run_id = uuid4().hex[:8]
    output_root = str(cfg.output_root)
    level = getattr(logging, str(cfg.get("logging_level", "INFO")).upper(), logging.INFO)
    with RunLogSession(output_root, pipeline="ard", run_id=run_id, level=level):
        log_event(
            _logger,
            logging.INFO,
            "config",
            mode=cfg.mode,
            sources=list(cfg.sources),
            output_root=output_root,
            manifest_uri=manifest_uri,
            bbox=list(cfg.bbox),
        )
        return run(cfg, run_id=run_id)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blst-ard", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="process the scenes of an ARD config (network)")
    run.add_argument("--config-name", required=True, help="e.g. sentinel2_mosaic_v10")
    run.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. manifest_uri=...")

    sub.add_parser("seed", add_help=False, help="seed reuse rows (see `blst-ard seed -h`)")

    validate = sub.add_parser("validate", help="strict release check")
    validate.add_argument("--ledger", required=True)
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--verbose", "-v", action="store_true")

    args, rest = parser.parse_known_args(argv)
    if args.command == "seed":
        from blst.data.ard.seed import main as seed_main

        return seed_main(rest)
    if rest:
        parser.error(f"unrecognised arguments: {' '.join(rest)}")
    if args.command == "run":
        return run_ard(compose_config("ard", args.config_name, args.overrides))

    from blst.data.ard.check import validate_release

    return validate_release(args.ledger, args.manifest, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
