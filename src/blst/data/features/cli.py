"""``blst-features``: step 6, the 22-channel feature stacks (features/v6).

Subcommands
-----------
``run``       compose the stack of every assessable anchor scene of one features config
              (``v6``; the 2026 inference chain uses ``v6_inference_2026``). Bucket reads
              and writes.
``validate``  independent read-only check of a published features root.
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


def run_features_cli(cfg: DictConfig) -> int:
    """Run the feature-stack pipeline for a composed config and persist the report.

    Exits non-zero when any assessable scene fails to publish (fail-closed).
    Excluded scenes (2026 role=inference) are reported, never processed, unless the
    config sets ``include_inference_scenes``.
    """
    from blst.data.features.pipeline import run_features, write_report

    run_id = uuid4().hex[:8]
    output_root = str(cfg.output_root)
    level = getattr(logging, str(cfg.get("logging_level", "INFO")).upper(), logging.INFO)

    with RunLogSession(output_root, pipeline="features", run_id=run_id, level=level):
        log_event(
            _logger,
            logging.INFO,
            "config",
            run_id=run_id,
            output_root=output_root,
            manifest_uri=str(cfg.manifest_uri),
            bbox=list(cfg.get("bbox", []) or []),
            scene_ids=list(cfg.get("scene_ids", []) or []),
        )
        report = run_features(cfg, run_id=run_id)
        report_uri = write_report(report, output_root)

        print(f"Feature stacks - run {run_id}")
        print(
            f"  Pairings: {report.total_pairings} | assessed: {report.assessed} | "
            f"processed: {report.processed} | failed: {report.failed} | "
            f"excluded: {report.excluded}"
        )
        print(
            f"  Feature-valid px : {report.aggregate_coverage['feature_valid_px']} "
            f"(inside AOI: {report.aggregate_coverage['inside_aoi_px']}, "
            f"outside: {report.aggregate_coverage['outside_aoi_px']})"
        )
        for result in report.scenes:
            if result.status == "failed":
                print(f"    FAILED {result.scene_id}: {result.error}")
        print(f"Report: {report_uri}")
        return 0 if report.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blst-features", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="compose the feature stacks of a config (bucket I/O)")
    run.add_argument("--config-name", default="v6", help="v6 or v6_inference_2026")
    run.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. scene_ids=[...]")

    sub.add_parser("validate", add_help=False, help="validate a features root (see `validate -h`)")

    args, rest = parser.parse_known_args(argv)
    if args.command == "validate":
        from blst.data.features.validate import main as validate_main

        return validate_main(rest)
    if rest:
        parser.error(f"unrecognised arguments: {' '.join(rest)}")
    return run_features_cli(compose_config("features", args.config_name, args.overrides))


if __name__ == "__main__":
    sys.exit(main())
