"""``blst-training-data``: steps 7 and 8, the training release and the patch index.

Subcommands
-----------
``release``        step 7: target cells at 100 m, eligibility masks, split manifest and
                   scaler of the ``v3`` config (from features/v6). Bucket reads and writes.
``patch-index``    step 8: admit 256 x 256 cell windows of the published release and assign
                   the temporal splits (config ``patch_index_v3``).
``prebuilt-cache`` build, pack and upload the versioned prebuilt patch cache of a modeling
                   config (train and validation only; the test split stays closed).
``validate``       read-only check of a release (default) or, with ``--patch-index``, of a
                   patch index.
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


def run_release(cfg: DictConfig) -> int:
    """Run the training-data pipeline for a composed config and persist the report.

    Exits non-zero when any assessable scene fails to publish (fail-closed).
    2026 inference scenes are metadata-only (deferred) and never processed.
    """
    from blst.data.training.pipeline import run_training_data
    from blst.data.training.report import write_report

    run_id = uuid4().hex[:8]
    output_root = str(cfg.output_root)
    level = getattr(logging, str(cfg.get("logging_level", "INFO")).upper(), logging.INFO)
    with RunLogSession(output_root, pipeline="training-data", run_id=run_id, level=level):
        log_event(
            _logger,
            logging.INFO,
            "config",
            run_id=run_id,
            output_root=output_root,
            features_root=str(cfg.features_root),
            bbox=list(cfg.get("bbox", []) or []),
            scene_ids=list(cfg.get("scene_ids", []) or []),
        )
        report = run_training_data(cfg, run_id=run_id)
        report_uri = write_report(report, output_root)

        print(f"Training data - run {run_id}")
        print(
            f"  Pairings: {report.total_pairings} | assessed: {report.assessed} | "
            f"processed: {report.processed} | failed: {report.failed} | "
            f"excluded: {report.excluded}"
        )
        print(
            f"  Eligible 100m cells : {report.aggregate['eligible_cells']} "
            f"(target-valid: {report.aggregate['target_valid_cells']})"
        )
        for reason, count in sorted(report.exclusion_reasons.items()):
            print(f"  Excluded [{reason}]: {count}")
        for scene in report.scenes:
            if scene.status == "failed":
                print(f"    FAILED {scene.scene_id}: {scene.error}")
        print(f"Policy hash : {report.policy_hash}")
        print(f"V3 config   : {report.v3_config_hash}")
        for label, uri in sorted(report.release_uris.items()):
            print(f"  {label:<16}: {uri}")
        print(f"Report: {report_uri}")
        return 0 if report.ok else 1


def run_patch_index(cfg: DictConfig) -> int:
    """Build and publish the patch index for the configured source release."""
    from blst.data.training.patch_index import (
        PatchIndexAdmissionPolicy,
        build_patch_index,
        publish_patch_index,
    )

    run_id = uuid4().hex[:8]
    source_root = str(cfg.source_root)
    output_root = str(cfg.output_root)
    level = getattr(logging, str(cfg.get("logging_level", "INFO")).upper(), logging.INFO)
    with RunLogSession(output_root, pipeline="patch-index", run_id=run_id, level=level):
        log_event(
            _logger,
            logging.INFO,
            "config",
            run_id=run_id,
            source_root=source_root,
            output_root=output_root,
        )
        train_fraction = float(cfg.get("train_min_eligible_fraction", 0.95))
        policy = PatchIndexAdmissionPolicy(train_min_eligible_fraction=train_fraction)
        build = build_patch_index(source_root=source_root, policy=policy)
        uris = publish_patch_index(build, output_root=output_root, run_id=run_id)
        qa = build.qa
        print(f"Patch index - run {run_id}")
        print(
            f"  Patches: {qa['patches_total']} | scenes with patches: "
            f"{qa['scenes_with_patches']} | distinct anchors: {qa['distinct_anchors']}"
        )
        print(
            f"  Eligible cells in patches: {qa['n_eligible_total']} | "
            f"accepted frac range: {qa['eligible_frac_min']}-{qa['eligible_frac_max']}"
        )
        for reason, count in sorted(qa["exclusions"].items()):
            print(f"  Excluded [{reason}]: {count}")
        for reason, count in sorted(qa["skipped_reasons"].items()):
            print(f"  Skipped [{reason}]: {count}")
        print(f"  By split: {qa['by_split']}")
        print(f"  By year : {qa['by_year']}")
        print(
            f"  Anchor rows {qa['anchor_row_min']}-{qa['anchor_row_max']}, "
            f"cols {qa['anchor_col_min']}-{qa['anchor_col_max']}"
        )
        print(f"  Source policy hash : {build.source_policy_hash}")
        print(f"  Index policy hash  : {build.index_policy_hash}")
        for label, uri in sorted(uris.items()):
            print(f"  {label:<12}: {uri}")
        return 0 if build.readback.get("ok", False) else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blst-training-data", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    release = sub.add_parser("release", help="step 7: training release (bucket I/O)")
    release.add_argument("--config-name", default="v3")
    release.add_argument("overrides", nargs="*", help="Hydra overrides")

    index = sub.add_parser("patch-index", help="step 8: patch index (bucket I/O)")
    index.add_argument("--config-name", default="patch_index_v3")
    index.add_argument("overrides", nargs="*", help="Hydra overrides")

    sub.add_parser("prebuilt-cache", add_help=False, help="prebuilt patch cache (see its -h)")
    sub.add_parser("validate", add_help=False, help="validate a release or patch index")

    args, rest = parser.parse_known_args(argv)
    if args.command == "prebuilt-cache":
        from blst.data.training.prebuilt import main as prebuilt_main

        return prebuilt_main(rest)
    if args.command == "validate":
        if "--patch-index" in rest:
            from blst.data.training.validate_index import main as validate_index_main

            return validate_index_main([a for a in rest if a != "--patch-index"])
        from blst.data.training.validate import main as validate_main

        return validate_main(rest)
    if rest:
        parser.error(f"unrecognised arguments: {' '.join(rest)}")
    if args.command == "release":
        return run_release(compose_config("training", args.config_name, args.overrides))
    return run_patch_index(compose_config("training", args.config_name, args.overrides))


if __name__ == "__main__":
    sys.exit(main())
