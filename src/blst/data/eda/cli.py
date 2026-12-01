"""``blst-eda``: the training-data EDA (predictor analysis, thesis chapter 3.3).

- ``run --output-dir DIR``: scan the published training release (``training/v3``, features
  ``v6``) and write the descriptive tables, ``summary.json`` and per-scene observations.
  ``--tables-only`` writes only the tables that need no raster; ``--upload-uri`` copies the
  finished directory, ``--upload-only`` copies an existing one.
- ``validate --eda-dir DIR``: read a finished directory back and check its contract;
  ``--self-check`` runs only the offline numeric rules.

The 2025 test split is closed. ``run`` and ``validate`` read nothing of it unless
``--evaluate-test`` is given (off by default, like ``evaluate_test`` for ``blst-train``).
Data paths come from ``BLST_DATA_ROOT`` unless a root is given.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path


def _fail(messages: list[str]) -> int:
    for message in messages:
        print(f"FAIL {message}")
    print(f"{len(messages)} failure(s)")
    return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="blst-eda", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="build the EDA tables")
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--training-root")
    run.add_argument("--features-root")
    run.add_argument("--stadtstruktur-root")
    run.add_argument("--patch-index-root")
    run.add_argument("--v3-manifest")
    run.add_argument("--aoi-mask")
    run.add_argument("--release-id")
    run.add_argument("--tables-only", action="store_true")
    run.add_argument("--upload-uri", default="")
    run.add_argument("--upload-only", action="store_true")
    run.add_argument(
        "--evaluate-test",
        action="store_true",
        help="opt in to the 2025 test split (default: closed, nothing of it is read)",
    )

    val = sub.add_parser("validate", help="check a finished EDA directory")
    val.add_argument("--eda-dir", type=Path)
    val.add_argument("--manifest", default="", help="training manifest URI (default: from root)")
    val.add_argument("--training-root")
    val.add_argument("--self-check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        from blst.data.eda.pipeline import RunOptions, run
        from blst.data.eda.rules import RELEASE_ID, Roots

        defaults = Roots.default()
        roots = replace(
            defaults,
            training=args.training_root or defaults.training,
            features=args.features_root or defaults.features,
            stadtstruktur=args.stadtstruktur_root or defaults.stadtstruktur,
            patch_index=args.patch_index_root or defaults.patch_index,
            v3_manifest=args.v3_manifest or defaults.v3_manifest,
            aoi_mask=args.aoi_mask or defaults.aoi_mask,
        )
        run(
            RunOptions(
                output_dir=args.output_dir,
                roots=roots,
                release_id=args.release_id or RELEASE_ID,
                evaluate_test=args.evaluate_test,
                tables_only=args.tables_only,
                upload_uri=args.upload_uri,
                upload_only=args.upload_only,
            )
        )
        return 0

    from blst.data.eda.frames import frames_self_check
    from blst.data.eda.rules import RELEASE_ID, Roots
    from blst.data.eda.stats import self_check
    from blst.data.eda.validate import validate

    if args.self_check or args.eda_dir is None:
        failures = [*self_check(), *frames_self_check()]
        if failures:
            return _fail(failures)
        print("GO eda self-check")
        if args.eda_dir is None:
            return 0
    training_root = args.training_root or Roots.default().training
    manifest = args.manifest or f"{training_root.rstrip('/')}/manifest.parquet"
    failures = validate(args.eda_dir, manifest, training_root)
    if failures:
        return _fail(failures)
    print(f"GO {RELEASE_ID}: {args.eda_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
