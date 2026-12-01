"""``blst-evaluate``: validation-only evaluation of the archived per-patch exports.

Subcommands (every one reads validation exports only; the paths default to the archive named
by ``$BLST_ARCHIVE``, else ``~/vertex-runs``):

- ``rescore``: GPU job that re-scores the 27 matrix checkpoints on validation 2024 and writes
  the per-patch exports.
- ``compare``: paired scene bootstrap of two arms (the thesis's ``analyze_scene_bootstrap``).
- ``pairs`` / ``summary`` / ``pairs-summary``: the validation-2024 pair families A/B/C/K, the
  verdict table and the full-precision summary.
- ``holdout``: spatial holdout evaluation (strata, G, K, baselines) and, with ``--fold-export``
  or ``--archive cv5``, the cv5 cross-validation with the out-of-fold summary.
- ``epoch-curve``: checkpoint-selection optimism from the retained ``epoch_metrics.json`` files.
- ``cells``: job that scores selected matrix checkpoints on validation 2024 and writes the
  per-cell exports (signed 100 m errors on the grid).
- ``spatial-error``: exploratory spatial error analysis of validation runs (scene bias,
  Moran's I, urban-structure groups, per-scene table, random-forest stage pair).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from blst.evaluate import archive


def _add_compare(sub: argparse._SubParsersAction) -> None:
    from blst.evaluate.bootstrap import METRICS

    p = sub.add_parser("compare", help="paired scene bootstrap between two arms")
    arm_help = (
        "three seed exports, or one export of a single-run reference arm (baseline or "
        "random forest), which is replicated against each seed of the other arm"
    )
    p.add_argument("--arm-a", nargs="+", type=Path, required=True, metavar="FILE", help=arm_help)
    p.add_argument("--arm-b", nargs="+", type=Path, required=True, metavar="FILE", help=arm_help)
    p.add_argument("--metric", choices=METRICS, default="mae_100m")
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--allow-scene-mismatch", action="store_true")
    p.add_argument("--overpass-sensitivity", action="store_true")
    p.add_argument("--output-prefix", type=Path, required=True)
    p.set_defaults(func=_run_compare)


def _run_compare(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate.bootstrap import (
        SceneBootstrapError,
        compare_arms,
        load_patch_exports,
        render_markdown,
        write_outputs,
    )

    for flag, files in (("--arm-a", args.arm_a), ("--arm-b", args.arm_b)):
        if len(files) not in (1, 3):
            parser.error(f"{flag} takes 3 seed exports or 1 reference export, got {len(files)}")
    prefix: Path = args.output_prefix
    outs = {
        (prefix.parent / (prefix.name + ".json")).resolve(),
        (prefix.parent / (prefix.name + ".md")).resolve(),
    }
    if outs & {Path(p).resolve() for p in [*args.arm_a, *args.arm_b]}:
        print("error: output path collides with an input file", file=sys.stderr)
        return 2
    try:
        result = compare_arms(
            load_patch_exports(args.arm_a, split="validation"),
            load_patch_exports(args.arm_b, split="validation"),
            metric=args.metric,
            n_bootstrap=args.n_bootstrap,
            rng_seed=args.rng_seed,
            allow_scene_mismatch=args.allow_scene_mismatch,
            overpass_sensitivity=args.overpass_sensitivity,
        )
        write_outputs(result, prefix)
    except (SceneBootstrapError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(render_markdown(result))
    return 0


def _add_pairs(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("pairs", help="run the validation-2024 pair families A/B/C/K")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--archive", type=Path, default=None, help="archive root (default: env)")
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--rng-seed", type=int, default=0)
    p.set_defaults(func=_run_pairs)

    p = sub.add_parser("summary", help="verdict table of the pairs written by `pairs`")
    p.add_argument("--pairs-dir", type=Path, required=True)
    p.set_defaults(func=_run_summary)

    p = sub.add_parser("pairs-summary", help="full-precision pairs-summary.json")
    p.add_argument("--pairs-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=_run_pairs_summary)


def _run_pairs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate import val2024

    val2024.run_pairs(
        args.output_dir,
        root=args.archive,
        n_bootstrap=args.n_bootstrap,
        rng_seed=args.rng_seed,
    )
    return 0


def _run_summary(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate import val2024

    print(val2024.summary_table(args.pairs_dir))
    return 0


def _run_pairs_summary(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate import val2024

    result = val2024.write_pairs_summary(args.pairs_dir, args.output)
    print("differences to note table:", result["differences_to_note"] or "none")
    return 0


def _add_holdout(sub: argparse._SubParsersAction) -> None:
    from blst.evaluate.holdout import N_BOOTSTRAP, RNG_SEED

    p = sub.add_parser("holdout", help="spatial holdout evaluation and cv5")
    p.add_argument("--assignment", default="v1", help="assignment version or .json path")
    p.add_argument("--matrix-export", nargs="+", type=Path, default=[], metavar="FILE")
    p.add_argument("--holdout-export", nargs="+", type=Path, default=[], metavar="FILE")
    p.add_argument("--baseline-export", nargs="+", type=Path, default=[], metavar="FILE")
    p.add_argument("--overpass-sensitivity", action="store_true")
    p.add_argument(
        "--fold-export",
        nargs="+",
        action="append",
        default=[],
        metavar=("FOLD", "FILE"),
        help="cross-validation: a fold (cv5-fold0 ... cv5-fold4) followed by its holdout exports",
    )
    p.add_argument(
        "--archive",
        choices=("all-arms", "baselines", "cv5"),
        default=None,
        help="take the inputs from the archive: all-arms (matrix + holdout exports), baselines "
        "(plus naive and random-forest stages 1 and 4), cv5 (L1/L4 seed 0 and the five folds)",
    )
    p.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    p.add_argument("--rng-seed", type=int, default=RNG_SEED)
    p.add_argument("--output-prefix", type=Path, required=True)
    p.set_defaults(func=_run_holdout)


def _by_arm(runs):
    grouped: dict[str, list] = {}
    for run in sorted(runs, key=lambda r: (r.arm, str(r.seed))):
        grouped.setdefault(run.arm, []).append(run)
    return grouped


def _apply_archive(args: argparse.Namespace) -> None:
    if args.archive is None:
        return
    if args.matrix_export or args.holdout_export or args.baseline_export or args.fold_export:
        raise ValueError("--archive replaces the export arguments; pass one of them")
    if args.archive == "cv5":
        args.matrix_export = [archive.matrix_export(arm, 0) for arm in ("L1", "L4")]
        args.fold_export = [
            [f"cv5-fold{k}", *archive.cv_fold_exports(k)]
            for k in range(5)
            if archive.cv_fold_exports(k)
        ]
        return
    args.matrix_export = archive.all_matrix_exports()
    args.holdout_export = archive.all_holdout_exports()
    if args.archive == "baselines":
        args.baseline_export = [
            archive.naive_export(),
            archive.spatial_random_forest_export(1),
            archive.spatial_random_forest_export(4),
        ]


def _run_holdout(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate.bootstrap import SceneBootstrapError
    from blst.evaluate.holdout import (
        ARCHIVED_ASSIGNMENT_SHA256,
        SpatialHoldoutEvalError,
        evaluate,
        evaluate_cv,
        load_fold_runs,
        load_runs,
        render_cv_markdown,
        render_markdown,
        write_outputs,
    )
    from blst.model.spatial_holdout import (
        SPATIAL_HOLDOUT_CV_ASSIGNMENTS,
        SpatialHoldoutError,
        load_assignment,
        resolve_assignment_path,
    )

    try:
        _apply_archive(args)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.matrix_export:
        parser.error("give --matrix-export or --archive")
    if args.fold_export and args.holdout_export:
        parser.error("--fold-export replaces --holdout-export; pass one of them")
    if args.fold_export and args.baseline_export:
        parser.error("--baseline-export is not part of the cross-validation")
    try:
        if args.fold_export:
            by_fold: dict[str, dict[str, list]] = {}
            for fold, *files in args.fold_export:
                if fold not in SPATIAL_HOLDOUT_CV_ASSIGNMENTS:
                    raise SpatialHoldoutEvalError(
                        f"unknown fold {fold!r}; expected one of "
                        f"{list(SPATIAL_HOLDOUT_CV_ASSIGNMENTS)}"
                    )
                if fold in by_fold or not files:
                    raise SpatialHoldoutEvalError(
                        f"fold {fold!r} is given twice or without exports"
                    )
                by_fold[fold] = _by_arm(load_fold_runs([Path(f) for f in files]))
            result = evaluate_cv(
                {
                    name: load_assignment(resolve_assignment_path(name))
                    for name in SPATIAL_HOLDOUT_CV_ASSIGNMENTS
                },
                matrix=_by_arm(load_runs(args.matrix_export)),
                holdout=by_fold,
                fold_sha256=ARCHIVED_ASSIGNMENT_SHA256,
                n_bootstrap=args.n_bootstrap,
                rng_seed=args.rng_seed,
                overpass_sensitivity=args.overpass_sensitivity,
            )
            text = render_cv_markdown(result)
        else:
            assignment = load_assignment(resolve_assignment_path(args.assignment))
            result = evaluate(
                assignment,
                matrix=_by_arm(load_runs(args.matrix_export)),
                holdout=_by_arm(load_runs(args.holdout_export)) if args.holdout_export else None,
                baselines=(
                    _by_arm(load_runs(args.baseline_export)) if args.baseline_export else None
                ),
                n_bootstrap=args.n_bootstrap,
                rng_seed=args.rng_seed,
                overpass_sensitivity=args.overpass_sensitivity,
            )
            text = render_markdown(result)
    except (
        SceneBootstrapError,
        SpatialHoldoutEvalError,
        SpatialHoldoutError,
        FileNotFoundError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    json_path, md_path = write_outputs(result, args.output_prefix)
    print(text)
    print(f"wrote {json_path} and {md_path}")
    return 0


def _add_epoch_curve(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("epoch-curve", help="best / last / mean(36-40) validation MAE per arm")
    p.add_argument("source", nargs="?", type=Path, help="one epoch_metrics file: print its curve")
    for flag in ("--arm", "--holdout-arm"):
        p.add_argument(flag, nargs="+", action="append", default=[], metavar=("LABEL", "FILE"))
    p.add_argument(
        "--archive",
        action="store_true",
        help="report the nine matrix arms (matrix and holdout runs) from the archive",
    )
    p.set_defaults(func=_run_epoch_curve)


def _run_epoch_curve(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate import epoch_curve

    try:
        if args.archive:
            if args.source or args.arm or args.holdout_arm:
                parser.error("--archive replaces the other arguments")
            for arm in archive.ARMS:
                label = arm.upper()
                reports = {
                    label: [str(p) for p in archive.epoch_metrics_matrix(arm)],
                    f"{label}-holdout": [str(p) for p in archive.epoch_metrics_holdout(arm)],
                }
                print(epoch_curve.optimism_report(reports, {f"{label}-holdout"}))
            return 0
        if args.arm or args.holdout_arm:
            if args.source:
                parser.error("a source and --arm/--holdout-arm are different modes")
            labelled = [(*spec, False) for spec in args.arm] + [
                (*spec, True) for spec in args.holdout_arm
            ]
            arms: dict[str, list[str]] = {}
            for label, *files, _is_holdout in labelled:
                if not files or label in arms:
                    parser.error(f"arm {label!r} needs files and may be given once")
                arms[label] = files
            holdout = {label for label, *_f, is_holdout in labelled if is_holdout}
            print(epoch_curve.optimism_report(arms, holdout))
            return 0
        if not args.source:
            parser.error("give a source, or --arm / --holdout-arm / --archive")
        print(epoch_curve.curve_table(epoch_curve.read_curve(args.source)))
    except (OSError, ValueError) as exc:
        print(f"error: cannot summarise the epoch curves: {exc}", file=sys.stderr)
        return 1
    return 0


def _add_rescore(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("rescore", help="GPU job: re-score the 27 checkpoints on validation 2024")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument(
        "--checkpoint-root", required=True, help="dir or gs:// prefix of <label>/best.ckpt"
    )
    p.add_argument(
        "--export-root", required=True, help="dir or gs:// prefix for exports + manifest"
    )
    p.add_argument("--source-sha", required=True, help="40-hex code commit of this job")
    p.add_argument("--image-digest", default=None, help="sha256:<64 hex> of the job image, if any")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--no-upload",
        action="store_true",
        help="keep exports and manifest under --output-root only",
    )
    p.set_defaults(func=_run_rescore)


def _run_rescore(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate.rescore import run_rescore

    run_rescore(
        output_root=args.output_root,
        checkpoint_root=args.checkpoint_root,
        export_root=args.export_root,
        source_sha=args.source_sha,
        image_digest=args.image_digest,
        device=args.device,
        upload=not args.no_upload,
    )
    return 0


def _add_cells(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("cells", help="score matrix checkpoints into per-cell validation exports")
    p.add_argument("--run-labels", nargs="+", required=True, metavar="LABEL")
    p.add_argument(
        "--checkpoint-root", required=True, help="dir or gs:// prefix of <label>/best.ckpt"
    )
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.set_defaults(func=_run_cells)


def _run_cells(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate.cells import run_cell_export

    run_cell_export(
        run_labels=args.run_labels,
        checkpoint_root=args.checkpoint_root,
        output_root=args.output_root,
        device=args.device,
    )
    return 0


def _add_spatial_error(sub: argparse._SubParsersAction) -> None:
    from blst.evaluate import spatial_error as se

    p = sub.add_parser(
        "spatial-error",
        help="exploratory spatial error analysis of validation runs from existing exports",
        description=(
            "Reads local validation exports only. Per-patch exports "
            "<patch-export-root>/<label>/eval_validation_patches.parquet give the per-scene "
            "table of A - B; per-cell exports <cell-export-root>/<label>/"
            "eval_validation_cells.parquet give scene bias, Moran's I and, with "
            "--stadtstruktur-shares, the urban-structure groups; --reference-a/-b give the "
            "paired scene bootstrap between two single-run references. Steps whose inputs "
            "are missing are listed as skipped."
        ),
    )
    p.add_argument("--run-labels", nargs="+", required=True, metavar="LABEL")
    p.add_argument("--arm-a", required=True, help="arm A of the paired difference A - B")
    p.add_argument("--arm-b", required=True, help="arm B of the paired difference A - B")
    p.add_argument("--patch-export-root", type=Path)
    p.add_argument("--cell-export-root", type=Path)
    p.add_argument(
        "--stadtstruktur-shares",
        type=Path,
        help="local copy of evaluation/stadtstruktur/v1/grid/100m/<vintage>/shares.parquet",
    )
    p.add_argument(
        "--scene-properties",
        type=Path,
        help="local copy of evaluation/eda/v3/tables/lst_distribution.parquet",
    )
    p.add_argument("--reference-a", type=Path, help="single-run per-patch export, arm A")
    p.add_argument("--reference-b", type=Path, help="single-run per-patch export, arm B")
    p.add_argument("--n-bootstrap", type=int, default=se.DEFAULT_N_BOOTSTRAP)
    p.add_argument("--rng-seed", type=int, default=se.DEFAULT_RNG_SEED)
    p.add_argument(
        "--min-effective-cells",
        type=float,
        default=se.DEFAULT_MIN_EFFECTIVE_CELLS,
        help="minimum summed group weight for a scene to count for a group",
    )
    p.add_argument(
        "--min-scenes",
        type=int,
        default=se.DEFAULT_MIN_SCENES,
        help="minimum supported scenes for a group interval",
    )
    p.add_argument("--share-column", choices=se.SHARE_COLUMNS, default=se.DEFAULT_SHARE_COLUMN)
    p.add_argument(
        "--min-share",
        type=float,
        default=se.DEFAULT_MIN_SHARE,
        help="drop a group in a cell below this share (0 keeps every mixed cell)",
    )
    p.add_argument(
        "--moran-neighbourhood", choices=se.NEIGHBOURHOODS, default=se.DEFAULT_NEIGHBOURHOOD
    )
    p.add_argument("--moran-weights", choices=se.MORAN_WEIGHTS, default=se.DEFAULT_MORAN_WEIGHTS)
    p.add_argument("--output-dir", type=Path, required=True)
    p.set_defaults(func=_run_spatial_error)


def _run_spatial_error(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from blst.evaluate import spatial_error as se
    from blst.evaluate.bootstrap import SceneBootstrapError

    if (args.reference_a is None) != (args.reference_b is None):
        parser.error("--reference-a and --reference-b go together")
    config = se.AnalysisConfig(
        run_labels=tuple(args.run_labels),
        arm_a=args.arm_a,
        arm_b=args.arm_b,
        patch_export_root=args.patch_export_root,
        cell_export_root=args.cell_export_root,
        stadtstruktur_shares=args.stadtstruktur_shares,
        scene_properties=args.scene_properties,
        reference_a=args.reference_a,
        reference_b=args.reference_b,
        n_bootstrap=args.n_bootstrap,
        rng_seed=args.rng_seed,
        min_effective_cells=args.min_effective_cells,
        min_scenes=args.min_scenes,
        share_column=args.share_column,
        min_share=args.min_share,
        neighbourhood=args.moran_neighbourhood,
        moran_weights=args.moran_weights,
    )
    try:
        report = se.run_analysis(config)
        se.write_outputs(report, args.output_dir)
    except (se.SpatialErrorError, SceneBootstrapError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(se.render_markdown(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="blst-evaluate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    _add_rescore(sub)
    _add_compare(sub)
    _add_pairs(sub)
    _add_holdout(sub)
    _add_epoch_curve(sub)
    _add_cells(sub)
    _add_spatial_error(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args, parser))


if __name__ == "__main__":
    raise SystemExit(main())
