"""``blst-stadtstruktur``: the urban-structure evaluation layer (Umweltatlas 06.07/06.08).

- ``publish --release-dir DIR [--output-root URI]``: fetch the five vintages from the
  Berlin WFS, write source blocks, 100 m and 1,000 m share tables and the QA report
  (release ``stadtstruktur-v1``), and upload when ``--output-root`` is given and QA passes.
- ``review --release-dir DIR --manifest FILE --output-dir DIR``: the class review of
  that release (support, crosswalk, transitions, mixture, block sensitivity; grouping
  proposal B is the one the thesis uses).
- ``validate --release-dir DIR`` / ``validate --review-dir DIR``: read either back and
  check its contract.

The layer describes and stratifies; it is not a model input.
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_AOI = Path("data/boundaries/berlin_landesgrenze.geojson")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blst-stadtstruktur", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    pub = sub.add_parser("publish", help="build (and upload) the release")
    pub.add_argument("--release-dir", type=Path, required=True)
    pub.add_argument("--output-root", default="")
    pub.add_argument("--aoi", type=Path, default=DEFAULT_AOI)
    pub.add_argument("--vintages", default="2020,2021,2022,2023,2024")

    rev = sub.add_parser("review", help="class review of a local release")
    rev.add_argument("--release-dir", type=Path)
    rev.add_argument("--manifest", type=Path)
    rev.add_argument("--output-dir", type=Path, required=True)
    rev.add_argument("--aoi", type=Path, default=DEFAULT_AOI)
    rev.add_argument("--output-root", type=str)
    rev.add_argument("--upload-only", action="store_true")

    val = sub.add_parser("validate", help="read a release or a review back")
    group = val.add_mutually_exclusive_group(required=True)
    group.add_argument("--release-dir", type=Path)
    group.add_argument("--review-dir", type=Path)

    args = parser.parse_args(argv)
    if args.command == "publish":
        from blst.data.stadtstruktur.pipeline import build_release, upload_release

        years = [int(part) for part in args.vintages.split(",") if part]
        payload = build_release(args.release_dir, args.aoi, years)
        if args.output_root and payload["qa_pass"]:
            upload_release(args.release_dir, args.output_root)
        return 0 if payload["qa_pass"] else 1
    if args.command == "review":
        from blst.data.stadtstruktur.review import build, upload

        if args.upload_only:
            if not args.output_root:
                parser.error("--output-root is required with --upload-only")
            upload(args.output_dir, args.output_root)
            return 0
        if args.release_dir is None or args.manifest is None:
            parser.error("--release-dir and --manifest are required")
        build(args.release_dir, args.manifest, args.output_dir, args.aoi)
        if args.output_root:
            upload(args.output_dir, args.output_root)
        return 0
    from blst.data.stadtstruktur.validate import validate_release, validate_review

    if args.release_dir is not None:
        return validate_release(args.release_dir)
    return validate_review(args.review_dir)


if __name__ == "__main__":
    raise SystemExit(main())
