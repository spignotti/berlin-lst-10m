"""``blst-select``: step 1, scene selection and Landsat/Sentinel-2 coupling (manifest v4).

Subcommands
-----------
``build``     compose a ``configs/selection`` config and write the manifest bundle
              (``manifest.parquet``, ``pairings.parquet``, ``manifest_report.json``) to its
              ``output_root``. Needs Planetary Computer access; this is the real chain.
``validate``  check a written bundle (``--resolve-upstream`` also resolves every STAC item).

Step 1 of the final process uses ``--config-name full_2017_2026_v4``; the 2026 inference
selection uses ``inference_2026_v4``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from uuid import uuid4

from omegaconf import DictConfig

from blst.config import compose_config
from blst.io import RunLogSession

_logger = logging.getLogger(__name__)

DEFAULT_CONFIG_NAME = "full_2017_2026_v4"


def run_build(cfg: DictConfig) -> int:
    """Run selection for a composed config inside a run-log session."""
    from blst.data.select.pipeline import run_couple

    output_root = cfg.get("output_root")
    if not output_root:
        raise SystemExit("output_root is required (immutable bundle root, override per run)")
    run_id = uuid4().hex[:8]
    level = getattr(logging, str(cfg.get("logging_level", "INFO")).upper(), logging.INFO)
    with RunLogSession(str(output_root), pipeline="selection", run_id=run_id, level=level):
        return run_couple(cfg)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blst-select", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build the manifest bundle (network)")
    build.add_argument("--config-name", default=DEFAULT_CONFIG_NAME)
    build.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. output_root=...")

    validate = sub.add_parser("validate", help="validate a written manifest bundle")
    validate.add_argument("--manifest", required=True, help="path or gs:// URI of manifest.parquet")
    validate.add_argument("--resolve-upstream", action="store_true", help="resolve STAC items")

    args = parser.parse_args(argv)
    if args.command == "build":
        return run_build(compose_config("selection", args.config_name, args.overrides))

    from blst.data.select.check import validate_bundle

    return validate_bundle(args.manifest, resolve_upstream=args.resolve_upstream)


if __name__ == "__main__":
    raise SystemExit(main())
