"""Write the ARD golden fixture with the OLD code (run under the old repository's venv).

The new ``blst.data`` ARD and selection code must compute what ``berlin_lst_downscaling.data``
computed. This script runs the old functions on the seeded synthetic cases of
``tests/golden/ard_inputs.py`` (Landsat QA bits and 30 m -> 100 m area-mean ST target,
Sentinel-2 reflectance scaling, SCL masking with cloud-shadow projection and mosaic,
ECOSTRESS masking, solar position, AOI coverage numbers, selection scoring) and stores every
result in ``tests/golden/data/ard_synthetic.npz`` for ``test_ard_parity.py``.

Usage (needs the old repository, read only):

    BLST_LEGACY_REPO=<old repo> <old repo>/.venv/bin/python tests/golden/legacy/make_ard_golden.py

Environment:
  BLST_LEGACY_REPO  checkout of the old working repository (required; nothing runs without it).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "ard_synthetic.npz"


def _load_inputs():
    spec = importlib.util.spec_from_file_location("ard_inputs", HERE.parent / "ard_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    legacy = os.environ.get("BLST_LEGACY_REPO")
    if not legacy:
        print("BLST_LEGACY_REPO is not set; refusing to run (it names the old repository).")
        return 2
    sys.path.insert(0, str(Path(legacy).expanduser() / "src"))

    from berlin_lst_downscaling.data.ard.aoi import compute_aoi_metrics
    from berlin_lst_downscaling.data.ard.contract import contract_for_source
    from berlin_lst_downscaling.data.ard.masking import (
        landsat_qa_to_clear_bits,
        mask_ecostress,
        mask_landsat_area_mean,
        mask_s2,
    )
    from berlin_lst_downscaling.data.ard.s2_mosaic import coverage_metrics, mosaic_s2_items
    from berlin_lst_downscaling.data.ard.s2_reflectance import (
        resolve_s2_reflectance_scale,
        scale_s2_digital_numbers,
    )
    from berlin_lst_downscaling.data.ard.solar_position import solar_position
    from berlin_lst_downscaling.data.selection.couple import couple_one_anchor
    from berlin_lst_downscaling.data.selection.s2_coverage import (
        footprint_missing_fraction,
        partition_by_footprint_gate,
    )

    api = SimpleNamespace(
        compute_aoi_metrics=compute_aoi_metrics,
        contract_for_source=contract_for_source,
        landsat_qa_to_clear_bits=landsat_qa_to_clear_bits,
        mask_ecostress=mask_ecostress,
        mask_landsat_area_mean=mask_landsat_area_mean,
        mask_s2=mask_s2,
        coverage_metrics=coverage_metrics,
        mosaic_s2_items=mosaic_s2_items,
        resolve_s2_reflectance_scale=resolve_s2_reflectance_scale,
        scale_s2_digital_numbers=scale_s2_digital_numbers,
        solar_position=solar_position,
        couple_one_anchor=couple_one_anchor,
        footprint_missing_fraction=footprint_missing_fraction,
        partition_by_footprint_gate=partition_by_footprint_gate,
    )
    out = _load_inputs().compute_all(api)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(out)} arrays)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
