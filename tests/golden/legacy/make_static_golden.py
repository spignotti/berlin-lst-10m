"""Write the static-data golden fixture with the OLD code (run under the old repository's venv).

The new ``blst.data.static`` code (LoD2 morphology, DSMs, horizons, SVF, imperviousness, canopy
cover, config hashes) must compute what ``berlin_lst_downscaling.data.secondary`` computed. This
script runs the old functions on the seeded synthetic cases of ``tests/golden/static_inputs.py``
and on a crop of the real 10 m AOI mask, and stores every result in
``tests/golden/data/static_synthetic.npz`` for ``test_static_parity.py``.

Usage (needs the old repository, read only):

    BLST_LEGACY_REPO=<old repo> <old repo>/.venv/bin/python tests/golden/legacy/make_static_golden.py

Environment:
  BLST_LEGACY_REPO  checkout of the old working repository (required; nothing runs without it).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "static_synthetic.npz"
PLACEHOLDER_ROOT = "gs://YOUR-BUCKET"
CROP = 40  # side of the real-input crop in 10 m cells


def _load_inputs():
    spec = importlib.util.spec_from_file_location("static_inputs", HERE.parent / "static_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _real_crop(repo: Path) -> tuple[np.ndarray, np.ndarray]:
    """A CROP x CROP window of the real AOI mask on the Berlin boundary, plus the file's geometry."""
    import rasterio

    with rasterio.open(repo / "data" / "boundaries" / "aoi_10m.tif") as src:
        full = src.read(1)
        geometry = np.array(
            [*src.transform.to_gdal(), src.width, src.height, src.crs.to_epsg()], dtype=np.float64
        )
    inside = full > 0
    edge = inside & ~np.roll(inside, 1, axis=1)  # western boundary pixels
    rows, cols = np.nonzero(edge)
    pick = len(rows) // 2
    r0 = int(rows[pick]) - CROP // 2
    c0 = int(cols[pick]) - CROP // 2
    crop = full[r0 : r0 + CROP, c0 : c0 + CROP].astype(np.uint8)
    assert crop.shape == (CROP, CROP) and 0 < crop.mean() < 1
    return crop, geometry


def main() -> int:
    legacy = os.environ.get("BLST_LEGACY_REPO")
    if not legacy:
        print("BLST_LEGACY_REPO is not set; refusing to run (it names the old repository).")
        return 2
    repo = Path(legacy).expanduser()
    sys.path.insert(0, str(repo / "src"))

    inputs = _load_inputs()
    api = inputs.make_api("berlin_lst_downscaling.data.secondary")

    # The old constant names the real bucket and is part of the imperviousness config hash.
    # The new code builds it from $BLST_DATA_ROOT (placeholder when unset): hash the old code
    # with the same placeholder root so both sides see the same string.
    from berlin_lst_downscaling.common.grid import canon_grid_10m
    from berlin_lst_downscaling.data.secondary import imperviousness as imp

    path = imp.BLOCKS_SOURCE_URI.removeprefix("gs://").split("/", 1)[1]
    imp.BLOCKS_SOURCE_URI = f"{PLACEHOLDER_ROOT}/{path}"

    crop, geometry = _real_crop(repo)
    out = inputs.compute_all(api, real_aoi=crop)
    out["real_aoi_crop"] = crop
    out["real_aoi_geometry"] = geometry
    g = canon_grid_10m()
    out["canon_grid"] = np.array([*g.transform.to_gdal(), g.shape.x, g.shape.y], dtype=np.float64)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(out)} arrays)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
