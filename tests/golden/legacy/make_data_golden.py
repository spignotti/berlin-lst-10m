"""Write the data-steps golden fixture with the OLD code (run under the old repository's venv).

The new ``blst.data`` dynamic, features and training code must compute what
``berlin_lst_downscaling.data`` computed. This runs the old functions on the seeded synthetic
cases of ``tests/golden/data_inputs.py`` and stores the results in
``tests/golden/data/data_synthetic.npz`` for ``test_data_parity.py``.

Usage (needs the old repository, read only):

    BLST_LEGACY_REPO=<old repo> <old repo>/.venv/bin/python tests/golden/legacy/make_data_golden.py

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
OUT = HERE.parent / "data" / "data_synthetic.npz"


def main() -> int:
    legacy = os.environ.get("BLST_LEGACY_REPO")
    if not legacy:
        print("BLST_LEGACY_REPO is not set; refusing to run (it names the old repository).")
        return 2
    sys.path.insert(0, str(Path(legacy).expanduser() / "src"))

    spec = importlib.util.spec_from_file_location("data_inputs", HERE.parent / "data_inputs.py")
    inputs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inputs)

    api = inputs.make_api("berlin_lst_downscaling", legacy=True)
    out = inputs.compute_all(api)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(out)} arrays)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
