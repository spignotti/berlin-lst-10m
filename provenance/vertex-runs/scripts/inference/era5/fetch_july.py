# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Download a complete ERA5-Land 2026-07 locally (no upload) and check its hours."""
from pathlib import Path
from berlin_lst_downscaling.data.dynamic.era5 import _download_era5_month, _decode_and_validate_monthly_era5
target = Path.home() / "vertex-runs/inference/era5/complete/era5_land_202607.nc"
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    _download_era5_month(2026, 7, target)
ds = _decode_and_validate_monthly_era5(target)
tn = "time" if "time" in ds.coords else "valid_time"
tv = ds[tn].values
print("july", str(tv[0])[:13], str(tv[-1])[:13], len(tv), target.stat().st_size)
