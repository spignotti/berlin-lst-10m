# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Download ERA5-Land 2026-08/09 with the pipeline's own downloader and upload to the v6 inference cache."""
from pathlib import Path
from berlin_lst_downscaling.data.dynamic.era5 import _download_era5_month, _decode_and_validate_monthly_era5
from berlin_lst_downscaling.data.dynamic.paths import era5_cache_path
from berlin_lst_downscaling.data.io.storage import atomic_upload
from berlin_lst_downscaling.data.io import exists
root = "gs://<data-bucket>/dynamic/inference/2026-v6"
for m in (8, 9):
    target = Path.home() / f"vertex-runs/inference/era5/era5_land_2026{m:02d}.nc"
    if not target.exists():
        _download_era5_month(2026, m, target)
    print("downloaded", target.name, target.stat().st_size)
    ds = _decode_and_validate_monthly_era5(target); tn = "time" if "time" in ds.coords else "valid_time"; tv = ds[tn].values; print("time", str(tv[0])[:13], str(tv[-1])[:13], len(tv), sorted(ds.data_vars))
    print("validated", target.name)
    dst = era5_cache_path(root, 2026, m)
    if not exists(dst):
        atomic_upload(target, dst, overwrite=False)
    print("uploaded", dst)
