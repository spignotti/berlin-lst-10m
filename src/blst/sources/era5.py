"""ERA5-Land hourly fields from the Copernicus Climate Data Store (cdsapi)."""

import calendar
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import xarray as xr
from rasterio.warp import transform_bounds

from blst.sources.cache import fetch

if TYPE_CHECKING:
    from blst.settings import Settings

VARIABLES = (
    "2m_temperature",
    "surface_solar_radiation_downwards",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation",
)
HALO_DEG = 0.1  # one ERA5-Land cell around the area, so that bilinear values at its edge exist


def month(cfg: "Settings", year: int, month: int) -> Path:
    """NetCDF of all VARIABLES, every hour of one month, over the weather area.

    Credentials come from CDSAPI_URL and CDSAPI_KEY (or ~/.cdsapirc).
    """

    def download(target: Path) -> None:
        import cdsapi

        west, south, east, north = transform_bounds(
            cfg.grid.crs, "EPSG:4326", *cfg.weather.bounds, densify_pts=21
        )
        request = {
            "variable": list(VARIABLES),
            "year": f"{year}",
            "month": f"{month:02d}",
            "day": [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)],
            "time": [f"{h:02d}:00" for h in range(24)],
            "area": [north + HALO_DEG, west - HALO_DEG, south - HALO_DEG, east + HALO_DEG],
            "data_format": "netcdf",
            "download_format": "zip",
        }
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            archive = Path(tmp) / "era5.zip"
            cdsapi.Client().retrieve("reanalysis-era5-land", request, str(archive))
            # One file per kind of variable (instantaneous, accumulated), joined into one.
            with zipfile.ZipFile(archive) as z:
                files = [z.extract(n, tmp) for n in z.namelist() if n.endswith(".nc")]
            with xr.merge([xr.open_dataset(f) for f in files], compat="override") as ds:
                ds.load().to_netcdf(target, format="NETCDF4", engine="netcdf4")

    return fetch(cfg, f"era5/{year}-{month:02d}.nc", download)
