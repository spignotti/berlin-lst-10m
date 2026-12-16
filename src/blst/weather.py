"""3.5 Four ERA5-Land values per overpass: overpasses, raw/ ERA5 -> weather.parquet.

Each value is derived on the native 0.1 degree grid, interpolated bilinearly to the 100 m cells
inside Berlin (the whole city, also in the demo) and averaged over them.
"""

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox
from rasterio.warp import transform

from blst import landsat, report
from blst.narrate import step
from blst.paths import WEATHER_COLUMNS
from blst.sources import era5, geoportal

if TYPE_CHECKING:
    from blst.settings import Settings

TIME = "valid_time"


def overpass_hour(when: datetime) -> np.datetime64:
    """The UTC hour nearest to an acquisition time (half past rounds up), timezone-naive."""
    ts = pd.Timestamp(when)
    ts = ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts
    return np.datetime64((ts + pd.Timedelta(minutes=30)).floor("h"), "h")


def join(months: list[xr.Dataset]) -> xr.Dataset:
    """Hours of consecutive months as one dataset, joined whole before any differencing."""
    return xr.concat(months, dim=TIME).sortby(TIME)


def hourly(accumulated: xr.DataArray) -> xr.DataArray:
    """Amounts per hour from ERA5-Land accumulations since 00 UTC; drops the first step.

    The 01 UTC value is the first hour of its day; every other hour is the difference to the
    hour before (00 UTC closes the previous day).
    """
    first_hour = accumulated[TIME].dt.hour[1:] == 1
    return xr.where(first_hour, accumulated[1:], accumulated.diff(TIME))


def before(ds: xr.Dataset, hour: np.datetime64, hours: int) -> xr.Dataset:
    """The steps from `hours` before an hour up to it. Raises if any of them is missing."""
    if hour not in ds[TIME].values:
        raise ValueError(f"ERA5 has no step at the overpass hour {hour}")
    window = ds.sel({TIME: slice(hour - np.timedelta64(hours, "h"), hour)})
    steps = np.diff(window[TIME].values.astype("datetime64[h]").astype(int))
    if window.sizes[TIME] != hours + 1 or (steps != 1).any():
        raise ValueError(f"ERA5 covers {window.sizes[TIME] - 1} of the {hours} hours before {hour}")
    return window


def derive(ds: xr.Dataset, hour: np.datetime64, precip_hours: int) -> dict:
    """The four weather fields on the native grid for one overpass hour.

    t2m (K), ssrd (W m-2, the hour ending at the overpass) and wind (m s-1) at the overpass,
    precip_48h (mm, sum of the precip_hours before).
    """
    window = before(ds, hour, precip_hours)
    ssrd = hourly(window["ssrd"]) / 3600.0
    precip = hourly(window["tp"]).clip(min=0) * 1000.0  # small negatives from differencing
    now = window.sel({TIME: hour})
    return {
        "t2m": now["t2m"],
        "ssrd": ssrd.sel({TIME: hour}),
        "wind": np.hypot(now["u10"], now["v10"]),
        "precip_48h": precip.sum(TIME),
    }


@lru_cache
def city_points(boundary: Path, bounds: tuple, res: int, crs: str) -> tuple[list, list]:
    """Longitude and latitude of the centres of the cells of the bounds inside Berlin."""
    west, south, east, north = bounds
    shape = (round((north - south) / res), round((east - west) / res))
    box = GeoBox(shape, Affine(res, 0, west, 0, -res, north), crs)
    row, col = np.nonzero(landsat.inside_boundary(boundary, box))
    return tuple(transform(crs, "EPSG:4326", west + (col + 0.5) * res, north - (row + 0.5) * res))


def area_mean(cfg: "Settings", field: xr.DataArray) -> float:
    """Mean of the field, bilinear at the centres of the 100 m cells inside Berlin."""
    g = cfg.grid
    lon, lat = city_points(geoportal.boundary(cfg), tuple(cfg.weather.bounds), g.cell_m, g.crs)
    points = {"latitude": xr.DataArray(lat, dims="p"), "longitude": xr.DataArray(lon, dims="p")}
    values = field.sortby(["latitude", "longitude"]).interp(points).values
    if np.isnan(values).all():
        raise ValueError("ERA5 field has no value over the weather area")
    return float(np.nanmean(values))


def _open(cfg: "Settings", year: int, month: int) -> xr.Dataset:
    ds = xr.open_dataset(era5.month(cfg, year, month))
    ds = ds.rename({"time": TIME}) if "time" in ds.dims else ds
    return ds[["t2m", "u10", "v10", "ssrd", "tp"]]


def load(cfg: "Settings", hour: np.datetime64, hours: int, months: dict) -> xr.Dataset:
    """The ERA5 months that hold the hours before an hour; months caches the opened ones."""
    first = hour - np.timedelta64(hours, "h")
    needed = sorted({(t.year, t.month) for t in pd.to_datetime([first, hour])})
    for key in needed:
        if key not in months:
            months[key] = _open(cfg, *key).load()
    return join([months[k] for k in needed])


def at(cfg: "Settings", when: datetime, months: dict) -> dict[str, float]:
    """The four values at an acquisition time; months caches the opened ERA5 months."""
    hour, hours = overpass_hour(when), cfg.weather.precip_hours
    fields = derive(load(cfg, hour, hours, months), hour, hours)
    return {k: area_mean(cfg, v) for k, v in fields.items()}


def run(cfg: "Settings", force: bool = False) -> None:
    """One row of WEATHER_COLUMNS per overpass."""
    overpasses = pd.read_parquet(cfg.paths.overpasses)
    if overpasses.empty:
        raise ValueError(f"{cfg.paths.overpasses} has no overpass")
    path = cfg.paths.weather
    if report.done(cfg, "weather", force):
        return
    months: dict[tuple[int, int], xr.Dataset] = {}
    rows = []
    for op in overpasses.sort_values("datetime_utc").itertuples():
        rows.append({"overpass": op.overpass} | at(cfg, op.datetime_utc, months))
        w = rows[-1]
        step(
            f"{op.overpass} {overpass_hour(op.datetime_utc)}: air {w['t2m']:.1f} K, radiation "
            f"{w['ssrd']:.0f} W/m2, wind {w['wind']:.1f} m/s, rain of 48 h "
            f"{w['precip_48h']:.1f} mm"
        )
    table = pd.DataFrame(rows, columns=list(WEATHER_COLUMNS))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    counts = {"overpasses": len(table), "months": len(months)}
    for name in WEATHER_COLUMNS[1:]:
        counts[name] = {
            k: round(float(getattr(table[name], k)()), 3) for k in ("min", "median", "max")
        }
    report.write(cfg, "weather", counts)
