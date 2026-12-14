"""ERA5 weather: exact overpass hour, the full window before it, the month boundary."""

from datetime import UTC, datetime

import numpy as np
import pytest
import xarray as xr

from blst.weather import derive, join, overpass_hour

PRECIP, MEAN = 48, 72


def month(hours: int, start: str = "2026-07-01T00") -> xr.Dataset:
    """Constant weather: 100 W m-2 and 0.1 mm of rain every hour, accumulated since 00 UTC."""
    times = np.arange(np.datetime64(start), np.datetime64(start) + hours, np.timedelta64(1, "h"))
    shape = (len(times), 2, 3)
    rng = np.random.default_rng(0)
    # hours since the last 00 UTC; 00 UTC itself closes the day before with 24
    since_midnight = (times.astype("datetime64[h]").astype(int) - 1) % 24 + 1
    accumulated = np.broadcast_to(since_midnight[:, None, None], shape)
    data = {
        "t2m": 290 + rng.random(shape),
        "u10": np.full(shape, 3.0),
        "v10": np.full(shape, 4.0),
        "ssrd": accumulated * 3600.0 * 100,
        "tp": accumulated * 1e-4,
    }
    return xr.Dataset(
        {
            k: (("valid_time", "latitude", "longitude"), v.astype("float32"))
            for k, v in data.items()
        },
        coords={"valid_time": times, "latitude": [52.6, 52.5], "longitude": [13.2, 13.3, 13.4]},
    )


def test_exact_hour_present_derives_fields():
    fields = derive(month(24 * 10), np.datetime64("2026-07-05T10"), PRECIP, MEAN)
    assert fields["t2m"].shape == (2, 3)
    np.testing.assert_allclose(fields["wind"], 5.0)
    np.testing.assert_allclose(fields["ssrd"], 100.0, rtol=1e-5)


def test_data_ending_before_the_overpass_raises():
    with pytest.raises(ValueError, match="no step at the overpass hour"):
        derive(month(24 * 3), np.datetime64("2026-07-05T10"), PRECIP, MEAN)


def test_window_shorter_than_72_hours_raises():
    with pytest.raises(ValueError, match="of the 72 hours"):
        derive(month(24 * 10), np.datetime64("2026-07-02T10"), PRECIP, MEAN)


def test_overpass_on_the_second_day_of_a_month_uses_the_month_before():
    joined = join([month(24 * 30, start="2026-06-01T00"), month(24 * 10)])
    assert joined.sizes["valid_time"] == 24 * 40
    fields = derive(joined, np.datetime64("2026-07-02T10"), PRECIP, MEAN)
    np.testing.assert_allclose(fields["ssrd_72h_mean"], 100.0, rtol=1e-5)
    np.testing.assert_allclose(fields["precip_48h"], 4.8, rtol=1e-4)


def test_overpass_hour_rounds_half_up():
    assert overpass_hour(datetime(2026, 7, 2, 9, 56, tzinfo=UTC)) == np.datetime64("2026-07-02T10")
    assert overpass_hour(datetime(2026, 7, 2, 10, 29, tzinfo=UTC)) == np.datetime64("2026-07-02T10")
    assert overpass_hour(datetime(2026, 7, 2, 10, 30, tzinfo=UTC)) == np.datetime64("2026-07-02T11")
