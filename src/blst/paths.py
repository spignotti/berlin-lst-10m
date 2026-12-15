"""The data tree: every file a stage reads or writes, with its format.

All rasters are GeoTIFF (deflate, tiled) on the configured area of the global grid
(blst.grid): 10 m or 100 m, EPSG:25833. Tables are Parquet. `row` and `col` are always
indices of the global 100 m grid, counted from the grid origin. An overpass id is
`YYYYMMDD_<platform>`, e.g. `20240612_LC09`.
"""

from datetime import date
from pathlib import Path

# overpasses.parquet, one row per overpass: overpass (id), date, datetime_utc (scene centre,
# tz-aware), platform (LC08|LC09), landsat_items (list of STAC ids), sun_azimuth (deg clockwise
# from north), sun_elevation (deg), s2_acquisition (id, e.g.
# 20240612_S2B), s2_items (list of STAC ids of the mosaic),
# gap_days (float), joint_clear_share (0..1 of Berlin), year, possible_patches (positions
# that reach patches.min_valid_share on Landsat validity and Sentinel-2 SCL alone, >= 1).
OVERPASS_COLUMNS = (
    "overpass",
    "date",
    "datetime_utc",
    "platform",
    "landsat_items",
    "sun_azimuth",
    "sun_elevation",
    "s2_acquisition",
    "s2_items",
    "gap_days",
    "joint_clear_share",
    "year",
    "possible_patches",
)

# sentinel2_reference.parquet, one row per Sentinel-2 partner of an overpass dropped for
# lack of a possible patch, with at least one clear pixel in Berlin: year, s2_acquisition, s2_items,
# clear_share (0..1 of Berlin). Only its B08 enters the yearly shadow reference.
SENTINEL2_REFERENCE_COLUMNS = ("year", "s2_acquisition", "s2_items", "clear_share")

# weather.parquet, one row per overpass, Berlin means from ERA5-Land: t2m (K), ssrd (W m-2),
# wind (m s-1) at the overpass, precip_48h (mm, sum of the 48 h before),
# ssrd_72h_mean (W m-2, mean of the 72 h before). Same names as the channels.
WEATHER_COLUMNS = ("overpass", "t2m", "ssrd", "wind", "precip_48h", "ssrd_72h_mean")

# Static layers, one single-band float32 file per layer and vintage, nodata NaN:
# building_height (m), building_cover (0..1), vegetation_height (m, mean over the vegetated
# 1 m pixels, 0 without vegetation), canopy_cover (0..1 of all pixels, above the canopy
# threshold), imperviousness (0..1), svf (0..1). Each layer takes the vintage of its source
# (static.vintages): buildings for the building layers, svf and horizon_building;
# vegetation for the vegetation layers and horizon_vegetation; imperviousness for itself.
STATIC_LAYERS = (
    "building_height",
    "building_cover",
    "vegetation_height",
    "canopy_cover",
    "imperviousness",
    "svf",
)
# Horizon elevation angle (deg), float32, one band per direction: band i looks at azimuth
# i * 360 / horizon_directions, clockwise from north.
HORIZON_LAYERS = ("horizon_building", "horizon_vegetation")

# predictions/<name>/<year>.parquet, one row per valid 100 m cell of the year's overpasses:
# overpass, row, col, lst (measured, K), pred (K). Runs with ema add pred_ema.
PREDICTION_COLUMNS = ("overpass", "row", "col", "lst", "pred")

# patches/positions.parquet: row, col (upper-left cell of the position), block_row,
# block_col (check block, global), fold.
POSITION_COLUMNS = ("row", "col", "block_row", "block_col", "fold")

# patches/index.parquet: overpass, year, row, col (position), valid_cells (of 256), pixels
# (valid 10 m pixels), then sum_<channel> and sumsq_<channel> for every channel of
# blst.channels, after its transform, over the valid pixels of the valid cells.
INDEX_COLUMNS = ("overpass", "year", "row", "col", "valid_cells", "pixels")

# runs/<run>/curve.csv, one row per epoch, errors in K.
CURVE_COLUMNS = ("epoch", "lr", "train_mae", "check_mae_known", "check_mae_unseen")

# reference/scenes.csv, one row per fine reference scene: file (relative to reference/),
# datetime_utc, sensor.
REFERENCE_SCENE_COLUMNS = ("file", "datetime_utc", "sensor")

# reference/derived/overpasses.parquet, one row per reference scene as a pseudo-overpass
# `YYYYMMDD_<sensor>`: its Sentinel-2 partner chosen as in the selection, with the reference's
# valid 100 m cells in place of the Landsat target, and the sun at the acquisition time.
REFERENCE_OVERPASS_COLUMNS = (
    "overpass",
    "sensor",
    "file",
    "datetime_utc",
    "year",
    "s2_acquisition",
    "s2_items",
    "gap_days",
    "joint_clear_share",
    "sun_azimuth",
    "sun_elevation",
)


def overpass_id(day: date, platform: str) -> str:
    """`YYYYMMDD_<platform>`, e.g. `20240612_LC09`."""
    return f"{day:%Y%m%d}_{platform}"


class DataTree:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    @property
    def raw(self) -> Path:
        # Everything fetched from the network, cut to the area; written only through sources/.
        return self.root / "raw"

    @property
    def provided(self) -> Path:
        # Sources no server offers, placed by hand; raw/ can be deleted and fetched again.
        return self.root / "provided"

    @property
    def overpasses(self) -> Path:
        # OVERPASS_COLUMNS
        return self.root / "overpasses.parquet"

    @property
    def sentinel2_reference(self) -> Path:
        # SENTINEL2_REFERENCE_COLUMNS
        return self.root / "sentinel2_reference.parquet"

    def landsat(self, overpass: str) -> Path:
        # 100 m, 1 band float32: LST in K, invalid = NaN.
        return self.root / "landsat" / f"{overpass}.tif"

    def sentinel2(self, overpass: str) -> Path:
        # 10 m, 6 bands uint16 in the order of channels.BANDS: reflectance x 10 000,
        # invalid (cloud, shadow, no image) = 65535.
        return self.root / "sentinel2" / f"{overpass}.tif"

    def static(self, layer: str, vintage: int) -> Path:
        # 10 m, STATIC_LAYERS (1 band) or HORIZON_LAYERS (horizon_directions bands).
        return self.root / "static" / f"{layer}_{vintage}.tif"

    @property
    def weather(self) -> Path:
        # WEATHER_COLUMNS
        return self.root / "weather.parquet"

    def shadows(self, overpass: str) -> Path:
        # 10 m, 2 bands uint8: shadow_building, shadow_vegetation; 1 shadow, 0 sun, 255 nodata.
        return self.root / "shadows" / f"{overpass}.tif"

    def urban_structure(self, vintage: int) -> Path:
        # row, col, then one float32 column per group of urban_structure.GROUPS (21):
        # share of the cell's area, cells without any block omitted.
        return self.root / "urban_structure" / f"{vintage}.parquet"

    def valid(self, overpass: str) -> Path:
        # 100 m, 1 band uint8: 1 = target valid and all 100 input pixels valid, else 0.
        return self.root / "valid" / f"{overpass}.tif"

    @property
    def positions(self) -> Path:
        # POSITION_COLUMNS
        return self.root / "patches" / "positions.parquet"

    @property
    def patch_index(self) -> Path:
        # INDEX_COLUMNS + sum_<channel>, sumsq_<channel>
        return self.root / "patches" / "index.parquet"

    def run(self, name: str) -> Path:
        # config.yaml (the run's settings and its normalisation), model.ckpt,
        # model_ema.ckpt (runs with ema), curve.csv (CURVE_COLUMNS).
        return self.root / "runs" / name

    def model(self, name: str) -> Path:
        return self.run(name) / "model.ckpt"

    def fine(self, name: str) -> Path:
        # Development runs: the two 10 m tests of candidates 1 and 2 (blst.evaluate.fine).
        return self.run(name) / "fine.csv"

    def predictions(self, name: str, year: int | str) -> Path:
        # PREDICTION_COLUMNS; name is a run or a reference method (blst.settings.reference_names).
        return self.root / "predictions" / name / f"{year}.parquet"

    @property
    def results(self) -> Path:
        # Tables (CSV) and figures of evaluate and describe.
        return self.root / "results"

    def map(self, model: str, overpass: str) -> Path:
        # 10 m, 2 bands float32: mean and standard deviation over the seeds, invalid = NaN.
        return self.root / "maps" / model / f"{overpass}.tif"

    @property
    def map_difference(self) -> Path:
        # 10 m, 2 bands float32: mean over the overpasses of the first map model minus the
        # second (L4 - L1), number of overpasses with both; NaN where none.
        return self.root / "maps" / "difference.tif"

    def series(self, model: str) -> Path:
        # Season mean per year, number of days per pixel, persistence of warm and cool places.
        return self.root / "maps" / model / "series"

    @property
    def reference(self) -> Path:
        # Fine reference, placed by hand: <source>/<date>.tif (K, provider grid) and scenes.csv.
        return self.root / "reference"

    @property
    def reference_scenes(self) -> Path:
        # REFERENCE_SCENE_COLUMNS
        return self.reference / "scenes.csv"

    @property
    def reference_synthetic(self) -> Path:
        # Demo only (reference_check.synthetic): <date>.tif and scenes.csv as above, synthetic.
        return self.reference / "synthetic"

    @property
    def reference_overpasses(self) -> Path:
        # REFERENCE_OVERPASS_COLUMNS; the pseudo-overpasses' files live apart from the Landsat ones.
        return self.reference / "derived" / "overpasses.parquet"

    def reference_sentinel2(self, overpass: str) -> Path:
        # As sentinel2/<overpass>.tif, for a pseudo-overpass of a reference scene.
        return self.reference / "derived" / "sentinel2" / f"{overpass}.tif"

    @property
    def reference_weather(self) -> Path:
        # WEATHER_COLUMNS, one row per pseudo-overpass, at the acquisition time.
        return self.reference / "derived" / "weather.parquet"

    def report(self, stage: str) -> Path:
        # Counts of a stage, JSON; written by blst.report.
        return self.results / "reports" / f"{stage}.json"
