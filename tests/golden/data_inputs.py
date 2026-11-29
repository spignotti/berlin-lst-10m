"""Deterministic synthetic inputs and the case runner for the data-steps golden test.

Shared by ``legacy/make_data_golden.py`` (old code) and ``test_data_parity.py`` (new code): both
call :func:`compute_all` with an ``api`` namespace that exposes the functions under test, so the
two sides run literally the same cases. This module imports neither code base.

Cases (small, seeded, features/v6 roster, synthetic years only):

* shadows from a 36-azimuth horizon cube (interpolation, wrap-around, nodata, night);
* ERA5 channel reduction and the scene-value / bilinear switch;
* feature-stack composition: S2 flag, indices, albedo, LoD coverage zeroing, ERA5, shadows,
  feature_valid mask, coverage counters, for both ERA5 representations;
* the feature config hash;
* training eligibility (strict 100/100 support, edge cells, Landsat window offset);
* the Welford accumulator and the scaler fit over eligible pixels.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from odc.geo.geobox import GeoBox
from rasterio.transform import from_origin

CRS = "EPSG:25833"
X0, Y_TOP = 1000.0, 2000.0
N = 24  # composition grid, 10 m cells
ERA5_NAMES = ("t2m_scene", "ssrd_scene", "wind_speed_10m_scene", "tp_0_72h")
MORPH = (
    "building_height_mean",
    "building_height_std",
    "building_coverage_ratio",
    "building_height_max",
    "vegetation_height_mean",
    "canopy_cover_fraction",
    "imperviousness",
    "svf",
)


def _grid(nx: int, ny: int | None = None) -> GeoBox:
    ny = nx if ny is None else ny
    return GeoBox.from_bbox((X0, Y_TOP - 10.0 * ny, X0 + 10.0 * nx, Y_TOP), crs=CRS, resolution=10)


def _write(path: Path, arr: np.ndarray, *, x0=X0, y0=Y_TOP, res=10.0, descs=None) -> str:
    arr = arr if arr.ndim == 3 else arr[None]
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
        dtype=str(arr.dtype), crs=CRS, transform=from_origin(x0, y0, res, res),
    ) as dst:  # fmt: skip
        dst.write(arr)
        for i, d in enumerate(descs or (), start=1):
            dst.set_band_description(i, d)
    return str(path)


# ── shadows ───────────────────────────────────────────────────────────


def _shadow_cases(api, out: dict, tmp: Path) -> None:
    rng = np.random.default_rng(11)
    n = 10
    cube = rng.integers(0, 6000, size=(36, n, n)).astype(np.uint16)
    cube[:, 0, :] = 65535  # nodata row
    cube[5, 3, 3] = 65535  # nodata in one band only
    uri = _write(tmp / "horizon.tif", cube)
    grid = _grid(n)
    for i, (az, el) in enumerate(
        [
            (0.0, 20.0),
            (47.3, 12.5),
            (355.0, 30.0),
            (359.9, 5.0),
            (180.0, 45.0),
            (90.0, 0.5),
            (45.0, -3.0),
        ]
    ):
        out[f"shadow_{i}"] = np.asarray(api.shadow_from_horizon(uri, az, el, grid=grid))


# ── ERA5 ──────────────────────────────────────────────────────────────


def _era5_cases(api, out: dict) -> None:
    rng = np.random.default_rng(12)
    shape = (8, 9)
    bands = {
        "t2m_scene": rng.normal(290, 5, shape).astype(np.float32),
        "ssrd_scene": rng.uniform(0, 900, shape).astype(np.float32),
        "wind_speed_10m_scene": rng.uniform(0, 12, shape).astype(np.float32),
        "tp_0_24h": rng.uniform(0, 2, shape).astype(np.float32),
        "tp_24_48h": rng.uniform(0, 2, shape).astype(np.float32),
        "tp_48_72h": rng.uniform(0, 2, shape).astype(np.float32),
        "vpd": rng.uniform(0, 3, shape).astype(np.float32),
    }
    red = api.reduce_era5_channels(bands, target_names=ERA5_NAMES)
    out["era5_names"] = np.array(list(red))
    mask = np.zeros(shape, bool)
    mask[1:7, 2:8] = True
    for rep in ("scene_value", "bilinear"):
        res = api.apply_era5_representation(red, rep, valid_mask=mask)
        for name in ERA5_NAMES:
            out[f"era5_{rep}_{name}"] = np.asarray(res[name])
    default = api.apply_era5_representation(red, None, valid_mask=mask)
    out["era5_default_t2m"] = np.asarray(default["t2m_scene"])


# ── feature stack ─────────────────────────────────────────────────────


def _feature_inputs(api, tmp: Path, seed: int = 13):
    rng = np.random.default_rng(seed)
    shape = (N, N)
    s2 = rng.uniform(0.0, 0.6, (6, *shape)).astype(np.float32)
    s2[:, 2, 2] = 0.0  # zero sums: NaN-safe ratios
    s2[1, 5, 5] = 1.3  # out of range -> feature_valid 0
    flag = np.zeros(shape, np.uint8)
    flag[:4, 10:14] = 1
    s2_cog = _write(tmp / "s2.tif", s2)
    s2_flag = _write(tmp / "s2_flag.tif", flag)

    morph: dict[str, tuple[str, int]] = {}
    for k, name in enumerate(MORPH):
        arr = rng.uniform(0.0, 1.0, shape).astype(np.float32)
        if name.startswith("building_height") or name == "building_coverage_ratio":
            arr *= 30.0 if "height" in name else 1.0
        if name == "imperviousness":
            arr *= 100.0
        if name == "vegetation_height_mean":
            arr *= 20.0
        morph[name] = (_write(tmp / f"m_{k}.tif", arr), 1)
    lod_nan = np.zeros(shape, bool)
    lod_nan[8:16, 4:12] = True
    for name in MORPH[:4]:
        uri, _ = morph[name]
        with rasterio.open(uri, "r+") as dst:
            data = dst.read(1)
            data[lod_nan] = np.nan
            dst.write(data, 1)
    coverage = np.zeros(shape, bool)
    coverage[8:16, 4:8] = True  # half of the NaN block is a known zero, half a source gap

    era5 = np.stack(
        [
            rng.normal(290, 4, shape),
            rng.uniform(0, 900, shape),
            rng.uniform(0, 10, shape),
            rng.uniform(0, 5, shape),
        ]
    ).astype(np.float32)
    era5_cog = _write(tmp / "era5.tif", era5, descs=ERA5_NAMES)
    shadows = {}
    for name in ("shadow_building", "shadow_vegetation"):
        sh = rng.integers(0, 2, shape).astype(np.uint8)
        sh[20:, :3] = 255
        shadows[name] = _write(tmp / f"{name}.tif", sh)
    aoi = np.ones(shape, bool)
    aoi[:, :2] = False
    aoi[21:, 18:] = False
    inputs = api.FeatureInputs(
        s2_cog=s2_cog, s2_flag=s2_flag, morphology=morph, era5_cog=era5_cog,
        shadows=shadows, lod_coverage=coverage,
    )  # fmt: skip
    return inputs, aoi


def _stack_cases(api, out: dict, tmp: Path) -> None:
    inputs, aoi = _feature_inputs(api, tmp)
    grid = _grid(N)
    schema = api.feature_schema(api.schema_version)
    out["roster"] = np.array(schema.names)
    for rep in ("scene_value", "bilinear"):
        res = api.compose_feature_stack(inputs, aoi, grid, schema=schema, era5_representation=rep)
        out[f"stack_{rep}"] = np.stack([res.dataset[name].values for name in schema.names]).astype(
            np.float32
        )
        out[f"mask_{rep}"] = res.mask
        out[f"coverage_{rep}"] = np.array(
            [res.coverage[k] for k in sorted(res.coverage)], dtype=np.float64
        )
    out["aoi"] = aoi.astype(np.uint8)


def _hash_cases(api, out: dict) -> None:
    schema = api.feature_schema(api.schema_version)
    kw = dict(
        manifest_hash="m", geometry_mapping_hash="g", ard_ledger_hash="a",
        static_sources_ledger_hash="ss", static_derived_ledger_hash="sd", dynamic_ledger_hash="d",
        aoi_fingerprint="aoi", vegetation_carry_forward_geometry_id="2024",
        lod_coverage_fingerprints={"2024": "x"}, lod_cog_fingerprints={"2024": "y"},
        schema=schema,
    )  # fmt: skip
    out["hash_features_scene"] = np.array(
        api.config_hash_for_features(**kw, era5_representation="scene_value")
    )
    out["hash_features_bilinear"] = np.array(
        api.config_hash_for_features(**kw, era5_representation="bilinear")
    )


# ── training ──────────────────────────────────────────────────────────


def _eligibility_cases(api, out: dict, tmp: Path) -> None:
    rng = np.random.default_rng(14)
    nx = ny = 25  # 3 x 3 cells of 100 m, the last row/column is cut at 5 pixels
    grid = _grid(nx, ny)
    lst = rng.uniform(285, 315, (5, 5)).astype(np.float32)
    lst[0, 0] = 200.0  # below the plausible range
    lst[2, 2] = 400.0
    lflag = np.zeros((5, 5), np.uint8)
    lflag[1, 2] = 1
    ls = _write(tmp / "lst.tif", lst, x0=X0 - 100.0, y0=Y_TOP + 100.0, res=100.0)
    lf = _write(tmp / "lst_flag.tif", lflag, x0=X0 - 100.0, y0=Y_TOP + 100.0, res=100.0)
    mask = np.ones((ny + 4, nx + 4), np.uint8)
    mask[3, 3] = 0
    mask[17, 4] = 0
    mask[:, 0] = 0  # outside the analysis window after the offset
    mk = _write(tmp / "mask.tif", mask, x0=X0 - 20.0, y0=Y_TOP + 20.0)
    scene = SimpleNamespace(
        scene_id="SYN", year=2020, s2_scene_id="S2SYN", landsat_cog=ls, landsat_flag=lf
    )
    res = api.compute_eligibility(scene=scene, analysis_10=grid, mask_uri=mk)
    out["elig_eligible"] = res.eligible.astype(np.uint8)
    out["elig_target_valid"] = res.target_valid.astype(np.uint8)
    out["elig_support"] = res.support
    out["elig_present"] = res.present
    out["elig_counts"] = np.array(
        [res.target_valid_cells, res.eligible_cells, len(res.errors)], dtype=np.int64
    )


def _scaler_cases(api, out: dict, tmp: Path) -> None:
    rng = np.random.default_rng(15)
    acc = api.Welford()
    for _ in range(4):
        acc.update(rng.normal(3.0, 2.0, 257))
    acc.update(np.empty(0))
    acc.update_count(5)
    out["welford"] = np.array([acc.count, acc.mean, acc.m2, acc.std()], dtype=np.float64)

    schema = api.feature_schema(api.schema_version)
    grid = _grid(20)
    root = tmp / "scaler"
    scenes = []
    for k, (split, scene_id) in enumerate(
        [("train", "T1"), ("train", "T2"), ("val", "V1"), ("train", "T3")]
    ):
        stack = rng.uniform(0.0, 5.0, (schema.n_channels, 20, 20)).astype(np.float32)
        feat = api.feature_cog(str(root / "features"), scene_id)
        Path(feat).parent.mkdir(parents=True, exist_ok=True)
        _write(Path(feat), stack)
        elig = (rng.uniform(size=(2, 2)) > 0.4).astype(np.uint8)
        if scene_id == "T3":
            elig[:] = 0
        em = api.eligibility_cog(str(root / "train"), scene_id)
        Path(em).parent.mkdir(parents=True, exist_ok=True)
        _write(Path(em), elig, res=100.0)
        scenes.append(
            SimpleNamespace(scene_id=scene_id, split=split, eligible_cells=int(elig.sum()))
        )
    payload = api.fit_scaler(
        scenes,
        features_root=str(root / "features"),
        output_root=str(root / "train"),
        grid_10m=grid,
        schema=schema,
    )
    out["scaler_order"] = np.array(payload["channel_order"])
    out["scaler_transform"] = np.array([c["transform"] for c in payload["channels"]])
    out["scaler_count"] = np.array([c["count"] for c in payload["channels"]], dtype=np.int64)
    out["scaler_mean"] = np.array(
        [np.nan if c["mean"] is None else c["mean"] for c in payload["channels"]]
    )
    out["scaler_std"] = np.array(
        [np.nan if c["std"] is None else c["std"] for c in payload["channels"]]
    )


def compute_all(api: SimpleNamespace) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _shadow_cases(api, out, tmp)
        _era5_cases(api, out)
        _stack_cases(api, out, tmp)
        _hash_cases(api, out)
        _eligibility_cases(api, out, tmp)
        _scaler_cases(api, out, tmp)
    return out


def make_api(prefix: str, *, legacy: bool) -> SimpleNamespace:
    """Collect the functions under test from the package at ``prefix`` (old or new layout)."""
    import importlib

    def mod(name: str):
        return importlib.import_module(f"{prefix}.{name}")

    sh, e5 = mod("data.dynamic.shadows"), mod("data.dynamic.era5")
    st, fs = mod("data.features.stack"), mod("data.features.schema")
    fc, el = mod("data.features.contracts"), mod("data.training.eligibility")
    sc, tp = mod("data.training.scaler"), mod("data.training.paths")
    fp = mod("data.features.paths")
    return SimpleNamespace(
        shadow_from_horizon=sh.shadow_from_horizon,
        reduce_era5_channels=e5.reduce_era5_channels,
        apply_era5_representation=e5.apply_era5_representation,
        FeatureInputs=st.FeatureInputs,
        compose_feature_stack=st.compose_feature_stack,
        feature_schema=fc.feature_schema,
        schema_version=fc.FEATURE_SCHEMA_VERSION_V6,
        config_hash_for_features=fs.config_hash_for_features,
        compute_eligibility=el.compute_eligibility,
        Welford=sc._Welford,
        fit_scaler=sc.fit_scaler,
        eligibility_cog=tp.eligibility_cog,
        feature_cog=fp.feature_cog,
    )
