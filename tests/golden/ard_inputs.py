"""Deterministic synthetic inputs and the case runner for the ARD golden test.

Shared by ``legacy/make_ard_golden.py`` (old code) and ``test_ard_parity.py`` (new code): both
call :func:`compute_all` with an ``api`` namespace that exposes the functions under test, so the
two sides run literally the same cases and differ only in which code base answers. This module
must not import either code base; it uses numpy, xarray, rioxarray, rasterio and omegaconf only.

Cases (all seeded, small):

* Landsat QA clear bits and the 30 m -> 100 m area-mean target (ST scaling to Kelvin, bit-OR
  aggregation of the QA conditions, cloud dilation 0 and 2);
* Sentinel-2 reflectance scaling for both BOA offsets and the offset decision from metadata;
* Sentinel-2 masking from SCL (flag bits, cloud-shadow projection for two sun positions,
  native-20 m SWIR masking before the bilinear resample) and the three-member mosaic;
* ECOSTRESS masking from cloud, water and QC layers;
* solar position, the AOI coverage numbers (mosaic gate and per-scene AOI metrics) and the
  selection scoring (score, tie-break, drop reasons, footprint gate).
"""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import rasterio
import rioxarray  # noqa: F401  registers the rio accessor
import xarray as xr
from affine import Affine
from omegaconf import OmegaConf

SEED = 20261129
ORIGIN_X = 369190.0
ORIGIN_Y = 5838410.0
CRS = "EPSG:25833"


def _dataset(data: dict[str, np.ndarray], transform: Affine) -> xr.Dataset:
    ds = xr.Dataset({name: (("y", "x"), values) for name, values in data.items()})
    ds.rio.write_crs(CRS, inplace=True)
    ds.rio.write_transform(transform, inplace=True)
    return ds


# ── Landsat ─────────────────────────────────────────────────────────────────


def landsat_qa(
    rng: np.random.Generator, shape: tuple[int, int], density: float = 1.0
) -> np.ndarray:
    """Random QA_PIXEL words: fill, cirrus, cloud (+confidence), shadow, snow, water, dilated.

    ``density`` scales every condition probability (the 30 m -> 100 m case needs sparse
    conditions so that part of the 100 m cells stays clear).
    """
    qa = np.zeros(shape, dtype=np.uint16)
    for bit, p in ((0, 0.04), (1, 0.05), (2, 0.04), (3, 0.08), (4, 0.06), (5, 0.04), (7, 0.1)):
        qa |= (rng.random(shape) < p * density).astype(np.uint16) << bit
    conf = rng.choice(
        4, size=shape, p=[1 - 0.1 * density, 0.06 * density, 0.03 * density, 0.01 * density]
    )
    qa |= conf.astype(np.uint16) << 8  # cloud confidence
    qa |= rng.integers(0, 4, size=shape).astype(np.uint16) << 10  # shadow confidence
    return qa


def landsat_grids(n: int = 12) -> tuple[Affine, tuple[int, int], Affine, tuple[int, int]]:
    """A 100 m target (n x n cells) and a covering 30 m grid on the USGS corner phase."""
    t100 = Affine(100.0, 0.0, ORIGIN_X, 0.0, -100.0, ORIGIN_Y)
    x0 = float(np.floor((ORIGIN_X - 15.0) / 30.0) * 30.0 + 15.0)
    y0 = float(np.ceil((ORIGIN_Y - 15.0) / 30.0) * 30.0 + 15.0)
    width = int(np.ceil((ORIGIN_X + 100.0 * n - x0) / 30.0))
    height = int(np.ceil((y0 - (ORIGIN_Y - 100.0 * n)) / 30.0))
    t30 = Affine(30.0, 0.0, x0, 0.0, -30.0, y0)
    return t100, (n, n), t30, (height, width)


# ── Sentinel-2 ──────────────────────────────────────────────────────────────


def s2_scl(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Scene classification with cloud blobs (8, 9), cirrus, snow, saturated and fill pixels."""
    scl = rng.choice([2, 4, 5, 6, 7], size=shape).astype(np.float32)
    for _ in range(3):
        r, c = rng.integers(2, shape[0] - 4), rng.integers(2, shape[1] - 4)
        scl[r : r + 3, c : c + 3] = rng.choice([8, 9])
    scl[rng.random(shape) < 0.03] = 10  # cirrus
    scl[rng.random(shape) < 0.02] = 11  # snow / ice
    scl[rng.random(shape) < 0.02] = 1  # saturated
    scl[rng.random(shape) < 0.02] = 3  # shadow
    scl[rng.random(shape) < 0.02] = 0  # fill
    return scl


def s2_member(rng: np.random.Generator, size: int = 24) -> tuple[xr.Dataset, xr.Dataset]:
    """One member on a 10 m grid (``size`` px) and the matching 20 m SWIR grid."""
    t10 = Affine(10.0, 0.0, ORIGIN_X, 0.0, -10.0, ORIGIN_Y)
    t20 = Affine(20.0, 0.0, ORIGIN_X, 0.0, -20.0, ORIGIN_Y)
    shape = (size, size)
    scl = s2_scl(rng, shape)
    data = {
        b: rng.uniform(0, 12000, shape).astype(np.float32) for b in ("B02", "B03", "B04", "B08")
    }
    data["B02"][rng.random(shape) < 0.02] = 0.0  # DN 0 is a valid code, not nodata
    data["B03"][rng.random(shape) < 0.01] = np.nan
    ds10 = _dataset({**data, "SCL": scl}, t10)
    half = (size // 2, size // 2)
    swir = {b: rng.uniform(0, 12000, half).astype(np.float32) for b in ("B11", "B12")}
    ds20 = _dataset({**swir, "SCL": scl[::2, ::2].copy()}, t20)
    return ds10, ds20


# ── the runner ──────────────────────────────────────────────────────────────


def _put(out: dict[str, np.ndarray], key: str, value: Any) -> None:
    out[key] = np.asarray(value)


def compute_all(api: SimpleNamespace) -> dict[str, np.ndarray]:
    """Run every case with the functions of ``api``; return arrays keyed by case."""
    rng = np.random.default_rng(SEED)
    out: dict[str, np.ndarray] = {}

    # Landsat QA clear bits
    qa = landsat_qa(rng, (48, 48), density=0.5)
    _put(out, "ls_qa", qa)
    _put(out, "ls_clear", api.landsat_qa_to_clear_bits(qa))

    # Landsat area-mean target: ST scaling and bit-OR QA aggregation
    t100, shape100, t30, shape30 = landsat_grids()
    qa30 = landsat_qa(rng, shape30, density=0.12)
    dn = rng.uniform(36000, 46000, shape100).astype(np.float32)
    dn[rng.random(shape100) < 0.05] = 0.0  # fill DN, excluded by the average resample
    _put(out, "lsm_qa30", qa30)
    _put(out, "lsm_dn", dn)
    for dilation in (0, 2):
        res = api.mask_landsat_area_mean(
            _dataset({"lwir11": dn}, t100),
            _dataset({"qa_pixel": qa30}, t30),
            OmegaConf.create({"cloud_dilation_px": dilation}),
        )
        _put(out, f"lsm_d{dilation}_st", res["st"].values)
        _put(out, f"lsm_d{dilation}_flag", res["flag"].values)

    # Sentinel-2 reflectance scale
    dn_s2 = rng.uniform(0, 14000, 64).astype(np.float64)
    dn_s2[::9] = np.nan
    metadata = [
        {"s2:processing_baseline": "03.01"},
        {"s2:processing_baseline": "04.00"},
        {"s2:processing_baseline": "05.11", "s2:boa_add_offset": -1000},
        {"s2:boa_add_offset": 0},
    ]
    scales = [api.resolve_s2_reflectance_scale(m) for m in metadata]
    _put(out, "s2sc_offsets", [s.boa_add_offset for s in scales])
    _put(out, "s2sc_decisions", [str(s.decision) for s in scales])
    _put(out, "s2sc_dn", dn_s2)
    for i, scale in enumerate(scales):
        _put(out, f"s2sc_{i}", api.scale_s2_digital_numbers(dn_s2, scale))

    # Sentinel-2 masking and mosaic (post-04.00 and pre-04.00 offsets, two sun positions)
    members = []
    cfg = OmegaConf.create({"cloud_base_height_m": 1000})
    for case, (metadata_i, az, el) in enumerate(
        [(1, 145.0, 52.0), (0, 220.0, 31.0), (2, 100.0, 0.3)]
    ):
        ds10, ds20 = s2_member(rng)
        masked = api.mask_s2(ds10, ds20, cfg, az, el, reflectance=scales[metadata_i])
        for band in ("B02", "B03", "B04", "B08", "B11", "B12"):
            _put(out, f"s2m{case}_{band}", masked[band].values)
        _put(out, f"s2m{case}_flag", masked["flag"].values)
        _put(out, f"s2m{case}_offset", masked.attrs["s2_reflectance"]["boa_add_offset"])
        footprint = np.isfinite(ds10["SCL"].values) & (ds10["SCL"].values != 0)
        # Member footprints cover different rectangles so that donors differ per pixel.
        rows, cols = np.indices(footprint.shape)
        window = (rows >= 4 * case) & (cols <= 23 - 3 * case)
        members.append((f"member-{case}", masked, footprint & window))
    mosaic, union = api.mosaic_s2_items(members)
    for band in ("B02", "B03", "B04", "B08", "B11", "B12", "flag"):
        _put(out, f"mos_{band}", mosaic[band].values)
    _put(out, "mos_union", union)
    _put(out, "mos_source_footprint_px", mosaic.attrs["s2_reflectance"]["source_footprint_px"])

    # ECOSTRESS masking
    shape = (16, 16)
    eco = _dataset(
        {
            "lst": rng.uniform(290, 330, shape).astype(np.float32),
            "cloud": rng.choice([0, 1, 255], size=shape, p=[0.7, 0.25, 0.05]).astype(np.uint8),
            "water": rng.choice([0, 1, 255], size=shape, p=[0.8, 0.15, 0.05]).astype(np.uint8),
            "qc": rng.integers(0, 256, size=shape).astype(np.uint8),
        },
        Affine(70.0, 0.0, ORIGIN_X, 0.0, -70.0, ORIGIN_Y),
    )
    eco["lst"].values[rng.random(shape) < 0.04] = np.nan
    res = api.mask_ecostress(eco, OmegaConf.create({}))
    _put(out, "eco_lst", res["lst"].values)
    _put(out, "eco_flag", res["flag"].values)

    # Solar position
    times = [
        datetime(2018, 8, 25, 8, 20, 58, tzinfo=UTC),
        datetime(2021, 6, 21, 10, 15, tzinfo=UTC),
        datetime(2023, 9, 30, 11, 5, 30, tzinfo=UTC),
        datetime(2024, 5, 1, 7, 40, tzinfo=UTC),
        datetime(2019, 7, 14, 14, 55, tzinfo=UTC),
    ]
    sun = [api.solar_position(t) for t in times]
    sun += [api.solar_position(t, 52.34, 13.08) for t in times]
    sun += [api.solar_position(t, 52.68, 13.76) for t in times]
    _put(out, "sun", sun)

    # AOI coverage: mosaic gate numbers
    aoi = rng.random((40, 40)) < 0.7
    foot = rng.random((40, 40)) < 0.995
    for i, thr in enumerate((0.005, 0.02, 0.2)):
        m = api.coverage_metrics(foot, aoi, thr)
        _put(
            out,
            f"cov{i}",
            [
                m["aoi_total_px"],
                m["aoi_covered_px"],
                m["aoi_missing_px"],
                m["missing_aoi_fraction"],
                m["max_missing_aoi_fraction"],
                float(m["coverage_passed"]),
            ],
        )
    fm = api.footprint_missing_fraction(foot, aoi)
    _put(out, "cov_sel", [fm[k] for k in sorted(fm)])
    _put(out, "cov_sel_keys", sorted(fm))

    # Per-scene AOI metrics (flag COG against a larger AOI mask on the same lattice)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        flag = (
            (rng.random((20, 24)) < 0.1) * 1
            + (rng.random((20, 24)) < 0.1) * 2
            + (rng.random((20, 24)) < 0.05) * 4
            + (rng.random((20, 24)) < 0.03) * 8
            + (rng.random((20, 24)) < 0.02) * 16
            + (rng.random((20, 24)) < 0.02) * 32
        ).astype(np.uint8)
        aoi_big = (rng.random((30, 40)) < 0.8).astype(np.uint8)
        flag_path, aoi_path = root / "flag.tif", root / "aoi.tif"
        for path, arr, transform in (
            (flag_path, flag, Affine(100.0, 0.0, ORIGIN_X, 0.0, -100.0, ORIGIN_Y)),
            (aoi_path, aoi_big, Affine(100.0, 0.0, ORIGIN_X - 500, 0.0, -100.0, ORIGIN_Y + 500)),
        ):
            with rasterio.open(
                path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                dtype="uint8", crs=CRS, transform=transform,
            ) as dst:  # fmt: skip
                dst.write(arr, 1)
        metrics = api.compute_aoi_metrics(
            str(flag_path), str(aoi_path), api.contract_for_source("landsat-c2-l2")
        )
    _put(out, "aoi_keys", sorted(metrics))
    _put(out, "aoi_values", [metrics[k] for k in sorted(metrics)])

    # Selection scoring: score, tie-break, drop reasons, footprint gate
    cfg_sel = OmegaConf.create(
        {"sentinel2": {"score": {"lambda": 0.1}, "min_clear_frac": 0.05, "mosaic": {}}}
    )
    cfg_gate = OmegaConf.create(
        {
            "sentinel2": {
                "score": {"lambda": 0.1},
                "min_clear_frac": 0.05,
                "mosaic": {"enabled": True, "max_missing_aoi_fraction": 0.005},
            }
        }
    )

    def cand(name, cf, dt, miss=None):
        c = {"scene_id": name, "clear_frac": cf, "dt_days": dt, "landsat_clear_px": 100,
             "joint_clear_px": int(100 * cf) if cf == cf else 0}  # fmt: skip
        if miss is not None:
            c["s2_aoi_missing_frac"] = miss
        return c

    scenarios = [
        (cfg_sel, [cand("a", 0.9, 2.0), cand("b", 0.8, 0.1), cand("c", 0.5, 0.0)]),
        (cfg_sel, [cand("a", 0.5, 1.0), cand("b", 0.5, 1.0)]),  # exact tie -> scene_id
        (cfg_sel, [cand("a", 0.04, 0.0), cand("b", 0.03, 1.0)]),  # below min_clear_frac
        (cfg_sel, []),  # no S2 in window
        (cfg_sel, [cand("a", float("nan"), 0.5), cand("b", 0.6, 3.0)]),
        (cfg_gate, [cand("a", 0.9, 0.5, miss=0.02), cand("b", 0.4, 1.0, miss=0.001)]),
        (cfg_gate, [cand("a", 0.9, 0.5, miss=0.02)]),  # all gated
    ]
    codes = {"coupled": 0, "dropped": 1}
    rows = []
    reason_strings = []
    for config, candidates in scenarios:
        res = api.couple_one_anchor({"scene_id": "LC08_X"}, candidates, config)
        chosen = -1 if res["s2"] is None else ["a", "b", "c"].index(res["s2"]["scene_id"])
        score = res["score"] if res["score"] is not None else np.nan
        reason_strings.append(str(res.get("reason")))
        rows.append([codes[res["status"]], chosen, score, res.get("clear_frac") or 0.0])
    _put(out, "couple", rows)
    _put(out, "couple_reason", reason_strings)
    passing, gated = api.partition_by_footprint_gate(
        [cand("a", 0.9, 0.5, miss=0.02), cand("b", 0.4, 1.0, miss=0.001), cand("c", 0.3, 1.0)],
        0.005,
    )
    _put(out, "gate_pass", [c["scene_id"] for c in passing])
    _put(out, "gate_drop", [c["scene_id"] for c in gated])
    return out
