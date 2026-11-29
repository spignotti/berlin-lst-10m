"""Deterministic synthetic inputs and the case runner for the static-data golden test.

Shared by ``legacy/make_static_golden.py`` (old code) and ``test_static_parity.py`` (new code):
both call :func:`compute_all` with an ``api`` namespace that exposes the functions under test, so
the two sides run literally the same cases. This module must not import either code base; it uses
numpy, geopandas, shapely, rasterio and odc.geo only.

Cases (all small and seeded):

* LoD2 morphology: a synthetic CityGML 2.0 tile (building, two-part building, geometry-height
  fallback, tiny building that misses every cell centre, a 368 m tower, a height-less building)
  parsed, rasterised area-exactly into a 12 x 12 grid of 10 m cells (mean/std/max height, coverage),
  both through the plain accumulators and through the windowed vintage accumulator, plus the 2017
  stock filter against LoD1 footprints;
* contract value ranges of every static product and all config hashes (per vintage, DSM, horizon,
  SVF with the v6 radius of 10 cells);
* DSM composition (building, vegetation, combined) from small GeoTIFFs, horizon cube and SVF
  (radius 10 cells = 100 m) from a synthetic DSM;
* imperviousness assignment (donor means, empty-block ring, streets, water, shadows outside blocks);
* canopy cover (in-memory and windowed variants, thresholds 2.5 and 3.0 m, strict ``>``);
* the real-input case: a crop of the 10 m AOI mask as a building mask (``real_*`` keys, only
  present when ``real_aoi`` is given).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from odc.geo.geobox import GeoBox
from rasterio.transform import from_origin
from shapely.geometry import box

CRS = "EPSG:25833"
X0, Y_TOP, N = 1000.0, 2000.0, 12  # 12 x 12 cells of 10 m, top-left (1000, 2000)


def _grid(n: int = N) -> GeoBox:
    return GeoBox.from_bbox((X0, Y_TOP - 10.0 * n, X0 + 10.0 * n, Y_TOP), crs=CRS, resolution=10)


def _ring(x0: float, y0: float, x1: float, y1: float, z: float) -> str:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return " ".join(f"{x} {y} {z}" for x, y in pts)


def _surface(kind: str, x0: float, y0: float, x1: float, y1: float, z: float) -> str:
    return (
        f"<bldg:boundedBy><bldg:{kind}><bldg:lod2MultiSurface><gml:MultiSurface>"
        "<gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>"
        f'<gml:posList srsDimension="3">{_ring(x0, y0, x1, y1, z)}</gml:posList>'
        "</gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>"
        f"</gml:MultiSurface></bldg:lod2MultiSurface></bldg:{kind}></bldg:boundedBy>"
    )


def citygml_tile() -> bytes:
    """A CityGML 2.0 tile in EPSG:25833 covering the 12 x 12 test grid."""
    ground = lambda *b: _surface("GroundSurface", *b, 35.0)  # noqa: E731
    roof = lambda *b: _surface("RoofSurface", *b, 50.0)  # noqa: E731
    b_plain = (
        '<bldg:Building gml:id="B1"><bldg:measuredHeight uom="m">12.0</bldg:measuredHeight>'
        + ground(1013.0, 1913.0, 1037.0, 1928.0)
        + "</bldg:Building>"
    )
    part = lambda pid, h, *b: (  # noqa: E731
        f'<bldg:consistsOfBuildingPart><bldg:BuildingPart gml:id="{pid}">'
        f'<bldg:measuredHeight uom="m">{h}</bldg:measuredHeight>'
        + ground(*b)
        + "</bldg:BuildingPart></bldg:consistsOfBuildingPart>"
    )
    b_parts = (
        '<bldg:Building gml:id="B2">'
        + part("B2a", 20.0, 1060.0, 1960.0, 1085.0, 1985.0)
        + part("B2b", 8.0, 1085.0, 1960.0, 1100.0, 1975.0)
        + ground(1060.0, 1960.0, 1100.0, 1985.0)
        + "</bldg:Building>"
    )
    b_geom = (
        '<bldg:Building gml:id="B3">'
        + ground(1005.0, 1975.0, 1022.0, 1992.0)
        + roof(1005.0, 1975.0, 1022.0, 1992.0)
        + "</bldg:Building>"
    )
    b_tiny = (
        '<bldg:Building gml:id="B4"><bldg:measuredHeight uom="m">6.5</bldg:measuredHeight>'
        + ground(1052.0, 1932.0, 1054.5, 1934.5)
        + "</bldg:Building>"
    )
    b_tower = (
        '<bldg:Building gml:id="B5"><bldg:measuredHeight uom="m">368.0</bldg:measuredHeight>'
        + ground(1096.0, 1896.0, 1104.0, 1904.0)
        + "</bldg:Building>"
    )
    b_none = (
        '<bldg:Building gml:id="B6">' + ground(1070.0, 1900.0, 1080.0, 1910.0) + "</bldg:Building>"
    )
    doc = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0" '
        'xmlns:bldg="http://www.opengis.net/citygml/building/2.0" '
        'xmlns:gml="http://www.opengis.net/gml">'
        + "".join(
            f"<core:cityObjectMember>{b}</core:cityObjectMember>"
            for b in (b_plain, b_parts, b_geom, b_tiny, b_tower, b_none)
        )
        + "</core:CityModel>"
    )
    return doc.encode()


def _flat(prefix: str, d: dict, out: dict) -> None:
    for k, v in d.items():
        out[f"{prefix}{k}"] = np.asarray(v)


def _lod2_cases(api, out: dict) -> None:
    grid = _grid()
    shape = (grid.shape.y, grid.shape.x)
    buildings, stats = api.parse_lod2_buildings_with_stats(citygml_tile())
    order = sorted(range(len(buildings)), key=lambda i: buildings[i].building_id)
    out["gml_ids"] = np.array([buildings[i].building_id for i in order])
    out["gml_height"] = np.array([buildings[i].measured_height for i in order], dtype=np.float64)
    out["gml_area"] = np.array([buildings[i].footprint.area for i in order], dtype=np.float64)
    out["gml_source"] = np.array([buildings[i].height_source for i in order])
    out["gml_stats"] = np.array(sorted(stats.as_dict().items()), dtype=object).astype(str)

    # plain accumulators over the whole grid
    acc = api.new_accumulators(shape)
    hits = [
        api.accumulate_building(
            b.footprint,
            float(b.measured_height),
            transform=grid.transform,
            shape=shape,
            sum_h=acc["sum_h"],
            sum_h2=acc["sum_h2"],
            sum_area=acc["sum_area"],
            count=acc["count"],
            max_h=acc["max_h"],
        )
        for b in buildings
    ]
    out["acc_hits"] = np.array(hits)
    for k, v in acc.items():
        out[f"acc_{k}"] = v
    _flat(
        "band_",
        api.morphology_bands(
            acc["sum_h"], acc["sum_h2"], acc["sum_area"], acc["count"], acc["max_h"]
        ),
        out,
    )
    # extra footprints: ill-defined heights are ignored, an invalid hit returns False
    ok0 = api.accumulate_building(
        box(1000, 1880, 1010, 1890),
        0.0,
        transform=grid.transform,
        shape=shape,
        sum_h=acc["sum_h"].copy(),
        sum_h2=acc["sum_h2"].copy(),
        sum_area=acc["sum_area"].copy(),
        count=acc["count"].copy(),
        max_h=acc["max_h"].copy(),
    )
    out["acc_zero_height_hit"] = np.array(ok0)

    # windowed vintage accumulator (same buildings, per-tile local windows)
    va = api.Accumulator(grid)
    va.add_tile(buildings)
    for name in ("sum", "sumsq", "count", "area", "max"):
        out[f"vacc_{name}"] = getattr(va, name)
    out["vacc_counters"] = np.array(
        [
            va.total_buildings,
            va.buildings_rasterized,
            va.buildings_outside_grid,
            va.skipped_missing_height,
        ]
    )

    # 2017 stock filter: LoD1 footprints overlapping the LoD2 buildings to different degrees
    by_id = {b.building_id: b for b in buildings}
    fp = api.Footprint
    lod1 = [
        fp("L1", by_id["B1"].footprint.buffer(0.0)),  # full overlap
        fp("L2", box(1060.0, 1960.0, 1080.0, 1985.0)),  # B2 parts partly (>= 50 % of B2a)
        fp("L3", box(1005.0, 1975.0, 1010.0, 1992.0)),  # < 50 % of B3
        fp("L4", None),
    ]
    kept, fstats = api.filter_lod2_against_lod1(buildings, lod1, "000_0000")
    out["filter_kept"] = np.array(sorted(b.building_id for b in kept))
    out["filter_stats"] = np.array(sorted(fstats.as_dict().items()), dtype=object).astype(str)


def _range_arrays(contracts: dict, out: dict) -> None:
    for name, c in contracts.items():
        out[f"contract_{name}_names"] = np.array([b.name for b in c.output_bands])
        out[f"contract_{name}_ranges"] = np.array(
            [
                b.valid_range if b.valid_range is not None else (np.nan, np.nan)
                for b in c.output_bands
            ],
            dtype=np.float64,
        )
        out[f"contract_{name}_dtypes"] = np.array([b.dtype for b in c.output_bands])
        out[f"contract_{name}_meta"] = np.array([c.schema_version, c.tiling.blocksize])


def _contracts_and_hashes(api, out: dict) -> None:
    _range_arrays(
        {
            "lod2": api.contract_for_lod2_morphology(),
            "imperviousness": api.contract_for_imperviousness(),
            "vegetation": api.contract_for_vegetation_height(),
            "vegetation_cc": api.contract_for_vegetation_height(canopy_cover_threshold_m=2.5),
            "bdsm": api.contract_for_building_dsm(),
            "vdsm": api.contract_for_vegetation_dsm(),
            "cdsm": api.contract_for_combined_dsm(),
            "hor_b": api.contract_for_horizon("building"),
            "hor_v": api.contract_for_horizon("vegetation"),
            "svf": api.contract_for_svf(),
        },
        out,
    )
    hashes: dict[str, str] = {}
    for v in (2017, 2021, 2022, 2024):
        hashes[f"lod2_{v}"] = api.config_hash_lod2(v)
    hashes["dgm_2021"] = api.config_hash_dgm(2021)
    hashes["veg_2020"] = api.config_hash_veg(2020)
    hashes["veg_2020_cc25"] = api.config_hash_veg(2020, canopy_cover_threshold_m=2.5)
    hashes["veg_2020_cc30"] = api.config_hash_veg(2020, canopy_cover_threshold_m=3.0)
    for v in (2016, 2021):
        hashes[f"imp_{v}"] = api.config_hash_imp(
            v, street_content_sha256="a" * 64, blocks_content_sha256="b" * 64
        )
    for t in ("building", "vegetation", "combined"):
        hashes[f"dsm_{t}"] = api.config_hash_dsm(t, "tt", "ll", "vv")
    for comp in ("building", "vegetation"):
        hashes[f"hor_{comp}"] = api.config_hash_horizon(comp, 200, "uu")
    hashes["svf_r10_d16"] = api.config_hash_svf(10, 16, "uu")
    hashes["svf_r3_d16"] = api.config_hash_svf(3, 16, "uu")
    out["hash_keys"] = np.array(sorted(hashes))
    out["hash_values"] = np.array([hashes[k] for k in sorted(hashes)])


def _write_tif(path: Path, arr: np.ndarray, desc: str, grid: GeoBox) -> str:
    h, w = arr.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
        crs=CRS, transform=from_origin(grid.transform.xoff, grid.transform.yoff, 10.0, 10.0), nodata=np.nan,
    ) as dst:  # fmt: skip
        dst.write(arr.astype(np.float32), 1)
        dst.set_band_description(1, desc)
    return str(path)


def _terrain(n: int) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    return (35.0 + 0.05 * xx + 0.03 * yy + 0.4 * np.sin(xx / 3.0) * np.cos(yy / 4.0)).astype(
        np.float32
    )


def _dsm_cases(api, out: dict, tmp: Path) -> None:
    n = 24
    grid = _grid(n)
    rng = np.random.default_rng(7)
    terrain = _terrain(n)
    terrain[3, 3] = np.nan
    height = np.full((n, n), np.nan, dtype=np.float32)
    mask = rng.random((n, n)) < 0.25
    height[mask] = rng.uniform(3.0, 40.0, mask.sum()).astype(np.float32)
    height[5, 5] = 0.0
    height[6, 6] = -2.0
    veg = np.zeros((n, n), dtype=np.float32)
    vmask = rng.random((n, n)) < 0.3
    veg[vmask] = rng.uniform(1.0, 25.0, vmask.sum()).astype(np.float32)
    veg[8, 8] = np.nan
    t_uri = _write_tif(tmp / "terrain.tif", terrain, "terrain_height", grid)
    h_uri = _write_tif(tmp / "lod2.tif", height, "building_height_max", grid)
    v_uri = _write_tif(tmp / "veg.tif", veg, "vegetation_height_max", grid)
    hashes = {"terrain": "tt", "lod2": "ll", "vh": "vv"}

    def ds_values(prep) -> np.ndarray:
        return np.asarray(next(iter(prep.dataset.data_vars.values())).values)

    b = api.prepare_building_dsm(t_uri, h_uri, str(tmp), "r", "2021", hashes, grid=grid)
    out["dsm_building"] = ds_values(b)
    vd = api.prepare_vegetation_dsm(t_uri, v_uri, str(tmp), "r", "2021", hashes, grid=grid)
    out["dsm_vegetation"] = ds_values(vd)
    b_uri = _write_tif(tmp / "bdsm.tif", out["dsm_building"], "building_dsm", grid)
    v2_uri = _write_tif(tmp / "vdsm.tif", out["dsm_vegetation"], "vegetation_dsm", grid)
    c = api.prepare_combined_dsm(b_uri, v2_uri, str(tmp), "r", "2021", hashes, grid=grid)
    out["dsm_combined"] = ds_values(c)
    out["dsm_hashes"] = np.array([b.config_hash, vd.config_hash, c.config_hash])
    out["dsm_qa"] = np.array([str(sorted(p.qa_stats.items())) for p in (b, vd, c)])

    # horizon (200 m = 20 cells, 36 azimuths) and SVF (radius 10 cells = 100 m, 16 directions)
    comb = np.nan_to_num(out["dsm_combined"], nan=35.0).astype(np.float32)
    cdsm = _write_tif(tmp / "comb.tif", comb, "combined_dsm", grid)
    cube = api.compute_horizon_cube(comb, 10.0, 200.0, 36)
    out["horizon_cube"] = cube
    hz = api.prepare_horizon(cdsm, str(tmp), "r", "2021", "building", "uu", 200.0, grid=grid)
    out["horizon_prepared"] = np.stack(
        [hz.dataset[f"az_{a:03d}"].values for a in range(0, 360, 10)]
    )
    out["horizon_qa"] = np.array(str(sorted(hz.qa_stats.items())))
    sv = api.prepare_svf(cdsm, str(tmp), "r", "2021", "uu", 10, 16, grid=grid)
    out["svf_r10"] = sv.dataset["svf"].values
    out["svf_qa"] = np.array(str(sorted(sv.qa_stats.items())))
    out["svf_hash"] = np.array(sv.config_hash)


def _imperviousness_cases(api, out: dict) -> None:
    import geopandas as gpd

    n = 64
    transform = from_origin(0.0, 2.5 * n, 2.5, 2.5)
    shape = (n, n)
    rng = np.random.default_rng(11)
    donors = np.array([0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 100, 102, 110], dtype=np.uint16)
    codes = rng.choice(donors, size=shape).astype(np.uint16)
    special = rng.random(shape)
    codes[special < 0.10] = 101
    codes[(special >= 0.10) & (special < 0.20)] = 103
    codes[(special >= 0.20) & (special < 0.22)] = 255
    codes[(special >= 0.22) & (special < 0.23)] = 7  # unknown code
    # block 3 (empty block): no donor pixels, only targets
    codes[8:30, 100 // 4 : 100 // 4] = 0
    blocks = gpd.GeoDataFrame(
        {
            "schluessel": ["a", "b", "c", "w"],
            "typ": [1, 2, 3, 100],
            "geometry": [
                box(5, 5, 60, 70),
                box(60, 5, 110, 70),
                box(20, 100, 40, 120),  # empty block: its pixels are overwritten below
                box(110, 90, 155, 150),  # water
            ],
        },
        crs=CRS,
    )
    cc0, cc1 = int(20 / 2.5), int(40 / 2.5)
    codes[int((2.5 * n - 120) / 2.5) : int((2.5 * n - 100) / 2.5), cc0:cc1] = (
        103  # targets, no donors
    )
    streets = gpd.GeoDataFrame(
        {"vg": np.array([40.0, 80.0, 60.0], dtype=np.float32)},
        geometry=[box(0, 20, 160, 28), box(50, 0, 58, 160), box(50, 20, 60, 30)],
        crs=CRS,
    )
    street_sum, street_count = api.rasterize_streets(streets, shape, transform)
    water, block_id, n_blocks = api.rasterize_blocks(blocks, shape, transform)
    built = api.built_frame(blocks)
    means = api.donor_means(codes, block_id, n_blocks)
    targets = api.target_counts(codes, block_id, water, street_count, n_blocks)
    ring_ids = api.fill_empty_blocks_from_ring(codes, built, shape, transform, means, targets)
    percent, stats = api.apply_mapping(
        codes,
        street_vg_sum=street_sum,
        street_count=street_count,
        water=water,
        block_id=block_id,
        block_fill=means,
        ring_blocks=ring_ids,
    )
    nearest = api.fill_shadows_outside_blocks(codes, percent, block_id, means)
    out["imp_codes"] = codes
    out["imp_direct"] = api.direct_percent(codes)
    out["imp_street_sum"], out["imp_street_count"] = street_sum, street_count
    out["imp_water"], out["imp_block_id"] = water, block_id
    out["imp_n_blocks"] = np.array(n_blocks)
    out["imp_means"], out["imp_targets"] = means, targets
    out["imp_ring_ids"] = ring_ids
    out["imp_percent"] = percent
    out["imp_nearest"] = np.array(nearest)
    stats.update(api.sealing_coverage_stats(codes, percent, water, street_count))
    out["imp_stats_keys"] = np.array(sorted(stats))
    out["imp_stats_values"] = np.array([stats[k] for k in sorted(stats)], dtype=np.float64)


def _canopy_cases(api, out: dict, tmp: Path) -> None:
    rng = np.random.default_rng(3)
    h1m = rng.uniform(0.0, 8.0, (40, 60)).astype(np.float32)
    h1m[0:10, 0:10] = 2.5  # exactly at the threshold: not canopy
    h1m[10:20, 0:10] = np.float32(2.5001)
    h1m[0, 10] = np.nan  # NaN pixels count in the denominator, never as canopy
    for thr in (2.5, 3.0):
        out[f"canopy_mem_{thr}"] = api.canopy_cover_fraction(h1m, threshold_m=thr)
    # windowed variant: 1 m raster stored in decimetres (uint16), grid of 10 m cells inside it
    dm = np.rint(h1m * 10.0)
    dm[~np.isfinite(dm)] = 65535
    path = tmp / "veg1m.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=40, width=60, count=1, dtype="uint16", crs=CRS,
        transform=from_origin(1000.0, 2000.0, 1.0, 1.0), nodata=65535,
    ) as dst:  # fmt: skip
        dst.write(dm.astype(np.uint16), 1)
    grid = GeoBox.from_bbox((1000.0, 1960.0, 1060.0, 2000.0), crs=CRS, resolution=10)
    with rasterio.open(path) as src:
        for thr in (2.5, 3.0):
            out[f"canopy_grid_{thr}"] = api.canopy_cover_fraction_on_grid(
                src, grid, threshold_m=thr
            )
        out["canopy_grid_blocks"] = api.canopy_cover_fraction_on_grid(
            src, grid, threshold_m=2.5, block_px=16
        )
    # the vegetation-height NaN -> 0 convention inside the grid
    arr = np.array([[np.nan, 1.0], [2.0, np.nan]], dtype=np.float32)
    api.normalize_non_vegetated(arr, grid)
    out["veg_normalized"] = arr


def _real_cases(api, out: dict, real_aoi: np.ndarray, tmp: Path) -> None:
    """Horizon and SVF on a DSM built from a crop of the real 10 m AOI mask."""
    h, w = real_aoi.shape
    grid = _grid(h)
    assert h == w
    yy, xx = np.mgrid[0:h, 0:w]
    terrain = (35.0 + 0.02 * xx).astype(np.float32)
    dsm = (terrain + 18.0 * (real_aoi > 0)).astype(
        np.float32
    )  # the AOI crop acts as a building mask
    uri = _write_tif(tmp / "real.tif", dsm, "combined_dsm", grid)
    out["real_horizon"] = api.compute_horizon_cube(dsm, 10.0, 200.0, 36)
    out["real_svf"] = (
        api.prepare_svf(uri, str(tmp), "r", "2021", "uu", 10, 16, grid=grid).dataset["svf"].values
    )
    out["real_dsm"] = dsm


def compute_all(api: SimpleNamespace, real_aoi: np.ndarray | None = None) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _lod2_cases(api, out)
        _contracts_and_hashes(api, out)
        _dsm_cases(api, out, tmp)
        _imperviousness_cases(api, out)
        _canopy_cases(api, out, tmp)
        if real_aoi is not None:
            _real_cases(api, out, real_aoi, tmp)
    return out


def make_api(prefix: str) -> SimpleNamespace:
    """Collect the functions under test from the package at ``prefix`` (old or new layout)."""
    import importlib

    def mod(name: str):
        return importlib.import_module(f"{prefix}.{name}")

    br, cg, lod2, lv = mod("building_raster"), mod("citygml"), mod("lod2"), mod("lod_vintages")
    dgm, veg, imp, ia = (
        mod("dgm"),
        mod("vegetation_height"),
        mod("imperviousness"),
        mod("imperviousness_assign"),
    )
    dsm, hor, svf, cc = mod("dsm"), mod("horizon"), mod("svf"), mod("canopy_cover")
    return SimpleNamespace(
        parse_lod2_buildings_with_stats=cg.parse_lod2_buildings_with_stats,
        Footprint=cg.Footprint,
        new_accumulators=br.new_accumulators,
        accumulate_building=br.accumulate_building,
        morphology_bands=br.morphology_bands,
        Accumulator=lv._Accumulator,
        filter_lod2_against_lod1=lv.filter_lod2_against_lod1,
        contract_for_lod2_morphology=lod2.contract_for_lod2_morphology,
        contract_for_imperviousness=imp.contract_for_imperviousness,
        contract_for_vegetation_height=veg.contract_for_vegetation_height,
        contract_for_building_dsm=dsm.contract_for_building_dsm,
        contract_for_vegetation_dsm=dsm.contract_for_vegetation_dsm,
        contract_for_combined_dsm=dsm.contract_for_combined_dsm,
        contract_for_horizon=hor.contract_for_horizon,
        contract_for_svf=svf.contract_for_svf,
        config_hash_lod2=lod2.config_hash_for_vintage,
        config_hash_dgm=dgm.config_hash_for_vintage,
        config_hash_veg=veg.config_hash_for_vintage,
        config_hash_imp=imp.config_hash_for_vintage,
        config_hash_dsm=dsm.config_hash_for_dsm,
        config_hash_horizon=hor.config_hash_for_horizon,
        config_hash_svf=svf.config_hash_for_svf,
        prepare_building_dsm=dsm.prepare_building_dsm,
        prepare_vegetation_dsm=dsm.prepare_vegetation_dsm,
        prepare_combined_dsm=dsm.prepare_combined_dsm,
        compute_horizon_cube=hor._compute_horizon_cube,
        prepare_horizon=hor.prepare_horizon,
        prepare_svf=svf.prepare_svf,
        direct_percent=ia.direct_percent,
        rasterize_streets=ia.rasterize_streets,
        rasterize_blocks=ia.rasterize_blocks,
        built_frame=ia.built_frame,
        donor_means=ia.donor_means,
        target_counts=ia.target_counts,
        fill_empty_blocks_from_ring=ia.fill_empty_blocks_from_ring,
        apply_mapping=ia.apply_mapping,
        fill_shadows_outside_blocks=ia.fill_shadows_outside_blocks,
        sealing_coverage_stats=ia.sealing_coverage_stats,
        canopy_cover_fraction=cc.canopy_cover_fraction,
        canopy_cover_fraction_on_grid=cc.canopy_cover_fraction_on_grid,
        normalize_non_vegetated=veg._normalize_non_vegetated,
    )
