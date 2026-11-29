"""LoD2 morphology: CityGML height policy, area-exact rasterisation, tile QA counters."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest
from affine import Affine
from odc.geo.geobox import GeoBox
from rasterio.crs import CRS
from shapely.geometry import box

from blst.data.static.atom import AtomAsset
from blst.data.static.building_raster import (
    accumulate_building,
    morphology_bands,
    new_accumulators,
)
from blst.data.static.citygml import (
    Building,
    parse_lod2_buildings,
    parse_lod2_buildings_with_stats,
)
from blst.data.static.download import DownloadReceipt
from blst.data.static.lod2 import Lod2IngestStats, _process_lod2_tile, lod2_qa_stats
from blst.data.static.lod_vintages import _Accumulator


def _ring(coords: list[tuple[float, float, float]]) -> str:
    body = " ".join(f"{x} {y} {z}" for x, y, z in coords)
    return f'<gml:posList srsDimension="3">{body}</gml:posList>'


def _square(x0: float, y0: float, x1: float, y1: float, z: float) -> str:
    return _ring([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (x0, y0, z)])


def _surface(tag: str, poly_id: str, ring: str) -> str:
    return (
        f"<bldg:{tag}><bldg:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember>"
        f'<gml:Polygon gml:id="{poly_id}"><gml:exterior><gml:LinearRing>{ring}'
        f"</gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>"
        f"</gml:MultiSurface></bldg:lod2MultiSurface></bldg:{tag}>"
    )


def _citymodel(members: str) -> bytes:
    return (
        '<?xml version="1.0"?>'
        '<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0" '
        'xmlns:bldg="http://www.opengis.net/citygml/building/2.0" '
        'xmlns:gml="http://www.opengis.net/gml">'
        f"{members}</core:CityModel>"
    ).encode()


def _part_only_tile() -> bytes:
    ground = _surface("GroundSurface", "g-part", _square(0, 0, 4, 4, 0))
    return _citymodel(
        "<core:cityObjectMember><bldg:Building gml:id='b-part'>"
        "<bldg:consistsOfBuildingPart><bldg:BuildingPart gml:id='p1'>"
        f"<bldg:measuredHeight>12.5</bldg:measuredHeight>{ground}"
        "</bldg:BuildingPart></bldg:consistsOfBuildingPart>"
        "</bldg:Building></core:cityObjectMember>"
    )


def test_lod2_building_part_height_is_kept_and_missing_height_is_not_zero() -> None:
    """A part-only measuredHeight is emitted. A building with no height is dropped."""
    buildings, stats = parse_lod2_buildings_with_stats(_part_only_tile())
    assert len(buildings) == 1
    assert buildings[0].measured_height == pytest.approx(12.5)
    assert buildings[0].height_source == "measured"
    flat = _citymodel(
        "<core:cityObjectMember><bldg:Building gml:id='b-flat'>"
        f"{_surface('GroundSurface', 'g-flat', _square(0, 0, 4, 4, 1))}"
        "</bldg:Building></core:cityObjectMember>"
    )
    dropped, dropped_stats = parse_lod2_buildings_with_stats(flat)
    assert dropped == []
    assert dropped_stats.dropped_missing_height == 1
    assert all(item.measured_height != 0 for item in parse_lod2_buildings(flat))


def test_lod2_z_extent_and_inherited_parent_height() -> None:
    """Z span is used when measuredHeight is absent. A part can inherit the parent."""
    z_tile = _citymodel(
        "<core:cityObjectMember><bldg:Building gml:id='b-z'>"
        f"{_surface('GroundSurface', 'g-z', _square(0, 0, 6, 6, 30))}"
        f"{_surface('RoofSurface', 'r-z', _square(0, 0, 6, 6, 42))}"
        "</bldg:Building></core:cityObjectMember>"
    )
    z_buildings, z_stats = parse_lod2_buildings_with_stats(z_tile)
    assert len(z_buildings) == 1
    assert z_buildings[0].measured_height == pytest.approx(12.0)
    assert z_buildings[0].height_source == "z_extent"
    assert z_stats.height_from_z_extent == 1

    inherited = _citymodel(
        "<core:cityObjectMember><bldg:Building gml:id='b-parent'>"
        "<bldg:measuredHeight>20</bldg:measuredHeight>"
        "<bldg:consistsOfBuildingPart><bldg:BuildingPart gml:id='p-inherit'>"
        f"{_surface('GroundSurface', 'g-inherit', _square(0, 0, 3, 3, 5))}"
        "</bldg:BuildingPart></bldg:consistsOfBuildingPart>"
        "</bldg:Building></core:cityObjectMember>"
    )
    parts, part_stats = parse_lod2_buildings_with_stats(inherited)
    assert len(parts) == 1
    assert parts[0].building_id == "p-inherit"
    assert parts[0].measured_height == pytest.approx(20.0)
    assert parts[0].height_source == "inherited"
    assert part_stats.parts_emitted == 1
    assert part_stats.emitted == 1


def test_small_building_missing_cell_center_is_counted() -> None:
    """A 2 m by 2 m footprint in a cell corner still contributes 4 m²."""
    transform = Affine(10, 0, 0, 0, -10, 20)
    shape = (2, 2)
    footprint = box(0.0, 18.0, 2.0, 20.0)
    assert not footprint.contains(box(4.9, 14.9, 5.1, 15.1).centroid)
    arrays = new_accumulators(shape)
    hit = accumulate_building(
        footprint,
        8.0,
        transform=transform,
        shape=shape,
        sum_h=arrays["sum_h"],
        sum_h2=arrays["sum_h2"],
        sum_area=arrays["sum_area"],
        count=arrays["count"],
        max_h=arrays["max_h"],
    )
    assert hit
    bands = morphology_bands(
        arrays["sum_h"], arrays["sum_h2"], arrays["sum_area"], arrays["count"], arrays["max_h"]
    )
    assert bands["building_coverage_ratio"][0, 0] == pytest.approx(0.04)
    assert bands["building_height_mean"][0, 0] == pytest.approx(8.0)
    assert np.isnan(bands["building_coverage_ratio"][1, 1])


def test_building_height_mean_is_area_weighted() -> None:
    """Two footprints in one cell average by intersection area, not by count."""
    transform = Affine(10, 0, 0, 0, -10, 20)
    shape = (1, 1)
    arrays = new_accumulators(shape)
    for footprint, height in ((box(0, 10, 5, 20), 10.0), (box(5, 10, 10, 20), 20.0)):
        accumulate_building(
            footprint,
            height,
            transform=transform,
            shape=shape,
            sum_h=arrays["sum_h"],
            sum_h2=arrays["sum_h2"],
            sum_area=arrays["sum_area"],
            count=arrays["count"],
            max_h=arrays["max_h"],
        )
    bands = morphology_bands(
        arrays["sum_h"], arrays["sum_h2"], arrays["sum_area"], arrays["count"], arrays["max_h"]
    )
    assert bands["building_height_mean"][0, 0] == pytest.approx(15.0)
    assert bands["building_height_std"][0, 0] == pytest.approx(5.0)
    assert bands["building_height_max"][0, 0] == pytest.approx(20.0)


def test_total_buildings_counts_emitted_units(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The QA counter is the number of buildings handed to the rasterizer."""
    tile = tmp_path / "tile.zip"
    with zipfile.ZipFile(tile, "w") as archive:
        archive.writestr("tile.gml", _part_only_tile())

    def _fake_download(**kwargs: object) -> DownloadReceipt:
        del kwargs
        return DownloadReceipt(
            uri="memory://tile.zip",
            byte_count=1,
            checksum="abc",
            local_cache_path=str(tile),
        )

    monkeypatch.setattr(
        "blst.data.static.lod2.download_to_raw",
        _fake_download,
    )
    grid = GeoBox((4, 4), Affine(10, 0, 369190, 0, -10, 5838410), CRS.from_epsg(25833))
    arrays = new_accumulators((4, 4))
    ingest = Lod2IngestStats()
    asset = AtomAsset(
        url="https://example.invalid/tile.zip",
        filename="tile.zip",
        title="tile",
        easting=0,
        northing=0,
    )
    _process_lod2_tile(
        asset,
        grid,
        arrays["sum_h"],
        arrays["sum_h2"],
        arrays["count"],
        arrays["sum_area"],
        arrays["max_h"],
        str(tmp_path / "out"),
        ingest,
    )
    assert ingest.total_buildings == 1
    stats = lod2_qa_stats(mean_arr=np.full((4, 4), np.nan), ingest=ingest, tile_count=1)
    assert stats["total_buildings"] == 1

    vintage = _Accumulator(GeoBox((2, 2), Affine(10, 0, 0, 0, -10, 20), CRS.from_epsg(25833)))
    parsed = parse_lod2_buildings(_part_only_tile())
    vintage.add_tile(parsed)
    assert vintage.total_buildings == 1


def test_vintage_window_keeps_a_building_that_misses_every_cell_center() -> None:
    """A corner sliver is painted by the vintage accumulator, not marked outside."""
    grid = GeoBox((2, 2), Affine(10, 0, 0, 0, -10, 20), CRS.from_epsg(25833))
    accumulator = _Accumulator(grid)
    shed = Building(
        building_id="shed",
        footprint=box(0.1, 19.6, 0.4, 19.9),
        measured_height=6.0,
    )
    accumulator.add_tile([shed])
    assert accumulator.buildings_rasterized == 1
    assert accumulator.buildings_outside_grid == 0
    assert accumulator.area[0, 0] == pytest.approx(0.09)
    assert accumulator.count[0, 0] == 1
