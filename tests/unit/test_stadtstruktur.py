"""Urban-structure layer: polygon repair, 100 m area shares, 1 km blocks, grouping rules."""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

from blst.data.stadtstruktur import aggregate, class_review
from blst.data.stadtstruktur.cli import main
from blst.data.stadtstruktur.sources import CANDIDATE_B, TARGET_CRS
from blst.grid import canon_grid_100m


def _frame(geoms: list, typs: list[int]) -> gpd.GeoDataFrame:
    n = len(geoms)
    return gpd.GeoDataFrame(
        {
            "schluessel": [f"k{i}" for i in range(n)],
            "typ": typs,
            "typklar": [f"type {t}" for t in typs],
            "ststrnr": [1] * n,
            "ststrname": ["s"] * n,
            "flalle": [g.area for g in geoms],
        },
        geometry=geoms,
        crs=TARGET_CRS,
    )


def test_repair_keeps_polygons_and_fixes_a_bowtie() -> None:
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    frame = _frame([bowtie, box(0, 0, 1, 1)], [1, 2])
    repaired, stats = aggregate.repair_polygons(frame)
    assert stats["invalid_before"] == 1 and stats["invalid_after"] == 0
    assert len(repaired) == 2 and repaired.geometry.is_valid.all()


def test_shares_split_a_polygon_across_cells_and_conserve_area() -> None:
    grid = canon_grid_100m()
    x0, y0 = float(grid.transform.c), float(grid.transform.f)
    # 150 m x 100 m inside the first row: one full cell and half of the next.
    poly = box(x0, y0 - 100.0, x0 + 150.0, y0)
    shares, cells, summary = aggregate.area_shares(_frame([poly], [1]), grid)
    assert sorted(shares["area_m2"].round(6).tolist()) == [5000.0, 10000.0]
    assert shares["area_m2"].sum() == pytest.approx(poly.area)
    assert len(cells) == 2
    blocks = aggregate.block_shares(shares)
    assert blocks["area_m2"].sum() == pytest.approx(poly.area)
    assert summary["n_cells"] == 2


def test_proposal_b_covers_every_published_typ() -> None:
    class_review.assert_crosswalk_closed()
    assert set(class_review.PROPOSAL_B) == set(CANDIDATE_B)
    assert class_review.scene_vintage(2017) == 2020
    assert class_review.scene_vintage(2024) == 2024


def test_cli_lists_the_three_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for command in ("publish", "review", "validate"):
        assert command in out
