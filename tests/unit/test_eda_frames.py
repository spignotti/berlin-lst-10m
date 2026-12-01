"""EDA table builders and the AOI-weighted eligibility report, on small synthetic inputs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from odc.geo.geobox import GeoBox

from blst.data.eda import frames, stats
from blst.data.eda.frames import (
    eligibility_rate_table,
    eligibility_summary,
    exclusion_table,
    feature_names_in,
    frames_self_check,
    inventory_table,
    patch_acceptance_table,
    prepare_manifest,
    stadtstruktur_lst_table,
    support_table,
)
from blst.data.eda.pipeline import _by_vintage
from blst.data.eda.rules import (
    ClosedSplitError,
    proposal_b_fingerprint,
    season_of_month,
)
from blst.data.eda.scan import (
    GridMismatch,
    _gap_masks,
    aoi_fraction_on_grid,
    target_valid_edge_pairs,
)
from blst.data.features.contracts import FEATURE_SCHEMA_VERSION_V6, feature_schema
from blst.data.stadtstruktur.class_review import PROPOSAL_B
from blst.data.training.eligibility import EligibilityResult

V6_NAMES = list(feature_schema(FEATURE_SCHEMA_VERSION_V6).names)


def _write_tif(path: Path, data: np.ndarray, transform: Affine) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = data[np.newaxis] if data.ndim == 2 else data
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[1],
        width=array.shape[2],
        count=array.shape[0],
        dtype=array.dtype,
        crs="EPSG:25833",
        transform=transform,
    ) as dst:
        dst.write(array)


# ── self-checks and fixed rules ──────────────────────────────────────


def test_self_checks_pass() -> None:
    assert stats.self_check() == []
    assert frames_self_check() == []


def test_proposal_b_fingerprint_is_stable_and_refuses_an_open_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = proposal_b_fingerprint()
    assert first == proposal_b_fingerprint()
    assert len(first) == 16
    monkeypatch.setitem(PROPOSAL_B, next(iter(PROPOSAL_B)), "not_a_group")
    with pytest.raises(RuntimeError, match="do not match"):
        proposal_b_fingerprint()


def test_season_mapping_covers_every_month_once() -> None:
    seasons = [season_of_month(month) for month in range(1, 13)]
    assert "unknown" not in seasons
    assert all(seasons.count(name) == 3 for name in ("DJF", "MAM", "JJA", "SON"))
    assert season_of_month(None) == "unknown"


def test_feature_names_follow_the_v6_roster_and_accept_a_slice() -> None:
    assert len(V6_NAMES) == 22
    shuffled = pd.DataFrame(columns=["scene_id", *reversed(V6_NAMES)])
    assert feature_names_in(shuffled) == V6_NAMES
    assert feature_names_in(pd.DataFrame(columns=["scene_id", "ndvi", "lst_k"])) == ["ndvi"]
    assert feature_names_in(pd.DataFrame(columns=["scene_id"])) == []


# ── manifest tables ──────────────────────────────────────────────────


def _manifest() -> pd.DataFrame:
    rows = [
        ("a", 2022, "train", "published", 4, ""),
        ("b", 2022, "train", "excluded", 0, "no_eligible_cells"),
        ("c", 2024, "validation", "published", 2, ""),
        ("d", 2026, "inference", "excluded", 0, "inference_deferred"),
    ]
    return pd.DataFrame(
        rows, columns=["scene_id", "year", "split", "status", "eligible_cells", "exclusion_reason"]
    )


def _calendar() -> pd.DataFrame:
    return pd.DataFrame(
        {"scene_id": ["a", "b", "c"], "month": [7, 1, 8], "season": ["JJA", "DJF", "JJA"]}
    )


def test_inventory_counts_scenes_cells_and_unique_cells() -> None:
    cells = pd.DataFrame(
        {
            "scene_id": ["a", "a", "a", "a", "c", "c"],
            "row": [0, 0, 1, 1, 0, 5],
            "col": [0, 1, 0, 1, 0, 5],
            "cell_id": ["0", "1", "2", "3", "0", "9"],
        }
    )
    table = inventory_table(prepare_manifest(_manifest(), _calendar()), cells)
    pooled = table[table["grain"] == "all"].iloc[0]
    assert (pooled["n_scenes"], pooled["n_published"], pooled["n_excluded"]) == (4, 2, 2)
    assert pooled["n_eligible_cells_manifest"] == 6
    assert (pooled["n_cell_index_rows"], pooled["n_unique_cells"]) == (6, 5)
    unknown = table[(table["grain"] == "split_year_season") & (table["season"] == "unknown")]
    assert unknown["split"].tolist() == ["inference"]  # scene d has no acquisition month


def test_exclusion_table_counts_reasons() -> None:
    table = exclusion_table(prepare_manifest(_manifest(), _calendar()))
    got = {(r.exclusion_reason, r.split, r.year): r.n_scenes for r in table.itertuples()}
    assert got == {
        ("no_eligible_cells", "train", 2022): 1,
        ("inference_deferred", "inference", 2026): 1,
    }


def test_patch_acceptance_separates_no_valid_patch_from_no_eligible_cells() -> None:
    prepared = prepare_manifest(_manifest(), _calendar())
    patches = pd.DataFrame({"scene_id": ["a", "a"]})
    table = patch_acceptance_table(prepared, patches)
    train = table[(table["grain"] == "split") & (table["split"] == "train")].iloc[0]
    assert (train["n_published"], train["n_no_eligible_cells"]) == (1, 1)
    assert (train["n_no_valid_patch"], train["n_scenes_in_index"], train["n_patches"]) == (0, 1, 2)
    validation = table[(table["grain"] == "split") & (table["split"] == "validation")].iloc[0]
    assert validation["n_no_valid_patch"] == 1 and validation["n_patches"] == 0


# ── urban-structure tables ───────────────────────────────────────────


def _typ_of(group: str) -> int:
    return next(typ for typ, value in PROPOSAL_B.items() if value == group)


def _shares(vintage: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "vintage": vintage,
            "row": [0, 0],
            "col": [0, 0],
            "cell_id": ["0", "0"],
            "typ": [_typ_of("forest"), _typ_of("water")],
            "ststrnr": [18, pd.NA],
            "ststrname": ["Wald", "Wasser"],
            "area_m2": [6000.0, 4000.0],
        }
    )


def test_support_table_counts_observations_per_vintage() -> None:
    shares = pd.concat([_shares(2023), _shares(2024)], ignore_index=True)
    observations = pd.DataFrame(
        {
            "scene_id": ["s1", "s2", "s3"],
            "year": [2023, 2024, 2024],
            "row": [0, 0, 5],
            "col": [0, 0, 5],
        }
    )
    table = support_table(shares, observations)
    forest = table[(table["level"] == "proposal_b") & (table["class_id"] == "forest")]
    by_vintage = forest.set_index("vintage")
    assert by_vintage.loc[2023, "n_observations"] == 1
    assert by_vintage.loc[2024, "n_observations"] == 1  # the cell (5, 5) has no polygon
    assert by_vintage.loc[2024, "area_km2"] == pytest.approx(0.006)
    assert by_vintage.loc[2024, "effective_cells"] == pytest.approx(0.6)
    assert bool(by_vintage.loc[2024, "sparse"])


def test_by_vintage_splits_scene_years_by_the_carry_rule() -> None:
    years = [2017, 2020, 2021, 2024, 2025, 2026]
    frame = pd.DataFrame({"year": years, "value": range(6)})
    seen: list[list[int]] = []

    def builder(part: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
        seen.append(sorted(part["year"]))
        return part.assign(n=len(part))

    _by_vintage(frame, builder, pd.DataFrame())
    assert seen == [[2017, 2020], [2021], [2024, 2025]]  # 2026 has no vintage and is dropped


def test_lst_table_refuses_test_rows_without_the_opt_in() -> None:
    shares = _shares(2024)
    observations = pd.DataFrame(
        {
            "year": [2024, 2025],
            "split": ["validation", "test"],
            "row": [0, 0],
            "col": [0, 0],
            "lst_k": [300.0, 310.0],
            "lst_anomaly_k": [-1.0, 1.0],
        }
    )
    with pytest.raises(ClosedSplitError):
        stadtstruktur_lst_table(observations, shares)
    opened = stadtstruktur_lst_table(observations, shares, evaluate_test=True)
    assert set(opened["split"]) == {"all", "validation", "test"}
    closed = stadtstruktur_lst_table(observations.iloc[:1], shares)
    assert set(closed["split"]) == {"all", "validation"}


def test_lst_and_scale_tables_on_synthetic_observations() -> None:
    rng = np.random.default_rng(3)
    rows = []
    for scene, offset in (("s1", 0.0), ("s2", 10.0)):
        for cell in range(40):
            rows.append(
                {
                    "scene_id": scene,
                    "year": 2022,
                    "season": "JJA",
                    "split": "train",
                    "row": cell // 8,
                    "col": cell % 8,
                    "lst_k": 300.0 + offset + rng.normal(),
                    "ndvi": 0.3 + 0.01 * cell,
                }
            )
    observations = pd.DataFrame(rows)
    lst = frames.lst_distribution_table(observations, "lst_k")
    scene = lst[(lst["grain"] == "scene") & (lst["weighting"] == "observation")]
    assert sorted(scene["n"]) == [40, 40]
    pooled = lst[(lst["grain"] == "all") & (lst["weighting"] == "equal_scene")].iloc[0]
    assert pooled["n"] == 2 and pooled["median_of_scene_medians"] == pytest.approx(305.0, abs=1.5)
    scale = frames.feature_scale_table(observations)
    assert scale["channel"].tolist() == ["ndvi"]
    corr = frames.correlation_table(observations)
    within = corr[corr["grain"] == "within_scene_median"].iloc[0]
    assert within["n_scenes_used"] == 2
    assert math.isfinite(float(within["pearson"]))


# ── AOI weights, edge records, eligibility report ────────────────────


def test_eligibility_summary_weights_boundary_cells_by_aoi_fraction() -> None:
    target = np.array([[True, True, True], [True, False, False]])
    eligible = np.array([[True, False, False], [True, False, False]])
    fraction = np.array([[1, 0.5, 0], [1, 0, 0]])
    counted = eligibility_summary(target, eligible, fraction)
    assert counted["target_valid_cells"] == 3  # the exterior cell is secondary only
    assert counted["target_valid_aoi_effective_cells"] == pytest.approx(2.5)
    assert counted["eligibility_rate"] == pytest.approx(2 / 2.5)
    assert counted["exclusion_rate"] == pytest.approx(0.5 / 2.5)
    assert counted["full_rectangle"]["target_valid_cells"] == 4  # type: ignore[index]


def test_reporting_does_not_gate_training_eligible_exterior_cells() -> None:
    target = np.ones((1, 2), dtype=bool)
    eligible = np.ones((1, 2), dtype=bool)
    counted = eligibility_summary(target, eligible, np.array([[1, 0]]))
    assert counted["eligible_cells"] == 1
    assert counted["full_rectangle"]["eligible_cells"] == 2  # type: ignore[index]
    assert eligible.tolist() == [[True, True]]


def test_empty_aoi_and_invalid_targets_have_no_rate() -> None:
    for target, fraction in (
        (np.ones((1, 1), dtype=bool), np.zeros((1, 1))),
        (np.zeros((1, 1), dtype=bool), np.ones((1, 1))),
    ):
        counted = eligibility_summary(target, np.zeros((1, 1), dtype=bool), fraction)
        assert counted["target_valid_aoi_effective_cells"] == 0
        assert counted["eligibility_rate"] is None
        assert counted["exclusion_rate"] is None


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.1])
def test_invalid_aoi_fractions_are_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="finite and in"):
        eligibility_summary(np.array([True]), np.array([True]), np.array([bad]))


def test_mismatched_shapes_are_refused() -> None:
    with pytest.raises(ValueError, match="shapes must match"):
        eligibility_summary(np.ones((2, 2)), np.ones((2, 2)), np.ones((1, 2)))


def test_eligible_cells_must_be_target_valid() -> None:
    with pytest.raises(ValueError, match="must be target-valid"):
        eligibility_summary(np.zeros((1, 1)), np.ones((1, 1)), np.ones((1, 1)))


def test_rate_table_pools_areas_rather_than_scene_rates() -> None:
    def counts(year: int, fraction: np.ndarray) -> dict[str, object]:
        target = np.ones((1, 2), dtype=bool)
        summary = eligibility_summary(target, np.array([[True, False]]), fraction)
        return {"scene_id": str(year), "year": year, "split": "train", "season": "JJA", **summary}

    rows = [counts(2021, np.array([[1, 0.5]])), counts(2022, np.array([[0.1, 1]]))]
    table = eligibility_rate_table(pd.DataFrame(rows))
    pooled = table.loc[table["grain"] == "all"].iloc[0]
    assert pooled["exclusion_rate"] == pytest.approx(1.5 / 2.6)
    assert pooled["target_valid_aoi_effective_cells"] == 2.6
    assert pooled["full_rectangle_target_valid_cells"] == 4
    assert pooled["full_rectangle_exclusion_rate"] == 0.5


def test_aoi_extent_zeroes_are_included_in_fraction(tmp_path: Path) -> None:
    """Nodata=0 and cells outside the raster must not inflate partial support."""
    transform = Affine(10, 0, 1000, 0, -10, 2000)
    path = tmp_path / "offset-aoi.tif"
    _write_tif(path, np.ones((10, 10), dtype=np.uint8), transform * Affine.translation(5, 0))
    with rasterio.open(path, "r+") as dst:
        dst.nodata = 0
    fraction = aoi_fraction_on_grid(str(path), GeoBox((20, 30), transform, "EPSG:25833"))
    assert fraction.tolist() == [[0.5, 0.5, 0], [0, 0, 0]]


def test_partial_edge_aoi_fraction_is_retained(tmp_path: Path) -> None:
    transform = Affine(10, 0, 1000, 0, -10, 2000)
    mask = np.zeros((10, 15), dtype=np.uint8)
    mask[:, 10:] = 1
    path = tmp_path / "edge-aoi.tif"
    _write_tif(path, mask, transform)
    fraction = aoi_fraction_on_grid(str(path), GeoBox(mask.shape, transform, "EPSG:25833"))
    assert fraction.tolist() == [[0, 0.5]]


def test_bottom_edge_preserves_all_aoi_pixels(tmp_path: Path) -> None:
    transform = Affine(10, 0, 1000, 0, -10, 2000)
    aoi = np.zeros((11, 160), dtype=np.uint8)
    aoi[-1, :153] = 1
    path = tmp_path / "aoi.tif"
    _write_tif(path, aoi, transform)
    fraction = aoi_fraction_on_grid(str(path), GeoBox((11, 160), transform, "EPSG:25833"))
    assert fraction.shape == (2, 16)
    assert fraction.sum() * 100 == pytest.approx(153)


@pytest.mark.parametrize("height,width", [(10, 15), (15, 15), (3, 7)])
def test_target_valid_edge_pairs_mark_only_valid_partial_cells(
    tmp_path: Path, height: int, width: int
) -> None:
    transform = Affine(10, 0, 1000, 0, -10, 2000)
    shape100 = ((height + 9) // 10, (width + 9) // 10)
    grid = GeoBox((height, width), transform, "EPSG:25833")
    flag = np.zeros(shape100, np.uint8)
    flag[-1, -1] = 1  # the last cell has an invalid target
    _write_tif(
        tmp_path / "lst.tif", np.full(shape100, 300, np.float32), transform * Affine.scale(10)
    )
    _write_tif(tmp_path / "flag.tif", flag, transform * Affine.scale(10))
    pairs = target_valid_edge_pairs(str(tmp_path / "lst.tif"), str(tmp_path / "flag.tif"), grid)
    present = np.minimum(10, height - 10 * np.arange(shape100[0])[:, None]) * np.minimum(
        10, width - 10 * np.arange(shape100[1])[None, :]
    )
    expected = {
        (int(r), int(c))
        for r, c in np.argwhere(present < 100)
        if (int(r), int(c)) != (shape100[0] - 1, shape100[1] - 1)
    }
    assert {(int(r), int(c)) for r, c in pairs} == expected


def test_edge_pairs_are_empty_on_a_complete_grid(tmp_path: Path) -> None:
    transform = Affine(10, 0, 1000, 0, -10, 2000)
    grid = GeoBox((20, 20), transform, "EPSG:25833")
    assert target_valid_edge_pairs("unused", "unused", grid).shape == (0, 2)


def test_misaligned_landsat_grid_is_refused(tmp_path: Path) -> None:
    grid = GeoBox((15, 15), Affine(10, 0, 1000, 0, -10, 2000), "EPSG:25833")
    shifted = Affine(10, 0, 1000, 0, -10, 2000) * Affine.scale(10) * Affine.translation(1, 0)
    _write_tif(tmp_path / "lst.tif", np.full((2, 2), 300, np.float32), shifted)
    _write_tif(tmp_path / "flag.tif", np.zeros((2, 2), np.uint8), shifted)
    with pytest.raises(GridMismatch, match="origins differ"):
        target_valid_edge_pairs(str(tmp_path / "lst.tif"), str(tmp_path / "flag.tif"), grid)


def test_gap_masks_cross_tab_support_and_edges() -> None:
    target = np.array([[True, True, False, True]])
    support = np.array([[100, 40, 100, 100]], dtype=np.int32)
    present = np.array([[100, 100, 100, 50]], dtype=np.int32)
    result = EligibilityResult(
        scene_id="s",
        year=2024,
        s2_scene_id="x",
        eligible=target & (support == 100) & (present == 100),
        target_valid=target,
        support=support,
        present=present,
        target_valid_cells=3,
        eligible_cells=1,
    )
    masks = _gap_masks(result)
    assert {name: int(mask.sum()) for name, mask in masks.items()} == {
        "target_valid_support_100": 1,
        "target_valid_support_lt_100": 1,
        "target_invalid_support_100": 1,
        "edge_lt_100": 1,
    }
