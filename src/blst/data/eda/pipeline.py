"""Build the read-only EDA tables for the published Berlin training release.

The default run scans every published scene and every ``no_eligible_cells`` scene of the
``train`` and ``validation`` splits, then writes Parquet tables, ``summary.json`` and per-scene
observations. A completed scene is skipped when its gap record is already in the output
directory. 2026 is inventory only.

The 2025 test split is closed. Without ``evaluate_test`` no manifest row, cell row, patch row,
raster or per-scene file of that split is read, and no table or count of it is built. With the
explicit opt-in the run reproduces the archived all-split tables.

``eligibility_rates.parquet`` is the primary eligibility/exclusion report: target-valid ∩ AOI,
weighted by 100 m fractions from the AOI mask. Full-rectangle fields and raw support
cross-tabs are secondary QA. No figure, map, dashboard or PDF is written.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from blst.data.eda.frames import (
    between_within_table,
    block_table,
    correlation_table,
    coverage_table,
    eligibility_rate_table,
    eligibility_summary,
    exclusion_table,
    feature_distribution_table,
    feature_names_in,
    feature_scale_table,
    hot_cold_table,
    inventory_table,
    lst_distribution_table,
    missing_scene_dates,
    neighbor_table,
    patch_acceptance_table,
    prepare_manifest,
    stadtstruktur_feature_table,
    stadtstruktur_lst_table,
    support_table,
)
from blst.data.eda.load import (
    acquisition_calendar,
    inside_cells,
    patch_index,
    read_json,
    scaler_payload,
    stadtstruktur_shares,
    training_cells,
    training_manifest,
)
from blst.data.eda.rules import (
    GAP_CLASSES,
    RELEASE_ID,
    ClosedSplitError,
    Roots,
    assert_no_closed_rows,
    eval_splits,
    proposal_b_fingerprint,
    require_open_split,
    scene_vintage,
    season_of_month,
)
from blst.data.eda.scan import aoi_fraction_on_grid, scan_scene, target_valid_edge_pairs
from blst.data.stadtstruktur.sources import RELEASE_ID as STADTSTRUKTUR_RELEASE_ID
from blst.data.training.contracts import NO_ELIGIBLE_CELLS_REASON, v6_training_policy_hash
from blst.data.training.paths import eligibility_provenance
from blst.grid import canon_grid_10m
from blst.io import RunLogSession, atomic_upload, log_event, resolve_canonical_uri

_LOGGER = logging.getLogger("blst.data.eda")

_NARROW = [
    "scene_id",
    "year",
    "month",
    "season",
    "split",
    "cell_id",
    "row",
    "col",
    "block_row",
    "block_col",
    "lst_k",
    "lst_c",
    "lst_anomaly_k",
]


@dataclass(frozen=True)
class RunOptions:
    """One EDA run. ``evaluate_test`` is the opt-in for the 2025 test split (off by default)."""

    output_dir: Path
    roots: Roots = field(default_factory=Roots.default)
    release_id: str = RELEASE_ID
    evaluate_test: bool = False
    tables_only: bool = False
    upload_uri: str = ""
    upload_only: bool = False


def _git_commit() -> str:
    try:
        return subprocess.check_output(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _upload_tree(source: Path, destination: str, evaluate_test: bool = False) -> None:
    """Upload a finished output directory; a directory built with the test opt-in needs it too."""
    summary = source / "summary.json"
    if summary.exists() and not evaluate_test:
        if json.loads(summary.read_text(encoding="utf-8")).get("evaluate_test") is not False:
            raise ClosedSplitError(
                f"{summary} was not written by a closed run; upload it with --evaluate-test"
            )
    root = destination.rstrip("/")
    for path in sorted(source.rglob("*")):
        if path.is_file():
            relative = path.relative_to(source).as_posix()
            atomic_upload(path, f"{root}/{relative}")


def _observation_path(output_dir: Path, scene_id: str) -> Path:
    return output_dir / "observations" / f"{scene_id}.parquet"


def _channel_names(path: Path) -> list[str]:
    """Feature roster stored in one observation Parquet."""
    import pyarrow.parquet as pq

    columns = list(pq.ParquetFile(path).schema_arrow.names)
    return feature_names_in(pd.DataFrame(columns=columns))


def _read_observations(paths: list[Path], columns: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(path, columns=columns) for path in paths]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def scenes_to_scan(manifest: pd.DataFrame, evaluate_test: bool = False) -> pd.DataFrame:
    """Published scenes and scenes excluded only because no cell was eligible.

    Only scenes of an open split qualify, so a closed test scene is never selected.
    """
    status = manifest["status"].astype(str)
    reason = manifest["exclusion_reason"].fillna("").astype(str)
    split = manifest["split"].astype(str)
    selected = ((status == "published") | (reason == NO_ELIGIBLE_CELLS_REASON)) & (
        split.isin(eval_splits(evaluate_test))
    )
    return manifest.loc[selected].sort_values("scene_id")


def _gap_path(output_dir: Path, scene_id: str) -> Path:
    return output_dir / "gaps" / f"{scene_id}.json"


def _marker_is_empty(path: Path) -> bool:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return bool(payload.get("empty"))


def _scan_one(
    output_dir: Path,
    row: pd.Series,
    calendar: pd.DataFrame,
    training_root: str,
    evaluate_test: bool = False,
) -> None:
    scene_id = str(row["scene_id"])
    # Before the cache lookup and before any raster: a closed scene is not touched at all.
    require_open_split(str(row["split"]), evaluate_test)
    marker = _gap_path(output_dir, scene_id)
    observation = _observation_path(output_dir, scene_id)
    arrays = output_dir / "gaps" / f"{scene_id}.npz"
    if marker.exists() and arrays.exists() and (observation.exists() or _marker_is_empty(marker)):
        with np.load(arrays) as cached:
            if "target_valid_edge" in cached:
                log_event(_LOGGER, logging.INFO, f"scene_skip {scene_id}")
                return
    provenance = read_json(eligibility_provenance(training_root, scene_id))
    inputs = provenance.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError(f"{scene_id}: provenance has no inputs")
    dated = calendar.loc[calendar["scene_id"] == scene_id]
    month = None if dated.empty else dated.iloc[0]["month"]
    missing = month is None or (isinstance(month, float) and np.isnan(month))
    month_value = None if missing else int(month)
    season = season_of_month(month_value)
    scanned = scan_scene(
        scene_id=scene_id,
        year=int(row["year"]),
        split=str(row["split"]),
        month=month_value,
        season=season,
        s2_scene_id=str(row["s2_scene_id"]),
        landsat_cog=resolve_canonical_uri(str(inputs["landsat_cog"])),
        landsat_flag=resolve_canonical_uri(str(inputs["landsat_flag"])),
        feature_stack=resolve_canonical_uri(str(row["feature_stack"])),
        feature_valid=resolve_canonical_uri(str(inputs["feature_valid"])),
        provenance=provenance,
        evaluate_test=evaluate_test,
    )
    eligible = scanned.gap_counts["target_valid_support_100"]
    if eligible != scanned.provenance_eligible:
        raise RuntimeError(
            f"{scene_id}: scanned eligible {eligible} != provenance {scanned.provenance_eligible}"
        )
    if eligible != int(row["eligible_cells"]):
        raise RuntimeError(
            f"{scene_id}: scanned eligible {eligible} != manifest {int(row['eligible_cells'])}"
        )
    edge_pairs = target_valid_edge_pairs(
        resolve_canonical_uri(str(inputs["landsat_cog"])),
        resolve_canonical_uri(str(inputs["landsat_flag"])),
        canon_grid_10m(),
    )
    if eligible:
        _write_frame(scanned.observations, observation)
    elif observation.exists():
        observation.unlink()
    arrays.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arrays,
        **{name: scanned.gap_cells[name] for name in GAP_CLASSES},
        target_valid_edge=edge_pairs,
    )
    _write_json(
        marker,
        {
            "scene_id": scene_id,
            "year": int(row["year"]),
            "season": season,
            "split": str(row["split"]),
            "empty": eligible == 0,
            "provenance_target_valid": scanned.provenance_target_valid,
            "provenance_eligible": scanned.provenance_eligible,
            **scanned.gap_counts,
        },
    )
    log_event(_LOGGER, logging.INFO, f"scene_done {scene_id} eligible={eligible}")


def _load_gap_markers(output_dir: Path, scene_ids: list[str]) -> list[dict[str, object]]:
    """Gap records of exactly the given scenes. No other file of the directory is opened."""
    return [
        json.loads(_gap_path(output_dir, scene_id).read_text(encoding="utf-8"))
        for scene_id in scene_ids
    ]


def _eligibility_rates(
    output_dir: Path,
    markers: list[dict[str, object]],
    aoi_fraction: np.ndarray,
) -> pd.DataFrame:
    """Apply reporting weights to retained support pairs, never training masks.

    Complete-cell classes and explicit target-valid edge records together
    cover the ceiling-sized 100 m grid. Edge records enter the denominator
    and exclusions, never eligibility. Raw cross-tabs remain rectangle QA.
    """
    rows = []
    for marker in markers:
        target = np.zeros(aoi_fraction.shape, dtype=bool)
        eligible = np.zeros(aoi_fraction.shape, dtype=bool)
        path = output_dir / "gaps" / f"{marker['scene_id']}.npz"
        with np.load(path) as payload:
            if "target_valid_edge" not in payload:
                raise ValueError(f"{path}: missing target_valid_edge; rerun scene scans")
            for name in (
                "target_valid_support_100",
                "target_valid_support_lt_100",
                "target_valid_edge",
            ):
                pairs = payload[name]
                target[pairs[:, 0], pairs[:, 1]] = True
                if name == "target_valid_support_100":
                    eligible[pairs[:, 0], pairs[:, 1]] = True
        expected = marker.get("provenance_target_valid")
        if expected is not None:
            if not isinstance(expected, (int, str)):
                raise ValueError(f"{path}: invalid provenance target-valid count")
            if int(target.sum()) != int(expected):
                raise ValueError(f"{path}: reporting target-valid count disagrees with provenance")
        rows.append(
            {
                **{name: marker[name] for name in ("scene_id", "year", "season", "split")},
                **eligibility_summary(target, eligible, aoi_fraction),
            }
        )
    return eligibility_rate_table(pd.DataFrame(rows))


def _unique_gap_table(output_dir: Path, markers: list[dict[str, object]]) -> pd.DataFrame:
    counts: dict[tuple[str, int, str, str], int] = defaultdict(int)
    unique: dict[tuple[str, int, str, str], set[tuple[int, int]]] = defaultdict(set)
    for marker in markers:
        with np.load(output_dir / "gaps" / f"{marker['scene_id']}.npz") as payload:
            for name in GAP_CLASSES:
                key = (str(marker["split"]), int(marker["year"]), str(marker["season"]), name)
                pairs = payload[name]
                counts[key] += int(pairs.shape[0])
                unique[key].update((int(row), int(col)) for row, col in pairs)
    rows = []
    for key, cells in unique.items():
        split, year, season, gap_class = key
        rows.append(
            {
                "split": split,
                "year": year,
                "season": season,
                "gap_class": gap_class,
                "n_scene_cells": counts[key],
                "n_unique_cells": len(cells),
            }
        )
    return pd.DataFrame(rows)


def _by_vintage(frame: pd.DataFrame, builder, shares: pd.DataFrame) -> pd.DataFrame:  # noqa: ANN001
    """Run a class-table builder once per urban-structure vintage of the scene years."""
    if frame.empty:
        return builder(frame, shares)
    vintages = frame["year"].astype(int).map(scene_vintage)
    pieces = [
        builder(frame.loc[vintages == vintage], shares)
        for vintage in sorted(int(value) for value in vintages.dropna().unique())
    ]
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True)


def _save(frame: pd.DataFrame, directory: Path, name: str) -> None:
    _write_frame(frame, directory / name)


def manifest_tables(
    manifest: pd.DataFrame,
    cells: pd.DataFrame,
    calendar: pd.DataFrame,
    inside: pd.DataFrame,
    patches: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """The four tables that need no raster: inventory, exclusions, coverage, patch acceptance."""
    prepared = prepare_manifest(manifest, calendar)
    return {
        "inventory_by_split_year_season.parquet": inventory_table(prepared, cells),
        "exclusions.parquet": exclusion_table(prepared),
        "coverage_cells.parquet": coverage_table(cells, inside),
        "patch_acceptance.parquet": patch_acceptance_table(prepared, patches),
    }


def _assemble(
    output_dir: Path,
    shares: pd.DataFrame,
    manifest: pd.DataFrame,
    scene_ids: list[str],
    evaluate_test: bool,
) -> dict[str, int]:
    paths = [
        _observation_path(output_dir, scene_id)
        for scene_id in scene_ids
        if _observation_path(output_dir, scene_id).exists()
    ]
    narrow = _read_observations(paths, _NARROW)
    if narrow.empty:
        raise RuntimeError("scan produced no eligible observations")
    assert_no_closed_rows(narrow, evaluate_test)
    tables = output_dir / "tables"
    _save(lst_distribution_table(narrow, "lst_k"), tables, "lst_distribution.parquet")
    _save(lst_distribution_table(narrow, "lst_anomaly_k"), tables, "lst_scene_anomaly.parquet")
    _save(between_within_table(narrow, "lst_k"), tables, "lst_between_within.parquet")
    _save(block_table(narrow), tables, "lst_block_1000m.parquet")
    _save(neighbor_table(narrow), tables, "neighbor_gradients.parquet")
    _save(hot_cold_table(narrow), tables, "hot_cold_counts.parquet")
    _save(support_table(shares, narrow), tables, "stadtstruktur_support.parquet")

    def lst_builder(part: pd.DataFrame, group_shares: pd.DataFrame) -> pd.DataFrame:
        return stadtstruktur_lst_table(part, group_shares, evaluate_test)

    _save(_by_vintage(narrow, lst_builder, shares), tables, "stadtstruktur_lst.parquet")

    feature_frames: list[pd.DataFrame] = []
    scale_frames: list[pd.DataFrame] = []
    profile_frames: list[pd.DataFrame] = []
    key_columns = ["scene_id", "year", "month", "season", "split", "row", "col"]
    channel_names = _channel_names(paths[0])
    for name in channel_names:
        column = _read_observations(paths, [*key_columns, name])
        feature_frames.append(feature_distribution_table(column))
        scale_frames.append(feature_scale_table(column))
        profile_frames.append(_by_vintage(column, stadtstruktur_feature_table, shares))
        del column
    _save(pd.concat(feature_frames, ignore_index=True), tables, "feature_distribution.parquet")
    _save(pd.concat(scale_frames, ignore_index=True), tables, "feature_within_between.parquet")
    _save(
        pd.concat(profile_frames, ignore_index=True),
        tables,
        "stadtstruktur_feature_profile.parquet",
    )

    wide = _read_observations(paths, ["scene_id", "lst_k", *channel_names])
    _write_frame(correlation_table(wide), tables / "correlation.parquet")
    population = {
        "n_observations": int(len(narrow)),
        "n_unique_cells": int(narrow["cell_id"].nunique()),
        "n_scenes_with_observations": int(narrow["scene_id"].nunique()),
        "n_nonfinite_lst": int(narrow["lst_k"].isna().sum()),
        "n_training_scenes": int((manifest["split"].astype(str) == "train").sum()),
    }
    del narrow, wide
    return population


def static_rules() -> dict[str, object]:
    """The fixed rules written into ``summary.json``."""
    return {
        "hot_quantile": 0.90,
        "cold_quantile": 0.10,
        "hot_cold": "A cell is hot at or above the scene q90, and cold at or below the scene q10.",
        "neighbor": (
            "4-neighborhood in the same scene. Both cells are eligible. "
            "A missing neighbor is omitted."
        ),
        "coarse_within_to_between": 0.01,
        "lst_unit": "K",
        "celsius": "lst_c = lst_k - 273.15",
        "feature_values": (
            "Mean of the 100 valid 10 m pixels in an eligible cell, in the "
            "published physical unit. Precipitation stays in mm. Shadows are "
            "the fraction of shadowed subpixels. These are not scaler outputs."
        ),
        "vintage": (
            "2017-2020 use 2020, 2021-2023 use the same year, "
            "2024-2025 use 2024. 2026 is unassigned."
        ),
        "weights": (
            "observation_area weights each scene-cell by class area. "
            "cell_area keeps one mean scene-anomaly per cell."
        ),
        "blocks": (
            "1 km blocks are groups of 100 canonical cells. "
            "Statistics use eligible 100 m cells only."
        ),
        "evaluation_limit": (
            "100 m LST describes the 1000-to-100 m learning problem. "
            "It does not validate a 10 m prediction."
        ),
    }


def summary_payload(
    *,
    roots: Roots,
    release_id: str,
    evaluate_test: bool,
    scaler: dict[str, object],
    population: dict[str, int],
    data_gaps: list[str],
    n_scenes_scanned: int,
    tables: list[str],
    git_commit: str,
) -> dict[str, object]:
    """The content of ``summary.json``. Pure; the run writes it."""
    return {
        "release_id": release_id,
        "evaluate_test": evaluate_test,
        "git_commit": git_commit,
        "training_root": roots.training,
        "features_root": roots.features,
        "stadtstruktur_root": roots.stadtstruktur,
        "stadtstruktur_release_id": STADTSTRUKTUR_RELEASE_ID,
        "patch_index_root": roots.patch_index,
        "v3_manifest": roots.v3_manifest,
        "training_policy_hash": expected_policy(scaler),
        "scaler_policy_hash": scaler.get("policy_hash"),
        "v3_config_hash": scaler.get("v3_config_hash"),
        "proposal_b_fingerprint": proposal_b_fingerprint(),
        "scaler_transform_policy": scaler.get("transform_policy"),
        "rules": static_rules(),
        "population": population,
        "n_scenes_scanned": n_scenes_scanned,
        "data_gaps": data_gaps,
        "tables": tables,
    }


def expected_policy(scaler: dict[str, object]) -> str:
    """Return the training policy hash the scaler must carry.

    The training/v3 release carries the v6 policy recorded in its own scaler payload; it is
    recomputed from the stored v6 config hash so a stale release fails closed.
    """
    v6_hash = scaler.get("v3_config_hash")
    if not v6_hash:
        raise RuntimeError("training/v3 scaler carries no v3_config_hash")
    return v6_training_policy_hash(str(v6_hash))


def _write_summary(
    options: RunOptions,
    *,
    scaler: dict[str, object],
    population: dict[str, int],
    data_gaps: list[str],
    n_scenes_scanned: int,
) -> None:
    tables = sorted(path.name for path in (options.output_dir / "tables").glob("*.parquet"))
    payload = summary_payload(
        roots=options.roots,
        release_id=options.release_id,
        evaluate_test=options.evaluate_test,
        scaler=scaler,
        population=population,
        data_gaps=data_gaps,
        n_scenes_scanned=n_scenes_scanned,
        tables=tables,
        git_commit=_git_commit(),
    )
    _write_json(options.output_dir / "summary.json", payload)


def fixed_data_gaps(evaluate_test: bool) -> list[str]:
    """The limits of the EDA that hold for every run, as written into ``summary.json``."""
    return [
        "The cause of a failed feature_valid subpixel is not stored and is not inferred.",
        "2026 is an inference reserve. It has no thermal or feature row.",
        "Scaler z-scores and log1p precipitation are not the physical EDA units.",
        (
            "2025 is described here, so this pass is not untouched holdout evidence."
            if evaluate_test
            else "The test split (2025) is closed: no scene, cell or patch row of it is read "
            "and no table covers it."
        ),
        "coverage_cells is spatial lattice coverage, not a target-valid eligibility rate. "
        "eligibility_rates uses target-valid ∩ AOI fractions; raw eligibility_gap counts "
        "are secondary full-rectangle QA.",
    ]


def _table_pass(
    options: RunOptions,
    manifest: pd.DataFrame,
    cells: pd.DataFrame,
    calendar: pd.DataFrame,
    inside: pd.DataFrame,
    patches: pd.DataFrame,
) -> list[str]:
    tables = options.output_dir / "tables"
    for name, frame in manifest_tables(manifest, cells, calendar, inside, patches).items():
        _save(frame, tables, name)
    audit_columns = [
        "scene_id",
        "year",
        "split",
        "status",
        "eligible_cells",
        "exclusion_reason",
        "s2_scene_id",
    ]
    _write_frame(manifest.loc[:, audit_columns], options.output_dir / "audit" / "manifest.parquet")
    gaps = missing_scene_dates(manifest, calendar)
    data_gaps = fixed_data_gaps(options.evaluate_test)
    if gaps:
        data_gaps.append(f"Scenes without an acquisition month: {', '.join(gaps)}")
    return data_gaps


def run(options: RunOptions) -> None:
    """Run the EDA (or only upload an existing output directory)."""
    output_dir = options.output_dir
    roots = options.roots
    if options.upload_only:
        if not options.upload_uri:
            raise SystemExit("--upload-only requires --upload-uri")
        _upload_tree(output_dir, options.upload_uri, options.evaluate_test)
        print(f"uploaded {output_dir} to {options.upload_uri}")
        return
    evaluate_test = options.evaluate_test
    output_dir.mkdir(parents=True, exist_ok=True)
    with RunLogSession(str(output_dir), pipeline="eda", run_id=options.release_id):
        log_event(_LOGGER, logging.INFO, f"eda_start evaluate_test={evaluate_test}")
        manifest = training_manifest(roots.training, evaluate_test)
        scene_ids = list(manifest["scene_id"].astype(str))
        cells = training_cells(roots.training, evaluate_test)
        calendar = acquisition_calendar(roots.v3_manifest, scene_ids)
        inside = inside_cells(roots.stadtstruktur)
        shares = stadtstruktur_shares(roots.stadtstruktur)
        patches = patch_index(roots.patch_index, scene_ids)
        scaler = scaler_payload(roots.training)
        if scaler.get("policy_hash") != expected_policy(scaler):
            raise RuntimeError("published scaler policy hash does not match the v6 policy")
        data_gaps = _table_pass(options, manifest, cells, calendar, inside, patches)
        if options.tables_only:
            _write_summary(
                options,
                scaler=scaler,
                population={"n_observations": 0},
                data_gaps=[*data_gaps, "Raster scan was not run."],
                n_scenes_scanned=0,
            )
            print(f"tables only: {output_dir}")
            return
        selected = scenes_to_scan(manifest, evaluate_test)
        for _, scene in selected.iterrows():
            _scan_one(output_dir, scene, calendar, roots.training, evaluate_test)
        scanned_ids = list(selected["scene_id"].astype(str))
        markers = _load_gap_markers(output_dir, scanned_ids)
        tables = output_dir / "tables"
        _save(pd.DataFrame(markers), tables, "eligibility_gap.parquet")
        _save(_unique_gap_table(output_dir, markers), tables, "eligibility_gap_cells.parquet")
        fraction = aoi_fraction_on_grid(roots.aoi_mask, canon_grid_10m())
        _save(
            _eligibility_rates(output_dir, markers, fraction), tables, "eligibility_rates.parquet"
        )
        outside = coverage_table(cells, inside)
        outside_all = outside.loc[outside["grain"] == "all"].iloc[0]
        n_outside = int(outside_all["n_unique_eligible_outside"])
        if n_outside:
            data_gaps.append(f"{n_outside} eligible cells fall outside the inside-AOI lattice.")
        population = _assemble(output_dir, shares, manifest, scanned_ids, evaluate_test)
        _write_summary(
            options,
            scaler=scaler,
            population=population,
            data_gaps=data_gaps,
            n_scenes_scanned=len(markers),
        )
        log_event(_LOGGER, logging.INFO, f"eda_done observations={population['n_observations']}")
    if options.upload_uri:
        _upload_tree(output_dir, options.upload_uri, evaluate_test)
        print(f"uploaded {output_dir} to {options.upload_uri}")
    print(f"eda tables: {output_dir}")
