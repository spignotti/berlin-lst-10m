"""Load the YAML settings (deep-merged in order), validate them and expand the run list."""

import os
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from blst.channels import VARIANTS
from blst.paths import DataTree


class Section(BaseModel):
    # extra="forbid" turns a misspelt key in an override file into an error.
    model_config = ConfigDict(extra="forbid", frozen=True)


class Grid(Section):
    crs: str
    origin: tuple[float, float]
    fine_m: int
    cell_m: int
    block_m: int


class Area(Section):
    bounds: tuple[float, float, float, float]


class Period(Section):
    years: list[int]
    months: list[int]
    end: date


class Select(Section):
    landsat_collection: str
    platforms: list[str]
    tier: str
    sentinel2_collection: str
    max_gap_days: float
    gap_penalty: float


class Landsat(Section):
    st_scale: float
    st_offset: float
    mask_bits: list[int]
    buffer_bits: list[int]
    buffer_m: float
    valid_min_k: float
    valid_max_k: float


class CloudShadow(Section):
    cloud_heights_m: tuple[float, float]
    height_step_m: float
    nir_drop: float
    reference: Literal["yearly_median"]
    min_clear: int
    cloud_classes: list[int]


class Sentinel2(Section):
    reflectance_scale: float
    baseline_offset: int
    mask_classes: list[int]
    shadow: CloudShadow


class Static(Section):
    canopy_threshold_m: float
    svf_radius_m: float
    svf_directions: int
    horizon_radius_m: float
    horizon_directions: int
    lod1_min_overlap: float
    imperviousness_fill_m: float
    vintages: dict[str, list[int]]


class Weather(Section):
    precip_hours: int
    bounds: tuple[float, float, float, float]


class Describe(Section):
    min_cells: int
    correlation: Literal["spearman"]
    features: list[str]
    overlap_patches: int


class Patches(Section):
    cells: int
    min_valid_share: float
    count_shares: list[float]
    block_positions: int
    folds: int


class Model(Section):
    depth: int
    base_channels: int
    coarse_offset_k: float
    coarse_scale_k: float


class Training(Section):
    batch_size: int
    lr: float
    weight_decay: float
    epochs: int
    warmup_epochs: int
    precision: str
    smooth_coarse: bool
    shifted_windows: bool
    ema: bool


class StageYears(Section):
    train_years: list[int]
    check_years: list[int] = []
    test_years: list[int] = []


class Stages(Section):
    development: StageYears
    comparison: StageYears
    maps: StageYears


class Run(Section):
    name: str
    stage: Literal["development", "comparison", "maps"]
    variant: str
    fold: int | None  # held-out fold; None trains on all positions
    seed: int
    training: Training

    @field_validator("variant")
    @classmethod
    def _known_variant(cls, v: str) -> str:
        if v not in VARIANTS:
            raise ValueError(f"unknown variant {v!r}")
        return v


class Forest(Section):
    trees: int
    max_features_grid: list[float]
    cells: int
    variants: list[str]


class Reference(Section):
    coarse: dict[str, Any]
    tsharp: dict[str, Any]
    forest: Forest


class Evaluate(Section):
    min_cells: int
    bootstrap_draws: int
    intervals: list[float]
    min_difference_k: float
    distance_classes_m: list[float]
    seed: int
    jump_max_excess: float
    group_min_cells: float
    group_min_days: int


class Correction(Section):
    passes: int


class Maps(Section):
    min_valid_share: float
    min_days: int
    fit_min_days: int
    extreme_share: float
    batch_size: int = 16


class ReferenceCheck(Section):
    grid_m: float
    local_window_m: float
    synthetic: bool = False  # demo: write and check a synthetic reference (reference check)


class Settings(Section):
    data: Path
    offline: bool
    # Folder or URL holding <run>/config.yaml and <run>/model.ckpt of the map runs: they are
    # fetched instead of trained, and the period may lie outside the stages' years.
    models: str | None = None
    grid: Grid
    area: Area
    period: Period
    select: Select
    landsat: Landsat
    sentinel2: Sentinel2
    static: Static
    weather: Weather
    describe: Describe
    patches: Patches
    model: Model
    training: Training
    stages: Stages
    runs: dict[str, Run]
    reference: Reference
    correction: Correction
    evaluate: Evaluate
    maps: Maps
    reference_check: ReferenceCheck

    @model_validator(mode="before")
    @classmethod
    def _expand_runs(cls, data: dict) -> dict:
        spec, base = data["runs"], data["training"]
        if "development" not in spec:  # already expanded, e.g. a dumped run config
            return data
        runs = [
            {**r, "stage": "development", "training": {**base, **r.get("training", {})}}
            for r in spec["development"]
        ]
        runs += [
            {"name": f"comparison-{v}-fold{k}", "stage": "comparison", "variant": v, "fold": k}
            | {"seed": k, "training": base}
            for v in spec["comparison"]["variants"]
            for k in range(data["patches"]["folds"])
        ]
        runs += [
            {"name": f"maps-{v}-seed{s}", "stage": "maps", "variant": v, "fold": None}
            | {"seed": s, "training": base}
            for v in spec["maps"]["variants"]
            for s in spec["maps"]["seeds"]
        ]
        names = [r["name"] for r in runs]
        if len(set(names)) != len(names):
            raise ValueError("run names are not unique")
        return {**data, "runs": {r["name"]: r for r in runs}}

    @model_validator(mode="after")
    def _consistent(self) -> "Settings":
        g = self.grid
        west, south, east, north = self.area.bounds
        for edge in (west - g.origin[0], g.origin[1] - north, east - west, north - south):
            if edge % g.block_m:
                raise ValueError("area bounds must lie on the 1 km blocks of the grid")
        for stage in (self.stages.development, self.stages.comparison, self.stages.maps):
            years = stage.train_years + stage.check_years + stage.test_years
            if not self.models and not set(years) <= set(self.period.years):
                raise ValueError(f"stage years {years} outside the period")
        for run in self.runs.values():
            if run.fold is not None and not 0 <= run.fold < self.patches.folds:
                raise ValueError(f"{run.name}: fold {run.fold} outside 0..{self.patches.folds - 1}")
        return self

    @property
    def paths(self) -> DataTree:
        return DataTree(self.data)

    @property
    def reference_names(self) -> list[str]:
        """Names under which the reference methods write predictions."""
        forests = [
            f"forest-{v}-fold{k}"
            for v in self.reference.forest.variants
            for k in range(self.patches.folds)
        ]
        return ["coarse", "tsharp", *forests]


def deep_merge(base: dict, override: dict) -> dict:
    """Merge override into base; nested dicts merge, everything else is replaced."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def read(file: str | Path) -> dict:
    """One YAML file; a top-level `extends: <file>` is read first and merged under it."""
    path = Path(file)
    data = yaml.safe_load(path.read_text()) or {}
    if base := data.pop("extends", None):
        data = deep_merge(read(path.parent / base), data)
    return data


def load(files: Iterable[str | Path] = ()) -> Settings:
    """Settings from YAML files, later files overriding earlier ones. Without files: the one
    named by BLST_CONFIG (the commands of `blst` set it), else config/full.yaml. BLST_YEAR
    replaces the period by that one summer."""
    files = list(files) or [os.environ.get("BLST_CONFIG", "config/full.yaml")]
    data: dict = {}
    for file in files:
        data = deep_merge(data, read(file))
    if year := os.environ.get("BLST_YEAR"):  # `blst maps`: one summer, in its own data folder
        period = data["period"] | {"years": [int(year)], "end": f"{year}-09-30"}
        data |= {"data": f"data-{year}", "period": period}
    if root := os.environ.get("BLST_DATA"):
        data["data"] = root
    return Settings.model_validate(data)
