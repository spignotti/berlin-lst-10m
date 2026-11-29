"""The ported configs and code reproduce the facts recorded for the archived thesis run.

Three kinds of check:

* hashes recomputed from ``configs/`` plus ported code, compared with
  ``provenance/hashes.json`` and ``provenance/final_model.json``;
* the composed modeling config of every one of the 64 archived runs, compared with
  ``provenance/resolved_configs.json``;
* byte-identity of the data artifacts that live next to the configs (SSIM data
  range, spatial-holdout assignments). Their bytes contain the archive's bucket
  root, which this repository does not carry (placeholder ``gs://<data-bucket>``),
  so they are rebuilt with ``BLST_ARCHIVE_DATA_ROOT`` before hashing.

Environment:
  BLST_ARCHIVE_DATA_ROOT  ``gs://<bucket>`` of the archived data; tests that need the
                          real bucket root skip with a message when it is unset.
  BLST_ARCHIVE            local copy of the run archive (default ``~/vertex-runs``).
  BLST_OLD_REPO           checkout of the old working repository, read only
                          (default ``~/code/berlin-lst-downscaling``).

No test touches the test year 2025, the network or any cloud service.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pytest
import yaml

from blst.config import compose_config, config_root, launcher_overrides, resolved
from blst.data.ard.contract import contract_for_source
from blst.data.ard.landsat_target import landsat_schema_hash, policy_from_config
from blst.data.ard.s2_mosaic import s2_input_contract_hash
from blst.data.select.schema import policy_fingerprint
from blst.data.training.contracts import v6_training_policy_hash
from blst.data.training.patch_index import patch_index_policy_hash

REPO = Path(__file__).resolve().parents[2]
PROVENANCE = REPO / "provenance"
CONFIGS = REPO / "configs"
PLACEHOLDER_BUCKET = "gs://<data-bucket>"  # what resolved_configs.json and the data files carry


def _archive_dir() -> Path:
    return Path(os.environ.get("BLST_ARCHIVE", "~/vertex-runs")).expanduser()


def _old_repo() -> Path:
    return Path(os.environ.get("BLST_OLD_REPO", "~/code/berlin-lst-downscaling")).expanduser()


@pytest.fixture(scope="module")
def hashes() -> dict:
    return json.loads((PROVENANCE / "hashes.json").read_text())


@pytest.fixture(scope="module")
def final_model() -> dict:
    return json.loads((PROVENANCE / "final_model.json").read_text())


@pytest.fixture
def archive_data_root() -> str:
    root = os.environ.get("BLST_ARCHIVE_DATA_ROOT", "").rstrip("/")
    if not root:
        pytest.skip("BLST_ARCHIVE_DATA_ROOT is not set (gs://<bucket> of the archived data)")
    return root


@pytest.fixture
def placeholder_root(monkeypatch: pytest.MonkeyPatch) -> str:
    """Compose configs with the same anonymised root that resolved_configs.json uses."""
    monkeypatch.setenv("BLST_DATA_ROOT", PLACEHOLDER_BUCKET)
    return PLACEHOLDER_BUCKET


# ── hashes recomputed from configs + code ────────────────────────────


def test_selection_policy_hash(hashes: dict) -> None:
    cfg = compose_config("selection", "full_2017_2026_v4")
    recorded = hashes["selection_v4"]["policy_hash"]
    assert recorded == "bd114edd95cd5bb8"
    assert policy_fingerprint(cfg) == recorded
    assert hashes["selection_v4"]["bundle_id"].startswith(f"bundle-{recorded}-")


def test_ard_v10_schema_hashes(hashes: dict) -> None:
    ard = hashes["ard_v10"]

    # Landsat: schema version 7 plus the target policy token, from the v10 gap config.
    landsat_cfg = compose_config("ard", "landsat_ecostress_v10")
    st, qa = policy_from_config(landsat_cfg)
    landsat = landsat_schema_hash(contract_for_source("landsat-c2-l2").schema_version, st, qa)
    assert (
        [landsat] == ard["landsat-c2-l2"]["schema_hash_kinds"] == ["7|st=average|qa=native_bit_or"]
    )
    assert [str(contract_for_source("landsat-c2-l2").schema_version)] == ard["landsat-c2-l2"][
        "schema_version"
    ]

    # ECOSTRESS: plain schema version string (same config, second source).
    assert "ecostress" in landsat_cfg.sources
    eco = contract_for_source("ecostress").schema_version_str()
    assert [eco] == ard["ecostress"]["schema_hash_kinds"] == ard["ecostress"]["schema_version"]

    # Sentinel-2: schema 10 mosaic; per-scene hashes start with the recorded kind. The
    # per-scene input contracts depend on STAC item metadata (not local), so only the
    # kind and the config switches are checked here.
    s2_cfg = compose_config("ard", "sentinel2_mosaic_v10")
    assert s2_cfg.sentinel2.schema_version == 10
    assert s2_cfg.sentinel2.mosaic.enabled is True
    assert [str(s2_cfg.sentinel2.schema_version)] == ard["sentinel-2-l2a"]["schema_version"]
    kind = s2_input_contract_hash({}).split(":")[0]
    assert [kind] == ard["sentinel-2-l2a"]["schema_hash_kinds"]


def test_patch_index_policy_hash(hashes: dict, final_model: dict) -> None:
    recorded = hashes["patch_index_v3"]["index_policy_hash"]
    assert recorded == "79add7e6a0736fb9"
    assert patch_index_policy_hash() == recorded
    assert final_model["ssim_data_range"]["index_policy_hash"] == recorded


def test_training_policy_hash(hashes: dict, final_model: dict) -> None:
    """training/v3 policy hash from the features/v6 config hash.

    ``scaler.json`` is not local, but the policy hash depends on it only through its
    ``v3_config_hash`` field, which for the v6 release is the features/v6 config hash
    (``expected_training_policy_hash``). That value is recorded in hashes.json.
    """
    (features_hash,) = hashes["features_v6_config_hash"]
    recorded = hashes["training_v3_policy_hash"]
    assert recorded == "193fa9b23943a839"
    assert v6_training_policy_hash(features_hash) == recorded
    assert hashes["patch_index_v3"]["source_policy_hash"] == recorded
    assert final_model["ssim_data_range"]["source_policy_hash"] == recorded


def test_patch_index_and_training_configs_point_at_the_recorded_releases(
    placeholder_root: str,
) -> None:
    training = compose_config("training", "v3")
    index = compose_config("training", "patch_index_v3")
    assert training.features_root == f"{placeholder_root}/features/v6"
    assert index.source_root == f"{placeholder_root}/training/v3"
    assert index.output_root == f"{placeholder_root}/training/patch-index/v3"


def test_patch_cache_key(hashes: dict, final_model: dict) -> None:
    assert hashes["patch_cache_key"] == final_model["patch_cache"]["key"] == "7c2a942710258ac6"
    pytest.skip(
        "patch cache key 7c2a942710258ac6 needs inputs that are not local: the published "
        "patch_index.parquet (patch refs behind provenance_sha256), scaler.json (scaler_digest) "
        "and the arm's channel indices; only the recorded key itself is consistent here"
    )


@pytest.mark.archive
def test_dynamic_v6_config_hashes(hashes: dict) -> None:
    assert set(hashes["dynamic_v6_config_hash_by_source"]) == {
        "era5_land",
        "shadow_building",
        "shadow_vegetation",
    }
    compose_config("dynamic", "v6")  # the config itself must compose
    pytest.skip(
        "dynamic v6 config hashes need geometry_mapping.json (content hash), the AOI file "
        "fingerprint and the vegetation horizon hash; none of them is in the local archive "
        "(the local dynamic ledgers only repeat the recorded hashes)"
    )


@pytest.mark.archive
def test_features_v6_config_hash(hashes: dict) -> None:
    assert hashes["features_v6_config_hash"] == ["278427dea6ea41f0"]
    compose_config("features", "v6")
    pytest.skip(
        "features v6 config hash covers the fingerprints of the manifest, geometry mapping, "
        "ARD / static / dynamic ledgers, AOI mask and LoD coverage artifacts; those ledgers "
        "are not local (only the inference-state ledgers are)"
    )


# ── byte-identical data artifacts ────────────────────────────────────


def _original_bytes(path: Path, archive_root: str) -> bytes:
    """Bytes of a data file as archived: placeholder bucket replaced by the real root."""
    return path.read_bytes().replace(PLACEHOLDER_BUCKET.encode(), archive_root.encode())


def test_ssim_data_range_artifact(hashes: dict, final_model: dict, archive_data_root: str) -> None:
    path = CONFIGS / "modeling" / "ssim_data_range" / "v1.yaml"
    recorded = hashes["ssim_data_range_artifact_sha256"]
    assert recorded == final_model["ssim_data_range"]["artifact_sha256"]
    assert hashlib.sha256(_original_bytes(path, archive_data_root)).hexdigest() == recorded


def test_ssim_data_range_values(final_model: dict) -> None:
    """The artifact carries the values the final model recorded (no bucket needed)."""
    recorded = final_model["ssim_data_range"]
    art = yaml.safe_load((CONFIGS / "modeling" / "ssim_data_range" / "v1.yaml").read_text())
    for key in ("version", "data_range_k", "low_k", "high_k", "p_low", "p_high"):
        assert art[key] == recorded[key], key
    assert art["patch_index_fingerprints"]["index_policy_hash"] == recorded["index_policy_hash"]
    assert art["patch_index_fingerprints"]["source_policy_hash"] == recorded["source_policy_hash"]


# sha256 of the assignment files as archived (assignment_sha256 of the holdout runs).
SPATIAL_HOLDOUT_SHA256 = {
    "cv5-fold0.json": "e3408ae8d445a51eafdddbf3db4c3e04c5da801e5f4216dcad1704e08f0d5aa2",
    "cv5-fold1.json": "b3ddb890127f80c041b6c90fda32f87f5153bf8156d25e0c2caad67632e3ecaf",
    "cv5-fold2.json": "b81fa793aa64612d2bc24cc4bfb161680faef1e2805fbe197efa0b9fbb161682",
    "cv5-fold3.json": "75c4e8fc44a99f22f2bbb143bbeecf555ed13ba2f8d7a9773c861c0e16edff18",
    "cv5-fold4.json": "c120a3d3123f956bf06ef2cf6202eadb0413e053f0a50f6813f32961dc4ccb41",
    "v1.json": "ee12aadb02fe3178d53d501f040c24f428cae837356eeab619fbe9e5d2e01b58",
}


@pytest.mark.parametrize("name", sorted(SPATIAL_HOLDOUT_SHA256))
def test_spatial_holdout_assignment_bytes(name: str, archive_data_root: str) -> None:
    path = CONFIGS / "modeling" / "spatial_holdout" / name
    assert (
        hashlib.sha256(_original_bytes(path, archive_data_root)).hexdigest()
        == (SPATIAL_HOLDOUT_SHA256[name])
    )


# ── ported configs equal the old ones ────────────────────────────────

# The one deliberate difference to the archived repository: evaluate_test defaults to
# false here (the test year stays closed unless a run opts in).
INTENDED_CONFIG_DIFFS = {("modeling", "/evaluate_test")}


def _diff(a, b, path: str = "") -> list[tuple[str, object, object]]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append((f"{path}/{key}", a.get(key, "<absent>"), b.get(key, "<absent>")))
            else:
                out += _diff(a[key], b[key], f"{path}/{key}")
        return out
    return [] if a == b else [(path, a, b)]


def _ported_config_names() -> list[tuple[str, str]]:
    return sorted(
        (p.parent.name, p.stem)
        for p in CONFIGS.glob("*/*.yaml")
        if p.parent.name != "ablation"
        and p.parent.name != "ssim_data_range"
        and not p.stem.startswith("_")
    )


@pytest.mark.parametrize(("group", "name"), _ported_config_names())
def test_ported_config_equals_old_config(
    group: str, name: str, archive_data_root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Composed with the archive root, every ported config equals its old original."""
    old_root = _old_repo() / "configs"
    if not (old_root / group / f"{name}.yaml").is_file():
        pytest.skip(f"old repository not available at {old_root} (set BLST_OLD_REPO)")
    monkeypatch.setenv("BLST_DATA_ROOT", archive_data_root)
    new = resolved(compose_config(group, name))
    old = resolved(compose_config(group, name, root=old_root))
    diffs = [d for d in _diff(new, old) if (group, d[0]) not in INTENDED_CONFIG_DIFFS]
    assert diffs == []
    assert "YOUR-BUCKET" not in json.dumps(new)


# ── the 64 archived modeling runs ────────────────────────────────────

# Arm -> (config stem, mode name used in the output root). The mode is the launcher's
# mode string: the stem with dashes; holdout modes append "-spatial-holdout".
ARMS = {
    "L1": ("v6_l1", "v6-l1"),
    "L2": ("v6_l2", "v6-l2"),
    "L3": ("v6_l3", "v6-l3"),
    "L4": ("v6_l4", "v6-l4"),
    "L5": ("v6_l5", "v6-l5"),
    "LOO-M": ("v6_loo_morph", "v6-loo-morph"),
    "LOO-S": ("v6_loo_shadow", "v6-loo-shadow"),
    "NO-NDVI-NDWI": ("v6_no_ndvi_ndwi", "v6-no-ndvi-ndwi"),
    "NO-RED-NIR-IDX": ("v6_no_red_nir_index", "v6-no-red-nir-index"),
}
LABEL_RE = re.compile(
    r"^(?P<family>v6m|v6sh|v6cv)-(?P<commit>[0-9a-f]{7})-(?P<arm>.+?)"
    r"(?:-(?P<fold>cv5-fold\d))?-seed(?P<seed>\d+)-ep(?P<epochs>\d+)-cos(?P<notest>-notest)?$"
)

STORED = json.loads((PROVENANCE / "resolved_configs.json").read_text())

# Keys that may legitimately differ between a recomposed and a stored resolved config.
# Empty on purpose: with the launcher overrides reproduced (output_root included) and
# the data root anonymised the same way, all 64 configs match exactly. Add a key here,
# with the reason, only if a future change makes a run-time value unreproducible.
RUNTIME_KEY_ALLOWLIST: frozenset[str] = frozenset()


def _recompose(label: str, stored: dict) -> dict:
    m = LABEL_RE.match(label)
    assert m, label
    arm = m["arm"].upper()
    stem, mode = ARMS[arm]
    family = m["family"]
    holdout = family != "v6m"
    config_name = f"{stem}_spatial_holdout" if holdout else f"{stem}_locked"
    mode_name = f"{mode}-spatial-holdout" if holdout else mode
    seed = int(m["seed"])
    overrides = launcher_overrides(
        seed=seed,
        max_epochs=int(m["epochs"]),
        output_root=f"data/runs/{mode_name}/{label}/seed-{seed}",
        lr_schedule="cosine",
        skip_test=bool(m["notest"]),
        assignment=m["fold"],  # only the CV folds pass an assignment
        prebuilt_patch_cache=family == "v6m",  # ablation/v6_matrix.yaml: patch_cache: prebuilt
    )
    if family == "v6m":
        # The 27 matrix runs scored test once (evaluate_test true in their stored config).
        # The ported base defaults to false, so the opt-in is explicit here. Test year
        # 2025 is never read: this only composes a config.
        overrides.append("evaluate_test=true")
    return resolved(compose_config("modeling", config_name, overrides))


def test_all_64_runs_are_present() -> None:
    families = {}
    for label in STORED:
        families.setdefault(LABEL_RE.match(label)["family"], []).append(label)
    assert {k: len(v) for k, v in families.items()} == {"v6m": 27, "v6sh": 27, "v6cv": 10}


def test_matrix_labels_follow_v6_matrix_yaml() -> None:
    matrix = yaml.safe_load((CONFIGS / "ablation" / "v6_matrix.yaml").read_text())
    expected = {
        f"v6m-070b33c-{arm.lower()}-seed{seed}-ep{matrix['max_epochs']}-cos"
        for arm, spec in matrix["arms"].items()
        for seed in spec["seeds"]
    }
    assert expected == {k for k in STORED if k.startswith("v6m-")}
    assert (matrix["max_epochs"], matrix["lr_schedule"], matrix["early_stopping"]) == (
        40,
        "cosine",
        False,
    )
    assert matrix["patch_cache"] == "prebuilt"


@pytest.mark.parametrize("label", sorted(STORED))
def test_composed_modeling_config_equals_stored(label: str, placeholder_root: str) -> None:
    stored = STORED[label]
    composed = _recompose(label, stored)
    diffs = [d for d in _diff(composed, stored) if d[0].lstrip("/") not in RUNTIME_KEY_ALLOWLIST]
    assert diffs == []


def test_config_root_is_the_repo_configs_dir() -> None:
    assert config_root() == CONFIGS
