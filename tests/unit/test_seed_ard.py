"""ARD v10 reuse seeding (blst-ard seed): verified rows, gaps, fail-closed cases.

Offline: ledgers, COG stand-ins and manifests live under tmp_path; object-store
existence is faked where a test needs gs:// URIs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from blst.config import compose_config
from blst.util import data_root, legacy_data_root

MANIFEST_V4_URI = f"{data_root()}/manifests/v4/2017-2026-cutoff-20260717T235959Z/manifest.parquet"
ARD_V10_ROOT = f"{data_root()}/ard/full/2017-2026-s2-mosaic-v10"


def _seed_row(source, scene_id, *, schema_hash, schema_version=7, status="done"):
    from blst.data.ard.ledger import LedgerRow

    return LedgerRow(
        scene_id=scene_id,
        source=source,
        year=2024,
        path_cog=f"cog-{scene_id}",
        path_flag=f"flag-{scene_id}",
        path_stac=None,
        status=status,
        schema_hash=schema_hash,
        schema_version=schema_version,
    )


def _good_hashes():
    from blst.data.ard.contract import contract_for_source
    from blst.data.ard.landsat_target import landsat_schema_hash

    landsat = landsat_schema_hash(
        contract_for_source("landsat-c2-l2").schema_version, "average", "native_bit_or"
    )
    ecostress = contract_for_source("ecostress").schema_version_str()
    return landsat, ecostress


def _load_seed_module():
    from blst.data.ard import seed

    return seed


def _seed_fixture(tmp_path, monkeypatch, rows, manifest_scenes):
    """Write COGs + source ledger + manifest under tmp_path.

    ``manifest_scenes`` lists the ``(scene_id, source)`` keys present in
    the v4 bundle; rows outside it model v4-dropped scenes.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from blst.data.ard.ledger import Ledger

    monkeypatch.chdir(tmp_path)
    for row in rows:
        if row.status == "done" and row.path_cog and row.path_flag:
            Path(row.path_cog).write_bytes(b"x")
            Path(row.path_flag).write_bytes(b"x")
    ledger = Ledger.open("source/ledger.parquet")
    for row in rows:
        ledger.upsert(row)
    Path("bundle").mkdir(parents=True, exist_ok=True)
    manifest = pa.table(
        {
            "scene_id": [sid for sid, _ in manifest_scenes],
            "source": [src for _, src in manifest_scenes],
        }
    )
    pq.write_table(manifest, "bundle/manifest.parquet")
    return "source/ledger.parquet", "bundle/manifest.parquet", "dest"


def test_seed_copies_done_rows_and_is_idempotent(tmp_path, monkeypatch) -> None:
    import os

    from blst.data.ard.ledger import Ledger

    landsat_hash, eco_hash = _good_hashes()
    source_uri, manifest_uri, dest_root = _seed_fixture(
        tmp_path,
        monkeypatch,
        [
            _seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash),
            _seed_row("ecostress", "E1", schema_hash=eco_hash),
            _seed_row("landsat-c2-l2", "LDROP", schema_hash=landsat_hash),
            _seed_row("sentinel-2-l2a", "S1", schema_hash="9", schema_version=9),
        ],
        [("L1", "landsat-c2-l2"), ("E1", "ecostress")],
    )
    module = _load_seed_module()

    summary = module.seed(source_uri, dest_root, manifest_uri)
    assert summary["staged"] == 2
    assert summary["skipped_not_in_manifest"] == 1
    dest = Ledger.open(os.path.join(dest_root, "ledger.parquet"))
    assert {(r.scene_id, r.source) for r in dest.scenes_for_source("landsat-c2-l2")} == {
        ("L1", "landsat-c2-l2")
    }
    assert {(r.scene_id, r.source) for r in dest.scenes_for_source("ecostress")} == {
        ("E1", "ecostress")
    }
    assert dest.scenes_for_source("sentinel-2-l2a") == []

    again = module.seed(source_uri, dest_root, manifest_uri)
    assert again["staged"] == 0
    assert again["skipped_identical"] == 2
    assert again["skipped_not_in_manifest"] == 1


def test_seed_dry_run_writes_nothing(tmp_path, monkeypatch) -> None:
    import os

    landsat_hash, _ = _good_hashes()
    source_uri, manifest_uri, dest_root = _seed_fixture(
        tmp_path,
        monkeypatch,
        [_seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash)],
        [("L1", "landsat-c2-l2")],
    )
    module = _load_seed_module()
    summary = module.seed(source_uri, dest_root, manifest_uri, dry_run=True)
    assert summary["staged"] == 1
    assert summary["copied"] == 0
    assert not os.path.exists(os.path.join(dest_root, "ledger.parquet"))


def test_seed_refuses_contract_mismatch(tmp_path, monkeypatch) -> None:
    import os

    landsat_hash, _ = _good_hashes()
    source_uri, manifest_uri, dest_root = _seed_fixture(
        tmp_path,
        monkeypatch,
        [
            _seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash),
            _seed_row(
                "landsat-c2-l2",
                "LBAD",
                schema_hash="6|st=average|qa=native_bit_or",
                schema_version=6,
            ),
        ],
        [("L1", "landsat-c2-l2"), ("LBAD", "landsat-c2-l2")],
    )
    module = _load_seed_module()
    with pytest.raises(RuntimeError, match="nothing written"):
        module.seed(source_uri, dest_root, manifest_uri)
    assert not os.path.exists(os.path.join(dest_root, "ledger.parquet"))


def test_seed_gaps_missing_cog_but_writes_verified_rows(tmp_path, monkeypatch) -> None:
    """A done row with a missing COG is a gap; verified rows still seed."""
    import os

    from blst.data.ard.ledger import Ledger

    landsat_hash, _ = _good_hashes()
    monkeypatch.chdir(tmp_path)
    Path("flag-L1").write_bytes(b"x")
    ledger = Ledger.open("source/ledger.parquet")
    ledger.upsert(_seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash))
    import pyarrow as pa
    import pyarrow.parquet as pq

    Path("bundle").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"scene_id": ["L1"], "source": ["landsat-c2-l2"]}),
        "bundle/manifest.parquet",
    )
    module = _load_seed_module()
    summary = module.seed("source/ledger.parquet", "dest", "bundle/manifest.parquet")
    # Missing COG (cog-L1 was never written) is a gap, not an abort.
    assert summary["staged"] == 0
    assert [(g["scene_id"], g["source"], g["reason"]) for g in summary["gaps"]] == [
        ("L1", "landsat-c2-l2", "missing_cog")
    ]
    # The verified-rows write still happened (ledger exists, empty of L1).
    dest = Ledger.open(os.path.join("dest", "ledger.parquet"))
    assert dest.get("L1", "landsat-c2-l2") is None


def test_seed_gaps_new_manifest_scene_without_reuse_row(tmp_path, monkeypatch) -> None:
    """A manifest key with no reuse row is a gap for the gap pass."""
    import os

    landsat_hash, _ = _good_hashes()
    source_uri, manifest_uri, dest_root = _seed_fixture(
        tmp_path,
        monkeypatch,
        [_seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash)],
        [("L1", "landsat-c2-l2"), ("LNEW", "landsat-c2-l2")],
    )
    module = _load_seed_module()
    summary = module.seed(source_uri, dest_root, manifest_uri)
    assert summary["staged"] == 1
    assert [(g["scene_id"], g["source"], g["reason"]) for g in summary["gaps"]] == [
        ("LNEW", "landsat-c2-l2", "missing_row")
    ]
    assert os.path.exists(os.path.join(dest_root, "ledger.parquet"))


def test_seed_gaps_not_done_manifest_row(tmp_path, monkeypatch) -> None:
    """A failed reuse row is a gap, not cover.

    The S2-only run_ard never writes that key, so the gap pass must
    process it; validate_ard would otherwise fail later as a key mismatch.
    """
    import os

    landsat_hash, _ = _good_hashes()
    source_uri, manifest_uri, dest_root = _seed_fixture(
        tmp_path,
        monkeypatch,
        [
            _seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash),
            _seed_row("landsat-c2-l2", "L2", schema_hash=landsat_hash, status="failed"),
        ],
        [("L1", "landsat-c2-l2"), ("L2", "landsat-c2-l2")],
    )
    module = _load_seed_module()
    summary = module.seed(source_uri, dest_root, manifest_uri)
    assert summary["staged"] == 1
    assert [(g["scene_id"], g["source"], g["reason"]) for g in summary["gaps"]] == [
        ("L2", "landsat-c2-l2", "not_done")
    ]
    assert os.path.exists(os.path.join(dest_root, "ledger.parquet"))


def test_seed_gap_list_is_complete_and_written_to_gap_out(tmp_path, monkeypatch) -> None:
    """The machine-readable gap list is never truncated; the log line is."""
    import json
    import os

    landsat_hash, eco_hash = _good_hashes()
    rows = [_seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash)]
    manifest = [("L1", "landsat-c2-l2")]
    # 12 further gap keys of mixed kinds (missing rows, non-done, and a
    # done row with a missing COG).
    for i in range(12):
        manifest.append((f"M{i:02d}", "ecostress"))
    rows.append(_seed_row("ecostress", "EFAIL", schema_hash=eco_hash, status="failed"))
    manifest.append(("EFAIL", "ecostress"))
    rows.append(_seed_row("ecostress", "ENOCG", schema_hash=eco_hash))
    manifest.append(("ENOCG", "ecostress"))
    source_uri, manifest_uri, dest_root = _seed_fixture(tmp_path, monkeypatch, rows, manifest)
    # ENOCG's COG must be absent while its flag exists.
    import pathlib

    (pathlib.Path("cog-ENOCG")).unlink(missing_ok=True)
    module = _load_seed_module()
    gap_out = os.path.join(dest_root, "seed_gaps.json")
    summary = module.seed(source_uri, dest_root, manifest_uri, gap_out=gap_out)
    assert summary["gap_count"] == 14
    assert len(summary["gaps"]) == 14
    on_disk = json.loads(pathlib.Path(gap_out).read_bytes())
    assert len(on_disk["gaps"]) == 14
    reasons = {(g["scene_id"], g["reason"]) for g in on_disk["gaps"]}
    assert ("M00", "missing_row") in reasons
    assert ("EFAIL", "not_done") in reasons
    assert ("ENOCG", "missing_cog") in reasons
    # Verified rows still seeded despite the gaps.
    assert summary["staged"] == 1


def test_seed_gap_rerun_is_idempotent(tmp_path, monkeypatch) -> None:
    """A rerun re-reports the same gaps and skips seeded rows."""
    landsat_hash, _ = _good_hashes()
    source_uri, manifest_uri, dest_root = _seed_fixture(
        tmp_path,
        monkeypatch,
        [
            _seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash),
            _seed_row("landsat-c2-l2", "L2", schema_hash=landsat_hash, status="failed"),
        ],
        [("L1", "landsat-c2-l2"), ("L2", "landsat-c2-l2")],
    )
    module = _load_seed_module()
    first = module.seed(source_uri, dest_root, manifest_uri)
    assert first["staged"] == 1
    second = module.seed(source_uri, dest_root, manifest_uri)
    assert second["staged"] == 0
    assert second["skipped_identical"] == 1
    assert second["gaps"] == first["gaps"]
    assert second["gap_count"] == 1


def _seed_gs_fixture(tmp_path, monkeypatch, rows, manifest_scenes, existing_uris):
    """Write a source ledger + manifest whose rows may carry gs:// URIs.

    No local COG files are written; ``module.exists`` is faked so exactly
    the URIs in ``existing_uris`` exist (local paths delegate to the real
    ``exists``). Returns ``(module, source_uri, manifest_uri,
    dest_root)``.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from blst.data.ard.ledger import Ledger

    monkeypatch.chdir(tmp_path)
    ledger = Ledger.open("source/ledger.parquet")
    for row in rows:
        ledger.upsert(row)
    Path("bundle").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "scene_id": [sid for sid, _ in manifest_scenes],
                "source": [src for _, src in manifest_scenes],
            }
        ),
        "bundle/manifest.parquet",
    )
    module = _load_seed_module()
    real_exists = module.exists

    def _fake_exists(uri) -> bool:
        s = str(uri)
        if s.startswith("gs://"):
            return s in existing_uris
        return bool(real_exists(uri))

    monkeypatch.setattr(module, "exists", _fake_exists)
    return module, "source/ledger.parquet", "bundle/manifest.parquet", "dest"


def _legacy_row(source, scene_id, *, schema_hash, schema_version=7, status="done"):
    """A reuse row whose stored provenance points at the retired bucket."""
    row = _seed_row(
        source, scene_id, schema_hash=schema_hash, schema_version=schema_version, status=status
    )
    stem = f"{legacy_data_root()}/ard/full/x/{source}/2024/{scene_id}"
    row.path_cog = f"{stem}/cog.tif"
    row.path_flag = f"{stem}/flag.tif"
    return row


def _canonical_copy(uri: str) -> str:
    from blst.io.uri_mapping import resolve_canonical_uri

    return resolve_canonical_uri(uri)


def test_seed_legacy_bucket_row_seeds_when_canonical_copy_exists(tmp_path, monkeypatch) -> None:
    """Legacy-bucket rows whose canonical copy exists seed unchanged.

    Stored URIs stay the legacy ones (provenance); downstream readers
    resolve at read time. A rerun is a no-op for the seeded row.
    """
    import os

    from blst.data.ard.ledger import Ledger

    landsat_hash, _ = _good_hashes()
    row = _legacy_row("landsat-c2-l2", "L1", schema_hash=landsat_hash)
    existing = {_canonical_copy(row.path_cog), _canonical_copy(row.path_flag)}
    module, source_uri, manifest_uri, dest_root = _seed_gs_fixture(
        tmp_path,
        monkeypatch,
        [row],
        [("L1", "landsat-c2-l2")],
        existing,
    )
    summary = module.seed(source_uri, dest_root, manifest_uri)
    assert summary["staged"] == 1
    assert summary["gaps"] == []
    assert summary["replaced_nondone"] == 0
    dest = Ledger.open(os.path.join(dest_root, "ledger.parquet"))
    seeded = dest.get("L1", "landsat-c2-l2")
    assert seeded is not None
    assert seeded.status == "done"
    # Stored URIs are kept as provenance, not rewritten.
    assert seeded.path_cog == row.path_cog
    assert seeded.path_flag == row.path_flag

    again = module.seed(source_uri, dest_root, manifest_uri)
    assert again["staged"] == 0
    assert again["skipped_identical"] == 1
    assert again["gaps"] == []


def test_seed_legacy_bucket_row_gaps_when_canonical_copy_missing(tmp_path, monkeypatch) -> None:
    """Legacy-bucket rows with no canonical copy stay gaps.

    The gap detail carries both the stored and the resolved URI.
    """
    landsat_hash, _ = _good_hashes()
    row = _legacy_row("landsat-c2-l2", "L1", schema_hash=landsat_hash)
    module, source_uri, manifest_uri, dest_root = _seed_gs_fixture(
        tmp_path,
        monkeypatch,
        [row],
        [("L1", "landsat-c2-l2")],
        set(),
    )
    summary = module.seed(source_uri, dest_root, manifest_uri)
    assert summary["staged"] == 0
    assert len(summary["gaps"]) == 1
    gap = summary["gaps"][0]
    assert (gap["scene_id"], gap["source"], gap["reason"]) == (
        "L1",
        "landsat-c2-l2",
        "missing_cog",
    )
    assert row.path_cog in gap["detail"]
    assert _canonical_copy(row.path_cog) in gap["detail"]


def test_seed_foreign_bucket_row_is_hard_error(tmp_path, monkeypatch) -> None:
    """A gs:// URI outside the canonical/legacy buckets aborts the seed.

    Fail-closed per ``uri_mapping``: a foreign bucket is never a gap and
    nothing (neither ledger nor gap file) is written.
    """
    import os

    landsat_hash, _ = _good_hashes()
    row = _seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash)
    row.path_cog = "gs://other-bucket/ard/cog.tif"
    row.path_flag = "gs://other-bucket/ard/flag.tif"
    module, source_uri, manifest_uri, dest_root = _seed_gs_fixture(
        tmp_path,
        monkeypatch,
        [row],
        [("L1", "landsat-c2-l2")],
        {row.path_cog, row.path_flag},
    )
    with pytest.raises(RuntimeError, match="nothing written"):
        module.seed(source_uri, dest_root, manifest_uri)
    assert not os.path.exists(os.path.join(dest_root, "ledger.parquet"))


def test_seed_replaces_nondone_dest_row(tmp_path, monkeypatch) -> None:
    """A non-done dest row for a now-verified key is replaced (logged).

    Models the VM rerun where the dest ledger holds a failed/pending row
    for a key the reuse ledger verifies: the verified reuse row wins. A
    rerun afterwards is a no-op.
    """
    import os

    from blst.data.ard.ledger import Ledger

    landsat_hash, _ = _good_hashes()
    source_uri, manifest_uri, dest_root = _seed_fixture(
        tmp_path,
        monkeypatch,
        [_seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash)],
        [("L1", "landsat-c2-l2")],
    )
    dest = Ledger.open(os.path.join(dest_root, "ledger.parquet"))
    failed = _seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash, status="failed")
    dest.upsert(failed)
    assert dest.get("L1", "landsat-c2-l2").status == "failed"

    module = _load_seed_module()
    summary = module.seed(source_uri, dest_root, manifest_uri)
    assert summary["staged"] == 1
    assert summary["replaced_nondone"] == 1
    assert summary["gaps"] == []
    dest = Ledger.open(os.path.join(dest_root, "ledger.parquet"))
    assert dest.get("L1", "landsat-c2-l2").status == "done"

    again = module.seed(source_uri, dest_root, manifest_uri)
    assert again["staged"] == 0
    assert again["skipped_identical"] == 1
    assert again["replaced_nondone"] == 0


def test_seed_refuses_overwrite_and_missing_source(tmp_path, monkeypatch) -> None:
    import os

    from blst.data.ard.ledger import Ledger

    landsat_hash, _ = _good_hashes()
    source_uri, manifest_uri, dest_root = _seed_fixture(
        tmp_path,
        monkeypatch,
        [_seed_row("landsat-c2-l2", "L1", schema_hash=landsat_hash)],
        [("L1", "landsat-c2-l2")],
    )
    module = _load_seed_module()
    assert module.seed(source_uri, dest_root, manifest_uri)["staged"] == 1

    dest = Ledger.open(os.path.join(dest_root, "ledger.parquet"))
    row = dest.get("L1", "landsat-c2-l2")
    assert row is not None
    row.path_cog = "cog-elsewhere"
    dest.upsert(row)
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        module.seed(source_uri, dest_root, manifest_uri)
    assert dest.get("L1", "landsat-c2-l2").path_cog == "cog-elsewhere"

    with pytest.raises(RuntimeError, match="source ledger missing"):
        module.seed("nope/ledger.parquet", "dest2", manifest_uri)


def test_ard_v10_gap_config_matches_seed_contracts() -> None:
    """The gap pass writes into the v10 root with the seeded contracts."""
    gap = compose_config("ard", "landsat_ecostress_v10")
    assert sorted(gap["sources"]) == ["ecostress", "landsat-c2-l2"]
    assert str(gap["manifest_uri"]).rstrip("/") == MANIFEST_V4_URI
    assert str(gap["output_root"]).rstrip("/") == ARD_V10_ROOT
    # Same Landsat policy the seeder verifies (area-mean + native bit-OR).
    base = compose_config("ard", "_base")
    assert str(base["landsat_st_resampling"]) == "average"
    assert str(base["landsat_qa_aggregation"]) == "native_bit_or"

    from blst.data.ard.contract import contract_for_source
    from blst.data.ard.landsat_target import landsat_schema_hash

    assert contract_for_source("landsat-c2-l2").schema_version == 7
    assert contract_for_source("ecostress").schema_version == 7
    assert landsat_schema_hash(7, "average", "native_bit_or") == "7|st=average|qa=native_bit_or"
