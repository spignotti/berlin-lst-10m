"""Strict ARD release check: per-source done counts and gate exclusions (offline)."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from blst.data.ard.check import check_ledger, validate_release


def test_validate_release_fails_when_a_manifest_source_has_no_done_row(tmp_path, capsys) -> None:
    """The ledger carries every manifest key but none is done (a skipped gap pass).

    Key-set equality passes, yet each manifest source must still report its missing
    done rows.
    """
    manifest_path = tmp_path / "manifest.parquet"
    ledger_path = tmp_path / "ledger.parquet"
    pq.write_table(
        pa.table({"scene_id": ["L1", "E1"], "source": ["landsat-c2-l2", "ecostress"]}),
        manifest_path,
    )
    pq.write_table(
        pa.table(
            {
                "scene_id": ["L1", "E1"],
                "source": ["landsat-c2-l2", "ecostress"],
                "status": ["failed", "failed"],
            }
        ),
        ledger_path,
    )
    assert validate_release(str(ledger_path), str(manifest_path)) == 1
    out = capsys.readouterr().out
    assert "landsat-c2-l2: 0/1 done" in out
    assert "ecostress: 0/1 done" in out
    verdict = check_ledger(
        [("L1", "landsat-c2-l2"), ("E1", "ecostress")],
        pq.read_table(ledger_path).to_pylist(),
    )
    assert not verdict.ok
    assert "landsat-c2-l2: 0/1 done" in verdict.errors
    assert "ecostress: 0/1 done" in verdict.errors


def test_check_ledger_reports_key_mismatch_and_passes_clean_ledger() -> None:
    rows = [
        {"scene_id": "L1", "source": "landsat-c2-l2", "status": "done"},
        {"scene_id": "S1", "source": "sentinel-2-l2a", "status": "done"},
    ]
    clean = check_ledger([("L1", "landsat-c2-l2"), ("S1", "sentinel-2-l2a")], rows)
    assert clean.ok
    assert clean.done_by_source == {"landsat-c2-l2": 1, "sentinel-2-l2a": 1}

    bad = check_ledger([("L1", "landsat-c2-l2"), ("S2", "sentinel-2-l2a")], rows)
    assert not bad.ok
    assert any("Missing from ledger: 1 keys" in e for e in bad.errors)
    assert any("Extra in ledger: 1 keys" in e for e in bad.errors)
