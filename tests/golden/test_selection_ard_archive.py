"""Archive golden: the new selection and ARD code against archived v4 / v10 run files.

Needs local copies of the archived inputs (``BLST_ARCHIVE``, default
``~/vertex-runs``); skips with a message when they are absent.

Sealed test year: every table is filtered to ``year != 2025`` at read time, before any
computation. Counts that include that year (report totals, whole-file hashes) are never
compared; checks use per-row values and the filtered subset only. Nothing is printed.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from blst.config import compose_config
from blst.data.ard.check import check_ledger
from blst.data.ard.contract import contract_for_source
from blst.data.ard.idempotency import reconcile
from blst.data.ard.ledger import Ledger
from blst.data.select.couple import couple_one_anchor
from blst.data.select.manifest import write_bundle
from blst.io.uri_mapping import CANONICAL_BUCKET

pytestmark = pytest.mark.archive

SEALED_YEAR = 2025


def _archive_root() -> Path:
    return Path(os.environ.get("BLST_ARCHIVE") or Path.home() / "vertex-runs")


def _paths() -> dict[str, Path]:
    root = _archive_root()
    paths = {
        "bundle": root / "analysis" / "methodik-belege" / "v4-bundle",
        "state": root / "inference" / "state",
    }
    needed = [
        paths["bundle"] / "manifest.parquet",
        paths["bundle"] / "pairings.parquet",
        paths["bundle"] / "manifest_report.json",
        paths["state"] / "pairings.parquet",
        paths["state"] / "manifest_report.json",
        paths["state"] / "ard_v10_ledger.parquet",
    ]
    missing = [p for p in needed if not p.exists()]
    if missing:
        pytest.skip(
            f"archive inputs not found under {root} (set BLST_ARCHIVE): "
            f"{len(missing)} of {len(needed)} files missing"
        )
    return paths


def _landsat_year(scene_id: str) -> int:
    return int(scene_id.split("_")[3][:4])


@pytest.fixture(scope="module")
def archive() -> dict:
    paths = _paths()
    bundle, state = paths["bundle"], paths["state"]

    manifest = pq.read_table(bundle / "manifest.parquet", filters=[("year", "!=", SEALED_YEAR)])
    ledger = pq.read_table(state / "ard_v10_ledger.parquet", filters=[("year", "!=", SEALED_YEAR)])

    def pairings(path: Path) -> pa.Table:
        table = pq.read_table(path)
        keep = [
            _landsat_year(s) != SEALED_YEAR for s in table.column("landsat_scene_id").to_pylist()
        ]
        return table.filter(pa.array(keep))

    def report(path: Path) -> dict:
        rep = json.loads(path.read_text())
        rep["dropped_anchors"] = [
            d for d in rep.get("dropped_anchors", []) if _landsat_year(d["scene_id"]) != SEALED_YEAR
        ]
        # Totals include the sealed year: drop them before anything can touch them.
        for key in ("counts", "dropped_reasons", "manifest_hash", "pairings_hash", "bundle_id"):
            rep.pop(key, None)
        return rep

    return {
        "manifest": manifest,
        "ledger": ledger,
        "pairings": pairings(bundle / "pairings.parquet"),
        "state_pairings": pairings(state / "pairings.parquet"),
        "report": report(bundle / "manifest_report.json"),
        "state_report": report(state / "manifest_report.json"),
    }


@pytest.fixture(scope="module")
def cfg():
    return compose_config("selection", "full_2017_2026_v4")


def _rows(table: pa.Table) -> list[dict]:
    return table.to_pylist()


def test_filter_removed_the_sealed_year(archive):
    years = {int(y) for y in archive["manifest"].column("year").to_pylist()}
    years |= {int(y) for y in archive["ledger"].column("year").to_pylist()}
    assert SEALED_YEAR not in years
    assert all(
        _landsat_year(s) != SEALED_YEAR
        for s in archive["pairings"].column("landsat_scene_id").to_pylist()
    )
    assert archive["manifest"].num_rows == 372


def test_state_copy_matches_bundle(archive):
    """The inference-state copy of pairings and report equals the bundle (filtered)."""
    assert archive["state_pairings"].equals(archive["pairings"])
    assert archive["state_report"] == archive["report"]


def test_pairing_arithmetic(archive):
    """dt_seconds, joint_clear_frac and the anchor/S2 references recomputed from the manifest."""
    by_id = {r["scene_id"]: r for r in _rows(archive["manifest"])}
    pairs = _rows(archive["pairings"])
    assert pairs
    for p in pairs:
        anchor = by_id[p["landsat_scene_id"]]
        s2 = by_id[p["sentinel2_scene_id"]]
        assert anchor["role"] == "anchor" and s2["role"] == "predictor"
        dt = abs(anchor["acquisition_datetime"] - s2["acquisition_datetime"])
        assert p["dt_seconds"] == int(dt.total_seconds())
        assert p["landsat_clear_px"] > 0
        frac = np.float32(p["joint_clear_px"] / p["landsat_clear_px"])
        assert p["joint_clear_frac"] == pytest.approx(float(frac), abs=1e-6)
        assert p["joint_clear_px"] <= p["landsat_clear_px"]


def test_scoring_and_tie_break_recomputed(archive, cfg):
    """couple_one_anchor reproduces the stored score; a worse decoy never wins."""
    by_id = {r["scene_id"]: r for r in _rows(archive["manifest"])}
    for p in _rows(archive["pairings"]):
        anchor = by_id[p["landsat_scene_id"]]
        s2 = by_id[p["sentinel2_scene_id"]]
        dt_days = p["dt_seconds"] / 86400.0
        winner = {
            "scene_id": s2["scene_id"],
            "datetime": s2["acquisition_datetime"],
            "year": s2["year"],
            "dt_days": dt_days,
            "clear_frac": p["joint_clear_px"] / p["landsat_clear_px"],
            "landsat_clear_px": p["landsat_clear_px"],
            "joint_clear_px": p["joint_clear_px"],
        }
        # Same clear fraction but one day further away: strictly lower score.
        later = {**winner, "scene_id": "ZZZ_decoy_later", "dt_days": dt_days + 1.0}
        # Same score and Δt, larger scene id: loses on the final tie-break.
        twin = {**winner, "scene_id": winner["scene_id"] + "~"}
        result = couple_one_anchor({"scene_id": anchor["scene_id"]}, [later, twin, winner], cfg)
        assert result["status"] == "coupled"
        assert result["s2"]["scene_id"] == s2["scene_id"]
        lam = 0.1
        expected = winner["clear_frac"] - lam * (dt_days / 3.0)
        assert result["score"] == pytest.approx(expected, rel=1e-12)
        # stored score is float32 and was computed from unrounded clear_frac and exact Δt
        assert float(p["score"]) == pytest.approx(result["score"], abs=1e-6)


def test_drop_gate_decisions(archive, cfg):
    """Dropped-anchor reasons agree with the configured AOI-overlap gate."""
    gate = float(cfg.landsat.anchor.min_aoi_overlap_frac)
    dropped = archive["report"]["dropped_anchors"]
    assert dropped
    reasons = Counter(d["reason"] for d in dropped)
    assert set(reasons) <= {
        "insufficient_aoi_overlap",
        "insufficient_clear_fraction",
        "no_s2_in_window",
        "no_s2_above_threshold",
    }
    for d in dropped:
        if d["reason"] == "insufficient_aoi_overlap":
            assert d["aoi_overlap_frac"] < gate
        elif "aoi_overlap_frac" in d:
            assert d["aoi_overlap_frac"] >= gate
    # no dropped anchor is also a coupled anchor
    coupled = set(archive["pairings"].column("landsat_scene_id").to_pylist())
    assert coupled.isdisjoint(d["scene_id"] for d in dropped)


def _rebuild_inputs(archive: dict) -> tuple[list[dict], list[dict], list[dict]]:
    rows = _rows(archive["manifest"])
    by_id = {r["scene_id"]: r for r in rows}
    coupled = []
    for p in _rows(archive["pairings"]):
        a = by_id[p["landsat_scene_id"]]
        s = by_id[p["sentinel2_scene_id"]]
        coupled.append(
            {
                "anchor": {
                    "scene_id": a["scene_id"],
                    "year": a["year"],
                    "datetime": a["acquisition_datetime"],
                    "item_href": a["item_href"],
                    "aoi_clear_px": a["aoi_clear_px"],
                    "aoi_total_px": a["aoi_total_px"],
                    "aoi_clear_frac": a["aoi_clear_frac"],
                    "cloud_cover": a["cloud_cover"],
                    "sun_azimuth": a["solar_azimuth"],
                    "sun_elevation": a["solar_elevation"],
                },
                "s2": {
                    "scene_id": s["scene_id"],
                    "year": s["year"],
                    "datetime": s["acquisition_datetime"],
                    "item_href": s["item_href"],
                    "aoi_clear_px": s["aoi_clear_px"],
                    "aoi_total_px": s["aoi_total_px"],
                    "aoi_clear_frac": s["aoi_clear_frac"],
                    "cloud_cover": s["cloud_cover"],
                    "s2_items": s["s2_items"],
                    "s2_mosaic_group": s["s2_mosaic_group"],
                },
                "landsat_clear_px": p["landsat_clear_px"],
                "joint_clear_px": p["joint_clear_px"],
                "joint_clear_frac": p["joint_clear_frac"],
                "score": p["score"],
            }
        )
    dropped = []
    for d in archive["report"]["dropped_anchors"]:
        anchor = {"scene_id": d["scene_id"]}
        anchor.update(
            {k: d[k] for k in ("aoi_total_px", "aoi_valid_px", "aoi_overlap_frac") if k in d}
        )
        dropped.append({"anchor": anchor, "reason": d["reason"]})
    eco = [
        {
            "granule_id": r["scene_id"],
            "year": r["year"],
            "datetime": r["acquisition_datetime"],
        }
        for r in rows
        if r["source"] == "ecostress"
    ]
    return coupled, dropped, eco


def test_bundle_rewrite_matches_archive(archive, cfg, tmp_path):
    """write_bundle on the filtered inputs reproduces the stored manifest and pairings rows."""
    coupled, dropped, eco = _rebuild_inputs(archive)
    out = {n: str(tmp_path / n) for n in ("manifest.parquet", "pairings.parquet", "report.json")}
    cutoff = archive["report"]["cutoff_utc"]
    result = write_bundle(
        coupled,
        dropped,
        eco,
        manifest_path=out["manifest.parquet"],
        pairings_path=out["pairings.parquet"],
        report_path=out["report.json"],
        cutoff_utc=cutoff,
        cfg=cfg,
    )
    new_manifest = pq.read_table(out["manifest.parquet"])
    new_pairings = pq.read_table(out["pairings.parquet"])
    assert new_manifest.drop_columns([]).to_pylist() == archive["manifest"].to_pylist()
    assert new_pairings.to_pylist() == archive["pairings"].to_pylist()

    new_report = json.loads(Path(out["report.json"]).read_text())
    assert new_report["policy_hash"] == archive["report"]["policy_hash"]
    assert new_report["schema_version"] == archive["report"]["schema_version"] == 4
    assert new_report["cutoff_utc"] == cutoff
    assert new_report["dropped_anchors"] == archive["report"]["dropped_anchors"]
    # Counts on the filtered subset, reasons per kept dropped anchor.
    want = Counter(d["reason"] for d in archive["report"]["dropped_anchors"])
    assert new_report["dropped_reasons"] == dict(want)
    assert result.n_coupled == archive["pairings"].num_rows
    assert result.n_dropped == len(archive["report"]["dropped_anchors"])
    assert result.n_ecostress == 6
    assert new_report["counts"]["unique_landsat"] == archive["pairings"].num_rows
    assert result.manifest_hash and result.pairings_hash


def test_ledger_verdict(archive):
    """check_ledger on the filtered ledger: keys equal, two gate exclusions, no real failure."""
    keys = {(r["scene_id"], r["source"]) for r in _rows(archive["manifest"])}
    verdict = check_ledger(keys, _rows(archive["ledger"]))
    assert verdict.ok, verdict.errors
    assert verdict.real_failures == []
    assert len(verdict.exclusions) == 2
    assert {e["source"] for e in verdict.exclusions} == {"sentinel-2-l2a"}
    assert verdict.done_by_source == {
        "landsat-c2-l2": 251,
        "ecostress": 6,
        "sentinel-2-l2a": verdict.expected_by_source["sentinel-2-l2a"] - 2,
    }
    for e in verdict.exclusions:
        assert float(e["missing_aoi_fraction"]) > float(e["max_missing_aoi_fraction"])


def test_ledger_verdict_detects_a_missing_scene(archive):
    keys = {(r["scene_id"], r["source"]) for r in _rows(archive["manifest"])}
    rows = _rows(archive["ledger"])
    victim = next(r for r in rows if r["source"] == "landsat-c2-l2")
    verdict = check_ledger(keys, [r for r in rows if r is not victim])
    assert not verdict.ok


def test_reconcile_on_the_ledger(archive, tmp_path, monkeypatch):
    """With every output file assumed present, only the gate-failed S2 rows are left to do."""
    import blst.io

    monkeypatch.setattr(blst.io, "exists", lambda _uri: True)
    # The archived URIs name the real buckets; point them at the configured data root so
    # the canonical-bucket guard accepts them (file existence is assumed above).
    table = archive["ledger"]
    for col in ("path_cog", "path_flag", "path_stac"):
        mapped = [
            None if v is None else re.sub(r"^gs://[^/]+/", CANONICAL_BUCKET, v)
            for v in table.column(col).to_pylist()
        ]
        table = table.set_column(
            table.schema.get_field_index(col), col, pa.array(mapped, pa.string())
        )
    path = tmp_path / "ledger.parquet"
    pq.write_table(table, path)
    ledger = Ledger.open(str(path))
    rows = _rows(archive["ledger"])
    todo_total: list[tuple] = []
    for source, version in (("sentinel-2-l2a", 10), ("landsat-c2-l2", 7), ("ecostress", 7)):
        scenes = [
            (r["scene_id"], r["source"], int(r["year"])) for r in rows if r["source"] == source
        ]
        todo = reconcile(scenes, ledger, contract_for_source(source, version))
        todo_total.extend(todo)
    failed = {r["scene_id"] for r in rows if r["status"] != "done"}
    assert {t[0] for t in todo_total} == failed
    assert {t[3] for t in todo_total} == {"retry"}
    # Stored version differs from the requested one: everything is scheduled again.
    s2_scenes = [
        (r["scene_id"], r["source"], int(r["year"]))
        for r in rows
        if r["source"] == "sentinel-2-l2a"
    ]
    again = reconcile(s2_scenes, ledger, contract_for_source("sentinel-2-l2a", 9))
    assert {t[3] for t in again} >= {"schema_changed"}
