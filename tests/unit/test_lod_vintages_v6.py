"""Historical LoD vintages into the v6 roots (step 4b), with offline fakes.

Covers the config wiring (v6 roots, vintages, SVF radius 10 cells), the expected ledger items,
the fail-closed derived-ledger gate, and the runner orchestration: all vintages built, idempotent
rerun, fail-closed on a derive error, a rebuilt morphology forcing the derived rebuild.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from blst.config import compose_config
from blst.data.static.cli import main as static_cli
from blst.util import data_root


def test_lod_vintages_v6_config_points_at_v6_roots() -> None:
    cfg = OmegaConf.to_container(compose_config("lod_vintages", "v6", []), resolve=True)
    sources = f"{data_root()}/static/sources/lod2-area-exact-v2"
    derived = f"{data_root()}/static/derived/lod2-area-exact-v2"
    assert str(cfg["source_root"]).rstrip("/") == sources
    assert str(cfg["derived_root"]).rstrip("/") == derived
    assert str(cfg["raw_root"]).rstrip("/") == data_root()
    assert [int(v) for v in cfg["vintages"]] == [2017, 2021, 2022]
    assert int(cfg["svf_max_radius"]) == 10
    assert int(cfg["svf_n_directions"]) == 16
    # Same derived geometry parameters as the 2024 v6 bundle.
    v6 = OmegaConf.to_container(compose_config("static_derived", "v6", []), resolve=True)
    assert int(v6["svf_max_radius"]) == int(cfg["svf_max_radius"])
    assert int(v6["svf_n_directions"]) == int(cfg["svf_n_directions"])
    assert int(v6["horizon_max_radius_m"]) == int(cfg["horizon_max_radius_m"])
    assert str(v6["source_root"]).rstrip("/") == sources
    assert str(v6["derived_root"]).rstrip("/") == derived


def test_expected_items_cover_three_vintages_and_four_products() -> None:
    from blst.data.static.lod_vintages_v6 import (
        expected_derived_items,
        expected_source_items,
    )

    cfg = OmegaConf.create({"vintages": [2017, 2021, 2022]})
    assert expected_source_items(cfg) == [
        ("lod2_morphology_2017", "lod2_morphology", "2017"),
        ("lod2_morphology_2021", "lod2_morphology", "2021"),
        ("lod2_morphology_2022", "lod2_morphology", "2022"),
    ]
    derived = expected_derived_items(cfg)
    assert len(derived) == 12
    geometries = {period for _, _, period in derived}
    assert geometries == {
        "dgm1-2021__lod2-2017__vh-2020",
        "dgm1-2021__lod2-2021__vh-2020",
        "dgm1-2021__lod2-2022__vh-2020",
    }
    products = {source for _, source, _ in derived}
    assert products == {"building_dsm", "combined_dsm", "horizon_building", "svf"}


def _row(item_id: str, source: str, period: str, status: str, **kw):
    from blst.data.static.ledger import SecondaryLedgerRow

    return SecondaryLedgerRow(
        item_id=item_id,
        source=source,
        period_or_vintage=period,
        status=status,
        run_id="test",
        config_hash="hash",
        output_uri=kw.get("output_uri"),
        completion_uri=kw.get("completion_uri"),
        last_error=kw.get("last_error"),
    )


def test_check_ledger_derived_is_fail_closed(tmp_path: Path) -> None:
    from blst.data.static.ledger import SecondaryLedger
    from blst.data.static.paths import derived_ledger_path

    def check(root: Path) -> int:
        return static_cli(["check-ledger", "derived", "--root", str(root)])

    root = tmp_path / "derived"
    root.mkdir()
    # Missing ledger -> FAIL.
    assert check(root) == 1

    led = SecondaryLedger.open(derived_ledger_path(str(root)))
    led.upsert(_row("building_dsm", "building_dsm", "g", "failed", last_error="boom"))
    assert check(root) == 1

    led3_root = tmp_path / "derived3"
    led3_root.mkdir()
    cog = led3_root / "a.tif"
    comp = led3_root / "complete.json"
    cog.write_bytes(b"x")
    comp.write_bytes(b"{}")
    led3 = SecondaryLedger.open(derived_ledger_path(str(led3_root)))
    led3.upsert(
        _row(
            "building_dsm",
            "building_dsm",
            "g",
            "done",
            output_uri=str(cog),
            completion_uri=str(comp),
        )
    )
    assert check(led3_root) == 0


# ── 6. runner orchestration (offline fakes) ─────────────────────────


def _runner_config(tmp_path: Path):
    return OmegaConf.create(
        {
            "raw_root": data_root(),
            "source_root": str(tmp_path / "sources"),
            "derived_root": str(tmp_path / "derived"),
            "vintages": [2017, 2021, 2022],
            "svf_max_radius": 10,
            "svf_n_directions": 16,
            "horizon_max_radius_m": 200,
        }
    )


class _Fakes:
    """Offline doubles for the GCS-bound lod_vintages.py entry points."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.manifests: list[int] = []
        self.morphology_calls: list[int] = []
        self.derive_calls: list[tuple[int, list[str]]] = []
        self.fail_derive: set[int] = set()

    @contextmanager
    def materialize(self, spec, raw_root):
        del raw_root
        yield SimpleNamespace(
            spec=spec,
            sha256="abc123",
            byte_count=10,
            member_count=2,
            member_names=["LoD2_001_0001_x.xml", "LoD2_001_0002_x.xml"],
        )

    def publish_manifest(self, manifest, source_root):
        del source_root
        self.manifests.append(int(manifest.vintage))
        return f"raw_manifest_{manifest.vintage}.json"

    def publish_morphology(
        self,
        vintage,
        source_root,
        run_id,
        *,
        lod1_mat=None,
        lod2_mat=None,
        raw_root=None,
        grid=None,
    ):
        del source_root, run_id, lod1_mat, lod2_mat, raw_root, grid
        from blst.data.static.lod_vintages import MorphologyArtifacts

        self.morphology_calls.append(int(vintage))
        cog = self.tmp_path / f"lod2_morphology_{vintage}.tif"
        comp = self.tmp_path / f"lod2_morphology_{vintage}.complete.json"
        cog.write_bytes(b"x")
        comp.write_bytes(b"{}")
        return (
            MorphologyArtifacts(
                cog_uri=str(cog),
                stac_uri=str(self.tmp_path / f"lod2_morphology_{vintage}.stac.json"),
                provenance_uri=str(self.tmp_path / f"lod2_morphology_{vintage}.prov.json"),
                completion_uri=str(comp),
                archive_uri="archive",
                archive_sha256="abc123",
                archive_byte_count=10,
                raw_manifest_uri="manifest",
            ),
            SimpleNamespace(retained=0, rejected=0),
        )

    def derive(self, vintage, source_root, derived_root, run_id, **kwargs):
        from blst.data.static.ledger import SecondaryLedger
        from blst.data.static.lod_vintages import vintage_geometry_id
        from blst.data.static.paths import derived_ledger_path

        products = sorted(kwargs.get("products") or [])
        self.derive_calls.append((int(vintage), products))
        assert kwargs.get("svf_max_radius") == 10
        assert kwargs.get("upstream_source_root") == source_root
        assert kwargs.get("upstream_derived_root") == derived_root
        if int(vintage) in self.fail_derive:
            raise RuntimeError(f"boom-{vintage}")
        led = SecondaryLedger.open(derived_ledger_path(derived_root))
        for product in products:
            cog = self.tmp_path / f"{vintage}_{product}.tif"
            comp = self.tmp_path / f"{vintage}_{product}.complete.json"
            cog.write_bytes(b"x")
            comp.write_bytes(b"{}")
            led.upsert(
                _row(
                    product,
                    product,
                    vintage_geometry_id(int(vintage)),
                    "done",
                    output_uri=str(cog),
                    completion_uri=str(comp),
                )
            )
        return {"vintage": vintage, "artifacts": {}}


def _install_fakes(monkeypatch: pytest.MonkeyPatch, fakes: _Fakes):
    from blst.data.static import lod_vintages_v6 as core

    monkeypatch.setattr(core, "materialize_vintage_archive", fakes.materialize)
    monkeypatch.setattr(core, "publish_raw_archive_manifest", fakes.publish_manifest)
    monkeypatch.setattr(core, "publish_vintage_morphology", fakes.publish_morphology)
    monkeypatch.setattr(core, "derive_vintage_products", fakes.derive)
    return core


def test_runner_builds_all_vintages_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = _Fakes(tmp_path)
    core = _install_fakes(monkeypatch, fakes)

    assert core.run_lod_vintages_v6(_runner_config(tmp_path), run_id="r1") == 0
    # 2017 publishes both the LoD1-2017 and the LoD2-2021 manifests.
    assert fakes.manifests == [2017, 2021, 2021, 2022]
    assert fakes.morphology_calls == [2017, 2021, 2022]
    assert [v for v, _ in fakes.derive_calls] == [2017, 2021, 2022]
    assert all(
        products == ["building_dsm", "combined_dsm", "horizon_building", "svf"]
        for _, products in fakes.derive_calls
    )
    # Morphology contracts match the 2024 v6 product: same builder, same
    # ranges, and the ledger rows carry the vintage config hash that
    # reconcile compares on rerun.
    from blst.data.static.ledger import SecondaryLedger
    from blst.data.static.lod2 import (
        config_hash_for_vintage,
        contract_for_lod2_morphology,
    )

    assert contract_for_lod2_morphology().output_bands[0].valid_range == (0.0, 400.0)
    src_led = SecondaryLedger.open(str(tmp_path / "sources" / "ledger.parquet"))
    for vintage in (2017, 2021, 2022):
        row = src_led.get(f"lod2_morphology_{vintage}", "lod2_morphology", str(vintage))
        assert row is not None and row.status == "done"
        assert row.config_hash == config_hash_for_vintage(vintage)

    # Rerun is a no-op (ledger reconcile skips done rows).
    n_manifests = len(fakes.manifests)
    n_derive = len(fakes.derive_calls)
    assert core.run_lod_vintages_v6(_runner_config(tmp_path), run_id="r2") == 0
    assert len(fakes.manifests) == n_manifests
    assert fakes.morphology_calls == [2017, 2021, 2022]
    assert len(fakes.derive_calls) == n_derive


def test_runner_fails_closed_on_derive_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = _Fakes(tmp_path)
    fakes.fail_derive = {2022}
    core = _install_fakes(monkeypatch, fakes)

    assert core.run_lod_vintages_v6(_runner_config(tmp_path), run_id="r1") == 1

    from blst.data.static.ledger import SecondaryLedger
    from blst.data.static.paths import derived_ledger_path

    led = SecondaryLedger.open(derived_ledger_path(str(tmp_path / "derived")))
    row = led.get("svf", "svf", "dgm1-2021__lod2-2022__vh-2020")
    assert row is not None and row.status == "failed"


def test_morphology_rebuild_forces_derived_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reprocessed morphology invalidates done derived rows (Bugbot).

    Pre-populate both ledgers as done, but with a stale morphology config
    hash: reconcile reprocesses the morphology, and the run must rebuild
    the full derived bundle instead of leaving stale horizons/SVF behind
    done rows.
    """
    from blst.data.static.ledger import SecondaryLedger
    from blst.data.static.lod2 import config_hash_for_vintage
    from blst.data.static.lod_vintages import vintage_geometry_id
    from blst.data.static.paths import derived_ledger_path

    cfg = _runner_config(tmp_path)
    src_led = SecondaryLedger.open(str(tmp_path / "sources" / "ledger.parquet"))
    cog = tmp_path / "old_morph.tif"
    comp = tmp_path / "old_morph.complete.json"
    cog.write_bytes(b"x")
    comp.write_bytes(b"{}")
    for vintage in (2017, 2021, 2022):
        src_led.upsert(
            _row(
                f"lod2_morphology_{vintage}",
                "lod2_morphology",
                str(vintage),
                "done",
                output_uri=str(cog),
                completion_uri=str(comp),
            )
        )
        # 2017/2022 keep the current hash (skipped); 2021 is stale.
        row = src_led.get(f"lod2_morphology_{vintage}", "lod2_morphology", str(vintage))
        assert row is not None
        row.config_hash = "stale-hash" if vintage == 2021 else config_hash_for_vintage(vintage)
        src_led.upsert(row)
    derived_led = SecondaryLedger.open(derived_ledger_path(str(tmp_path / "derived")))
    for vintage in (2017, 2021, 2022):
        geometry_id = vintage_geometry_id(vintage)
        for product in ("building_dsm", "combined_dsm", "horizon_building", "svf"):
            pcog = tmp_path / f"old_{vintage}_{product}.tif"
            pcomp = tmp_path / f"old_{vintage}_{product}.complete.json"
            pcog.write_bytes(b"x")
            pcomp.write_bytes(b"{}")
            derived_led.upsert(
                _row(
                    product,
                    product,
                    geometry_id,
                    "done",
                    output_uri=str(pcog),
                    completion_uri=str(pcomp),
                )
            )

    fakes = _Fakes(tmp_path)
    core = _install_fakes(monkeypatch, fakes)
    assert core.run_lod_vintages_v6(cfg, run_id="r1") == 0

    # Only the stale-hash vintage reprocessed its morphology ...
    assert fakes.morphology_calls == [2021]
    # ... but its full derived bundle was rebuilt despite done rows.
    assert (2021, ["building_dsm", "combined_dsm", "horizon_building", "svf"]) in (
        fakes.derive_calls
    )
    assert [v for v, _ in fakes.derive_calls] == [2021]
    # The rebuilt morphology row carries the current vintage hash.
    row = SecondaryLedger.open(str(tmp_path / "sources" / "ledger.parquet")).get(
        "lod2_morphology_2021", "lod2_morphology", "2021"
    )
    assert row is not None and row.config_hash == config_hash_for_vintage(2021)


def test_derived_done_row_with_missing_artifacts_is_rebuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A done derived row whose artifacts no longer resolve is reprocessed."""
    from blst.data.static.ledger import SecondaryLedger
    from blst.data.static.lod2 import config_hash_for_vintage
    from blst.data.static.lod_vintages import vintage_geometry_id
    from blst.data.static.paths import derived_ledger_path

    cfg = _runner_config(tmp_path)
    src_led = SecondaryLedger.open(str(tmp_path / "sources" / "ledger.parquet"))
    for vintage in (2017, 2021, 2022):
        cog = tmp_path / f"morph_{vintage}.tif"
        comp = tmp_path / f"morph_{vintage}.complete.json"
        cog.write_bytes(b"x")
        comp.write_bytes(b"{}")
        src_led.upsert(
            _row(
                f"lod2_morphology_{vintage}",
                "lod2_morphology",
                str(vintage),
                "done",
                output_uri=str(cog),
                completion_uri=str(comp),
            )
        )
        row = src_led.get(f"lod2_morphology_{vintage}", "lod2_morphology", str(vintage))
        assert row is not None
        row.config_hash = config_hash_for_vintage(vintage)
        src_led.upsert(row)
    derived_led = SecondaryLedger.open(derived_ledger_path(str(tmp_path / "derived")))
    geometry_id = vintage_geometry_id(2017)
    for product in ("building_dsm", "combined_dsm", "horizon_building", "svf"):
        derived_led.upsert(
            _row(
                product,
                product,
                geometry_id,
                "done",
                output_uri=str(tmp_path / "gone.tif"),
                completion_uri=str(tmp_path / "gone.complete.json"),
            )
        )

    fakes = _Fakes(tmp_path)
    core = _install_fakes(monkeypatch, fakes)
    assert core.run_lod_vintages_v6(cfg, run_id="r1") == 0
    # Morphology skipped everywhere; the unresolvable 2017 bundle rebuilt.
    assert fakes.morphology_calls == []
    assert [v for v, _ in fakes.derive_calls] == [2017, 2021, 2022]
