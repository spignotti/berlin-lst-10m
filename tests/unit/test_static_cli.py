"""``blst-static`` dispatch: each step composes its v6 config and calls its pipeline (offline)."""

from __future__ import annotations

import pytest

from blst.data.static import cli


@pytest.mark.parametrize(
    ("command", "module", "func", "key"),
    [
        ("sources", "source_pipeline", "run_sources", "source_root"),
        ("derived", "derived_pipeline", "run_derived", "derived_root"),
        ("lod-vintages", "lod_vintages_v6", "run_lod_vintages_v6", "source_root"),
    ],
)
def test_step_commands_run_the_v6_pipeline(monkeypatch, tmp_path, command, module, func, key):
    seen = {}

    def fake(cfg, *, run_id):
        seen["cfg"], seen["run_id"] = cfg, run_id
        return 0

    monkeypatch.setattr(f"blst.data.static.{module}.{func}", fake)
    # run logs land in the (local) root the override points at
    assert cli.main([command, f"{key}={tmp_path}"]) == 0
    assert str(seen["cfg"][key]) == str(tmp_path)
    if command != "lod-vintages":
        assert seen["cfg"].mode == "full"
    if command == "sources":
        assert float(seen["cfg"].canopy_cover_threshold_m) == 2.5
    if command == "derived":
        assert int(seen["cfg"].svf_max_radius) == 10
    assert len(seen["run_id"]) == 8


def test_unknown_arguments_are_rejected():
    with pytest.raises(SystemExit):
        cli.main(["check-ledger", "sources", "--root", "x", "--nope"])
