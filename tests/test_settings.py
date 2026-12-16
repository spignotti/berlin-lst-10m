from collections import Counter

from blst.settings import load

FULL = ["config/full.yaml"]
DEMO = ["config/full.yaml", "config/demo.yaml"]


def test_full_runs():
    cfg = load(FULL)
    assert Counter(r.stage for r in cfg.runs.values()) == {
        "development": 16,
        "comparison": 30,
        "maps": 6,
    }
    run = cfg.runs["comparison-l4-fold2"]
    assert (run.variant, run.fold, run.seed) == ("l4", 2, 2)
    assert all(r.fold == 2 for r in cfg.runs.values() if r.stage == "development")
    assert cfg.runs["development-l4-6-epochs80"].training.ema


def test_demo_merges_over_full():
    cfg = load(DEMO)
    assert Counter(r.stage for r in cfg.runs.values()) == {
        "development": 4,
        "comparison": 4,
        "maps": 4,
    }
    assert cfg.offline and cfg.evaluate.bootstrap_draws == 1000
    assert cfg.landsat.buffer_m == 300  # inherited from full.yaml
    assert load(["config/demo.yaml"]) == cfg  # demo.yaml extends full.yaml itself


def test_data_root_from_environment(monkeypatch):
    monkeypatch.setenv("BLST_DATA", "/elsewhere")
    assert str(load(FULL).paths.landsat("20240612_LC09")) == "/elsewhere/landsat/20240612_LC09.tif"
