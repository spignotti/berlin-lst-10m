"""Stage 14, maps against a fine reference: reference/, runs/, maps/, inputs -> results/reference/.

A reference scene (reference/scenes.csv; its raster in K on the provider's grid) is never
resampled: every comparison is made on its grid (compare). Two comparisons per scene:
A  on a Landsat day (an overpass of the same date whose maps exist): that day's maps and the
   reference methods on that overpass against the reference; the level is not comparable;
B  from the reference itself: the reference on the 100 m cells is the measurement and its 1 km
   block means the coarse input; every method computes 10 m from the scene's own Sentinel-2
   partner, static layers, shadow and weather at the acquisition time (scene).
Methods: the coarse value, TsHARP, the fold-0 forests and the map models (mean over the seeds).
Tables methods, groups, verdict and measurements (reference against Landsat at 100 m), each
with the sensor; descriptive, no test. With reference_check.synthetic (demo) the stage checks a
synthetic reference instead, kept apart (synthetic).
"""

import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from blst import landsat, model, report
from blst.maps import infer
from blst.maps.reference import synthetic
from blst.maps.reference.compare import FEATURES, compare, landsat_agreement
from blst.maps.reference.scene import (
    Case,
    channel,
    footprint,
    map_fields,
    measurement,
    prepare,
    read_scenes,
    reference_methods,
)

if TYPE_CHECKING:
    from blst.settings import Settings


def run(cfg: "Settings", force: bool = False) -> None:
    """Both comparisons for every reference scene; tables under the results folder."""
    table, out = cfg.paths.reference_scenes, cfg.paths.results / "reference"
    if cfg.reference_check.synthetic:
        synthetic.write(cfg, force)
        table = cfg.paths.reference_synthetic / "scenes.csv"
        out = cfg.paths.results / f"reference_{synthetic.SENSOR}"
    scenes = read_scenes(cfg, table)
    done = out / "methods.csv"
    reported = done.exists() and cfg.paths.report("reference-check").exists()
    if reported and not force and set(pd.read_csv(done).scene) == {s.overpass for s in scenes}:
        print(f"reference-check: {out} holds every scene, skipped (--force to recompute)")
        return
    berlin = landsat.berlin_mask(cfg, cfg.grid.cell_m)
    cells = {s.overpass: measurement(cfg, s, berlin) for s in scenes}
    derived = prepare(cfg, scenes, cells, force)
    models = {v: (r, [model.load(cfg, x.name) for x in r]) for v, r in infer.models(cfg).items()}
    overpasses = pd.read_parquet(cfg.paths.overpasses)
    rows: dict[str, list[dict]] = {"methods": [], "groups": [], "verdict": [], "measurements": []}
    per_scene = {}
    for scene in scenes:
        start = time.perf_counter()
        window = footprint(cfg, scene)
        cases = []
        same = overpasses[overpasses.date.astype(str) == f"{scene.when:%Y-%m-%d}"]
        if len(same):  # the overpass of that date nearest in time
            gap = (pd.to_datetime(same.datetime_utc, utc=True) - pd.Timestamp(scene.when)).abs()
            day = same.loc[gap.idxmin()]
            rows["measurements"].append(landsat_agreement(cfg, scene, day, cells[scene.overpass]))
            if all(cfg.paths.map(v, day.overpass).exists() for v in models):
                cases.append(Case("A", day.overpass))
        cases.append(Case("B", scene.overpass, scene.when, cells[scene.overpass]))
        for case in cases:
            fields, base = reference_methods(cfg, case, window)
            maps = map_fields(cfg, case, window, base.valid, models)
            fields |= {f"map-{v}": m[0] for v, m in maps.items()}
            features = np.stack([channel(base, n) for n in FEATURES])
            spreads = {v: m[1] for v, m in maps.items()}
            for name, part in compare(cfg, scene, case, window, fields, spreads, features).items():
                rows[name] += part
        seconds = round(time.perf_counter() - start, 1)
        per_scene[scene.overpass] = {"comparisons": [c.name for c in cases], "seconds": seconds}
        print(f"reference-check: {scene.overpass} {'+'.join(c.name for c in cases)}, {seconds} s")
    out.mkdir(parents=True, exist_ok=True)
    for name, part in rows.items():
        pd.DataFrame(part).to_csv(out / f"{name}.csv", index=False, float_format="%.5g")
    counts = {"synthetic": cfg.reference_check.synthetic, "scenes": per_scene}
    counts["partners"] = {
        o: f"{r.s2_date} ({r.gap_days:.1f} d, joint clear {r.joint_clear_share:.1%})"
        for o, r in derived.iterrows()
    }
    methods = pd.DataFrame(rows["methods"])
    for (comparison, method), g in methods.groupby(["comparison", "method"], sort=False):
        numbers = (g.pattern_corr.mean(), g.pattern_std_ratio.mean(), g.mae_30m_k.mean())
        key = f"{comparison} {method} pattern corr / std ratio, mae 30 m"
        counts[key] = "{:.3f} / {:.3f}, {:.3f} K".format(*numbers)
    report.write(cfg, "reference-check", counts | {"results": str(out)})
