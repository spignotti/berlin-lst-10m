"""Val 2024 pairs: full-precision values, % of B, per-seed pooled signs, and comparison with the
table in notes/ergebnisse-matrix-und-raeumlich.md (values transcribed below). Writes pairs-summary.json."""
import json
from pathlib import Path
import numpy as np
D = Path.home() / "vertex-runs/analysis/val2024/pairs"
# note: (delta, lo, hi, pct_of_B, a_better)
NOTE = {"A_L2-L1": (-0.009, -0.019, 0.000, -1.9, 0.70), "A_L3-L2": (0.003, -0.003, 0.010, 0.7, 0.67),
 "A_L4-L3": (-0.012, -0.028, 0.004, -2.6, 0.67), "A_L5-L4": (0.005, -0.001, 0.012, 1.1, 0.52),
 "B_LOOM-L4": (0.010, -0.005, 0.029, 2.2, 0.52), "B_LOOS-L4": (0.003, -0.002, 0.009, 0.7, 0.37),
 "B_L3-L4": (0.012, -0.004, 0.028, 2.7, 0.33), "B_NONDVI-L4": (0.001, -0.004, 0.007, 0.2, 0.52),
 "B_NOREDNIR-L4": (0.006, -0.002, 0.016, 1.4, 0.37), "C_L1-Naive": (-0.993, -1.116, -0.888, -68, 1.00),
 "C_L4-Naive": (-1.011, -1.138, -0.901, -69, 1.00), "C_L1-RF1": (-0.732, -0.821, -0.648, -61, 1.00),
 "C_L4-RF4": (-0.670, -0.741, -0.603, -60, 1.00), "K_L4-L1": (-0.018, -0.035, 0.000, None, 0.70)}
out = {}; diffs = []
for name, note in NOTE.items():
    d = json.load(open(D / f"{name}.json")); sc = d["scenes"]
    mb = float(np.mean([s["metric_b"] for s in sc])); ma = float(np.mean([s["metric_a"] for s in sc]))
    pe = d["point_estimate"]; lo, hi = d["ci_95"]; sd = d["seed_diagnostics"]
    pct = 100 * pe / mb
    r = {"delta": pe, "ci95": [lo, hi], "pct_of_B_scene_equal": pct, "scene_equal_A": ma, "scene_equal_B": mb,
         "a_better": d["fractions"]["a_better"], "n_scenes": len(sc),
         "pooled_seed_diffs_a_minus_b": sd.get("diffs_a_minus_b"), "n_positive": sd["n_positive"], "n_negative": sd["n_negative"],
         "overpass_ci95": (d["overpass_sensitivity"] or {}).get("ci")}
    out[name] = r
    mine = (round(pe, 3), round(lo, 3), round(hi, 3), round(pct, 1) if abs(pct) < 10 else round(pct), round(d["fractions"]["a_better"], 2))
    for lab, a, b in zip(("delta", "lo", "hi", "pct", "a_better"), mine, note):
        if b is not None and abs(a - b) > 1e-9: diffs.append(f"{name} {lab}: file {a} vs note {b}")
print("differences to note table:", diffs or "none")
json.dump({"pairs": out, "differences_to_note": diffs}, open(D.parent / "pairs-summary.json", "w"), indent=1)
for k in ("A_L2-L1", "K_L4-L1", "A_L3-L2", "C_L1-Naive", "C_L4-Naive", "C_L1-RF1", "C_L4-RF4"):
    r = out[k]; print(k, f"delta {r['delta']:.5f} ci [{r['ci95'][0]:.5f}, {r['ci95'][1]:.5f}] A {r['scene_equal_A']:.4f} B {r['scene_equal_B']:.4f} seeds {r['pooled_seed_diffs_a_minus_b']}")
