"""Summarise validation 2024 pair results with rule a/b/c and Bonferroni family CIs (same as val)."""
import json, sys
from pathlib import Path
import numpy as np
D = Path.home() / "vertex-runs/analysis/val2024/pairs"
FAM = {"A": 0.9875, "B": 0.99, "C": 0.9875, "K": None}
rows = []
for f in sorted(D.glob("*.json")):
    d = json.load(open(f)); fam = f.stem.split("_")[0]
    diff = np.array([s["diff"] for s in d["scenes"]]); n = len(diff)
    rng = np.random.default_rng(0); idx = rng.integers(0, n, size=(10000, n)); reps = diff[idx].mean(axis=1)
    lo95, hi95 = np.quantile(reps, [0.025, 0.975], method="linear")
    assert abs(lo95 - d["ci_95"][0]) < 1e-9 and abs(hi95 - d["ci_95"][1]) < 1e-9, f.stem
    lvl = FAM[fam]
    fci = np.quantile(reps, [(1 - lvl) / 2, 1 - (1 - lvl) / 2], method="linear") if lvl else None
    sd = d["seed_diagnostics"]; pe = d["point_estimate"]
    a = not (lo95 <= 0 <= hi95); b = sd["n_positive"] == 3 or sd["n_negative"] == 3
    c = abs(pe) >= 2 * max(sd["sd_a_ddof1"], sd["sd_b_ddof1"])
    verdict = "kein belastbarer Unterschied" if not a else ("verbessert" if pe < 0 else "verschlechtert") if (a and b and c) else "Tendenz " + ("besser" if pe < 0 else "schlechter")
    rows.append((fam, d["arm_a"]["arm"] if isinstance(d["arm_a"], dict) else d["arm_a"], d["arm_b"]["arm"] if isinstance(d["arm_b"], dict) else d["arm_b"], pe, lo95, hi95, fci, d["fractions"]["a_better"], a, b, c, verdict, sd["mean_a"], sd["sd_a_ddof1"], sd["mean_b"], sd["sd_b_ddof1"], d["overpass_sensitivity"]))
print("| Fam | A − B | Δ | 95 % | Familien-KI | A besser | a b c | Urteil | Pool A ± SD | Pool B ± SD | Overpass-95 % |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for r in rows:
    fam,aa,bb,pe,lo,hi,fci,fr,a,b,c,v,ma,sa,mb,sb,ov = r
    fs = f"[{fci[0]:+.3f}, {fci[1]:+.3f}]" if fci is not None else "–"
    ovs = (ov.get("ci") or ov.get("ci_95")) if isinstance(ov, dict) else None
    ovs = f"[{ovs[0]:+.3f}, {ovs[1]:+.3f}]" if ovs else "–"
    print(f"| {fam} | {aa}−{bb} | {pe:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {fs} | {fr:.2f} | {'a' if a else '-'}{'b' if b else '-'}{'c' if c else '-'} | {v} | {ma:.3f} ± {sa:.3f} | {mb:.3f} ± {sb:.3f} | {ovs} |")
