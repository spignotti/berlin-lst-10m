import json, numpy as np
from pathlib import Path
O = Path.home()/"vertex-runs/analysis/l5-loss-terms"
d = json.load(open(O/"per_patch.json"))
out = {}
def st(x):
    x = np.asarray(x); return dict(mean=float(x.mean()), median=float(np.median(x)), p5=float(np.percentile(x,5)), p95=float(np.percentile(x,95)))
for k, rows in d.items():
    r = {n: np.array([p[n] for p in rows]) for n in rows[0]}
    tot = r["total"]; sup = r["ssim_supported"] > 0
    o = {"n_patches": len(rows), "n_ssim_unsupported": int((~sup).sum())}
    for t in ("l1", "ssim", "grad"):
        o["share_" + t] = st(r[t] / tot)
        o["value_" + t] = st(r[t])
    o["pooled_share"] = {t: float(r[t].sum() / tot.sum()) for t in ("l1", "ssim", "grad")}
    out[k] = o
(O/"result.json").write_text(json.dumps(out, indent=1))
f = lambda s: f"{100*s['mean']:.2f} / {100*s['median']:.2f} / {100*s['p5']:.2f}-{100*s['p95']:.2f}"
for k, o in out.items():
    print(k, o["n_patches"], o["n_ssim_unsupported"], "| loss share %", *(f(o["share_"+t]) for t in ("l1","ssim","grad")), "| pooled", {a: round(100*b,2) for a,b in o["pooled_share"].items()})
