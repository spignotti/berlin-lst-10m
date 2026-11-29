"""Validation-2024 pair families, the paired bootstrap runs and the summary table.

Pair families (statistics plan of the matrix): A (the ladder L2-L1 ... L5-L4, Bonferroni
family level 0.9875), B (comparisons against L4, level 0.99), C (U-Net minus naive baseline or
random forest, level 0.9875) and K (L4-L1, no family interval). Every pair is the scene-cluster
paired bootstrap of ``blst.evaluate.bootstrap`` (scene unit, B=10000, rng seed 0, 95 %
percentile interval) on the per-patch validation exports, with the overpass sensitivity.

``run_pairs`` writes ``<name>.json``/``.md`` per pair, ``summary_table`` renders the table of
the verdicts (rule a/b/c, family interval, pooled seed means) and ``pairs_summary`` the
full-precision values with the percent-of-B column. This is the logic of the thesis's
``eval-val2024.sh``, ``summarize-val2024.py`` and ``compare-note-val2024.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from blst.evaluate import archive
from blst.evaluate import bootstrap as sb

N_BOOTSTRAP = 10_000
RNG_SEED = 0
# Bonferroni family levels of the family intervals; K has none.
FAMILY_LEVEL: dict[str, float | None] = {"A": 0.9875, "B": 0.99, "C": 0.9875, "K": None}

NAIVE = "naive"
RF1 = "rf1"
RF4 = "rf4"


@dataclass(frozen=True)
class Pair:
    """``name`` is ``<family>_<A>-<B>``; ``a`` and ``b`` are matrix arms or reference keys."""

    name: str
    a: str
    b: str

    @property
    def family(self) -> str:
        return self.name.split("_")[0]


PAIRS: tuple[Pair, ...] = (
    Pair("A_L2-L1", "L2", "L1"),
    Pair("A_L3-L2", "L3", "L2"),
    Pair("A_L4-L3", "L4", "L3"),
    Pair("A_L5-L4", "L5", "L4"),
    Pair("B_LOOM-L4", "LOO-M", "L4"),
    Pair("B_LOOS-L4", "LOO-S", "L4"),
    Pair("B_L3-L4", "L3", "L4"),
    Pair("B_NONDVI-L4", "NO-NDVI-NDWI", "L4"),
    Pair("B_NOREDNIR-L4", "NO-RED-NIR-IDX", "L4"),
    Pair("C_L1-Naive", "L1", NAIVE),
    Pair("C_L4-Naive", "L4", NAIVE),
    Pair("C_L1-RF1", "L1", RF1),
    Pair("C_L4-RF4", "L4", RF4),
    Pair("K_L4-L1", "L4", "L1"),
)


def arm_files(key: str, root: Path | None = None) -> list[Path]:
    """Export files of one pair side: three seeds of a matrix arm, or one reference export."""
    if key == NAIVE:
        return [archive.naive_export(root)]
    if key == RF1:
        return [archive.random_forest_export(1, root)]
    if key == RF4:
        return [archive.random_forest_export(4, root)]
    return archive.matrix_exports(key, root)


def run_pair(
    pair: Pair,
    output_dir: Path,
    *,
    root: Path | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    rng_seed: int = RNG_SEED,
    overpass_sensitivity: bool = True,
) -> sb.ComparisonResult:
    """Run one pair on the validation exports and write ``<name>.json`` and ``<name>.md``."""
    table_a = sb.load_patch_exports(arm_files(pair.a, root), split="validation")
    table_b = sb.load_patch_exports(arm_files(pair.b, root), split="validation")
    result = sb.compare_arms(
        table_a,
        table_b,
        n_bootstrap=n_bootstrap,
        rng_seed=rng_seed,
        overpass_sensitivity=overpass_sensitivity,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    sb.write_outputs(result, output_dir / pair.name)
    return result


def run_pairs(
    output_dir: Path,
    *,
    root: Path | None = None,
    pairs: Sequence[Pair] = PAIRS,
    n_bootstrap: int = N_BOOTSTRAP,
    rng_seed: int = RNG_SEED,
    log: Callable[[str], None] = print,
) -> None:
    for pair in pairs:
        run_pair(pair, output_dir, root=root, n_bootstrap=n_bootstrap, rng_seed=rng_seed)
        log(f"ok {pair.name}")


def _arm_name(arm: object) -> str:
    return str(arm["arm"] if isinstance(arm, dict) else arm)


def summary_rows(pairs_dir: Path) -> list[tuple]:
    """One row per ``<family>_*.json`` of ``pairs_dir``: point, intervals, rule a/b/c, verdict."""
    rows = []
    for f in sorted(Path(pairs_dir).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        fam = f.stem.split("_")[0]
        diff = np.array([s["diff"] for s in d["scenes"]])
        n = len(diff)
        rng = np.random.default_rng(RNG_SEED)
        idx = rng.integers(0, n, size=(N_BOOTSTRAP, n))
        reps = diff[idx].mean(axis=1)
        lo95, hi95 = np.quantile(reps, [0.025, 0.975], method="linear")
        # The summary redraws the bootstrap and must agree with the stored pair result.
        assert abs(lo95 - d["ci_95"][0]) < 1e-9 and abs(hi95 - d["ci_95"][1]) < 1e-9, f.stem
        lvl = FAMILY_LEVEL[fam]
        fci = (
            np.quantile(reps, [(1 - lvl) / 2, 1 - (1 - lvl) / 2], method="linear") if lvl else None
        )
        sd = d["seed_diagnostics"]
        pe = d["point_estimate"]
        a = not (lo95 <= 0 <= hi95)
        b = sd["n_positive"] == 3 or sd["n_negative"] == 3
        c = abs(pe) >= 2 * max(sd["sd_a_ddof1"], sd["sd_b_ddof1"])
        if not a:
            verdict = "kein belastbarer Unterschied"
        elif a and b and c:
            verdict = "verbessert" if pe < 0 else "verschlechtert"
        else:
            verdict = "Tendenz " + ("besser" if pe < 0 else "schlechter")
        rows.append(
            (
                fam,
                _arm_name(d["arm_a"]),
                _arm_name(d["arm_b"]),
                pe,
                lo95,
                hi95,
                fci,
                d["fractions"]["a_better"],
                a,
                b,
                c,
                verdict,
                sd["mean_a"],
                sd["sd_a_ddof1"],
                sd["mean_b"],
                sd["sd_b_ddof1"],
                d["overpass_sensitivity"],
            )
        )
    return rows


def summary_table(pairs_dir: Path) -> str:
    """The markdown table of ``summary-val2024.md`` (without trailing newline)."""
    lines = [
        "| Fam | A − B | Δ | 95 % | Familien-KI | A besser | a b c | Urteil | Pool A ± SD "
        "| Pool B ± SD | Overpass-95 % |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in summary_rows(pairs_dir):
        fam, aa, bb, pe, lo, hi, fci, fr, a, b, c, v, ma, sa, mb, sb_, ov = r
        fs = f"[{fci[0]:+.3f}, {fci[1]:+.3f}]" if fci is not None else "–"
        ovs = (ov.get("ci") or ov.get("ci_95")) if isinstance(ov, dict) else None
        ovs = f"[{ovs[0]:+.3f}, {ovs[1]:+.3f}]" if ovs else "–"
        flags = f"{'a' if a else '-'}{'b' if b else '-'}{'c' if c else '-'}"
        lines.append(
            f"| {fam} | {aa}−{bb} | {pe:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {fs} | {fr:.2f} | "
            f"{flags} | {v} | {ma:.3f} ± {sa:.3f} | {mb:.3f} ± {sb_:.3f} | {ovs} |"
        )
    return "\n".join(lines)


# Rounded values the thesis note printed for the pairs: (delta, lo, hi, percent of B, a_better).
# ``pairs_summary`` lists every disagreement between the files and this table.
NOTE_TABLE: dict[str, tuple] = {
    "A_L2-L1": (-0.009, -0.019, 0.000, -1.9, 0.70),
    "A_L3-L2": (0.003, -0.003, 0.010, 0.7, 0.67),
    "A_L4-L3": (-0.012, -0.028, 0.004, -2.6, 0.67),
    "A_L5-L4": (0.005, -0.001, 0.012, 1.1, 0.52),
    "B_LOOM-L4": (0.010, -0.005, 0.029, 2.2, 0.52),
    "B_LOOS-L4": (0.003, -0.002, 0.009, 0.7, 0.37),
    "B_L3-L4": (0.012, -0.004, 0.028, 2.7, 0.33),
    "B_NONDVI-L4": (0.001, -0.004, 0.007, 0.2, 0.52),
    "B_NOREDNIR-L4": (0.006, -0.002, 0.016, 1.4, 0.37),
    "C_L1-Naive": (-0.993, -1.116, -0.888, -68, 1.00),
    "C_L4-Naive": (-1.011, -1.138, -0.901, -69, 1.00),
    "C_L1-RF1": (-0.732, -0.821, -0.648, -61, 1.00),
    "C_L4-RF4": (-0.670, -0.741, -0.603, -60, 1.00),
    "K_L4-L1": (-0.018, -0.035, 0.000, None, 0.70),
}


def pairs_summary(pairs_dir: Path) -> dict:
    """Full-precision values per pair, % of B, per-seed signs, and the differences to the note."""
    out: dict[str, dict] = {}
    diffs: list[str] = []
    for name, note in NOTE_TABLE.items():
        d = json.loads((Path(pairs_dir) / f"{name}.json").read_text(encoding="utf-8"))
        sc = d["scenes"]
        mb = float(np.mean([s["metric_b"] for s in sc]))
        ma = float(np.mean([s["metric_a"] for s in sc]))
        pe = d["point_estimate"]
        lo, hi = d["ci_95"]
        sd = d["seed_diagnostics"]
        pct = 100 * pe / mb
        out[name] = {
            "delta": pe,
            "ci95": [lo, hi],
            "pct_of_B_scene_equal": pct,
            "scene_equal_A": ma,
            "scene_equal_B": mb,
            "a_better": d["fractions"]["a_better"],
            "n_scenes": len(sc),
            "pooled_seed_diffs_a_minus_b": sd.get("diffs_a_minus_b"),
            "n_positive": sd["n_positive"],
            "n_negative": sd["n_negative"],
            "overpass_ci95": (d["overpass_sensitivity"] or {}).get("ci"),
        }
        mine = (
            round(pe, 3),
            round(lo, 3),
            round(hi, 3),
            round(pct, 1) if abs(pct) < 10 else round(pct),
            round(d["fractions"]["a_better"], 2),
        )
        for lab, a, b in zip(("delta", "lo", "hi", "pct", "a_better"), mine, note, strict=True):
            if b is not None and abs(a - b) > 1e-9:
                diffs.append(f"{name} {lab}: file {a} vs note {b}")
    return {"pairs": out, "differences_to_note": diffs}


def write_pairs_summary(pairs_dir: Path, path: Path) -> dict:
    result = pairs_summary(pairs_dir)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
