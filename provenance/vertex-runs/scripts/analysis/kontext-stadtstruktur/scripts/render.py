# reads the 2025 test year; reported once, never used for a decision
"""Render result.md and the thesis material file from result.json; add the agreement lists to result.json."""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

R = json.loads((C.OUT / "result.json").read_text())
EV = list(R["evals"])
CON = list(R["evals"][EV[0]]["contrib"])
CORE = [c for c in CON if not c.startswith("total")]
GROUPS = sorted({g for e in EV for c in R["evals"][e]["contrib"].values() for g in c})
SHORT = {"validation": "Val 2024", "test": "Test 2025", "holdout": "Holdout"}
NAME = {c: c.split(" (")[0] for c in CON}
NAME["morphology (LOO-M - L4)"] = "Morphologie (LOO-M − L4)"
NAME["shadow (LOO-S - L4)"] = "Schatten (LOO-S − L4)"
NAME["ERA5 (L3 - L4)"] = "ERA5 (L3 − L4)"
NAME["NDVI/NDWI (NO-NDVI-NDWI - L4)"] = "NDVI/NDWI (NO-NDVI-NDWI − L4)"
NAME["RED/NIR/indices (NO-RED-NIR-IDX - L4)"] = "RED/NIR/Indizes (NO-RED-NIR-IDX − L4)"
NAME["total context (L1 - L4)"] = "Gesamtkontext (L1 − L4)"
KEY = {c: NAME[c].split(" (")[0] for c in CON}
SRC = "`~/vertex-runs/analysis/kontext-stadtstruktur/result.json`"


def cell(d):
    if d is None:
        return "n/a"
    s = f"{d['diff_k']:+.3f}".replace("-", "−")
    if d["ci"]:
        lo, hi = d["ci"]
        s += f" [{lo:+.3f}; {hi:+.3f}]".replace("-", "−")
        if lo > 0 or hi < 0:
            s += " *"
    else:
        s += f" (kein KI, {d['n_scenes']} Szenen)"
    return s


def sg(x):
    return f"{x:+.3f}".replace("-", "−")


def delta_table(e):
    ev = R["evals"][e]
    out = ["| Klasse | " + " | ".join(NAME[c] for c in CON) + " |", "|---|" + "---|" * len(CON)]
    for g in GROUPS:
        out.append(f"| {g} | " + " | ".join(cell(ev["contrib"].get(c, {}).get(g)) for c in CON) + " |")
    return out


def sens_table():
    ev = R["evals"]["holdout"]
    out = ["| Klasse | " + " | ".join(KEY[c] for c in CON) + " |", "|---|" + "---|" * len(CON)]
    for g in GROUPS:
        row = []
        for c in CON:
            d = ev["contrib"].get(c, {}).get(g)
            if d is None:
                row.append("n/a")
            elif d["ci_min5_sensitivity"]:
                lo, hi = d["ci_min5_sensitivity"]
                row.append(
                    f"{sg(d['diff_k'])} [{sg(lo)}; {sg(hi)}]"
                    + (" *" if lo > 0 or hi < 0 else "")
                    + f" ({d['n_scenes']})"
                )
            else:
                row.append(f"{sg(d['diff_k'])} (<5 Szenen: {d['n_scenes']})")
        out.append(f"| {g} | " + " | ".join(row) + " |")
    return out


def level_table(e):
    ev = R["evals"][e]
    out = [
        "| Klasse | Rolle | Szenen | eff. Zellen | MAE L4 (K) | MAE L1 (K) |",
        "|---|---|---|---|---|---|",
    ]
    roles = {g: d["role"] for c in ev["contrib"].values() for g, d in c.items()}
    f = lambda d: f"{d['scene_equal_mae_k']:.3f} ({d['pooled_mae_k']:.3f})" if d else "n/a"  # noqa: E731
    for g in GROUPS:
        lv = ev["levels"].get(g, {})
        l4, l1 = lv.get("L4"), lv.get("L1")
        if not l4:
            out.append(f"| {g} | {roles.get(g, '')} | 0 | 0 | n/a | n/a |")
        else:
            out.append(
                f"| {g} | {roles.get(g, '')} | {l4['n_scenes']} | {l4['effective_cells']:.0f} | {f(l4)} | {f(l1)} |"
            )
    return out


def top_table():
    out = [
        "| Klasse | " + " | ".join(SHORT[e] for e in EV) + " | gleich in allen drei |",
        "|---|" + "---|" * (len(EV) + 1),
    ]
    consensus = {}
    for g in GROUPS:
        tops = []
        for e in EV:
            vals = {}
            for c in CORE:
                d = R["evals"][e]["contrib"].get(c, {}).get(g)
                if d is not None:
                    vals[KEY[c]] = d["diff_k"]
            if vals:
                k = max(vals, key=vals.get)
                tops.append(f"{k} ({sg(vals[k])})")
                consensus.setdefault(g, []).append(k)
            else:
                tops.append("n/a")
        same = len(consensus.get(g, [])) == len(EV) and len(set(consensus[g])) == 1
        out.append(f"| {g} | " + " | ".join(tops) + f" | {'ja' if same else 'nein'} |")
    return out, {g: v[0] for g, v in consensus.items() if len(v) == len(EV) and len(set(v)) == 1}


# ---- agreement
agree = []
for con in CON:
    for g in GROUPS:
        info = {e: R["evals"][e]["contrib"].get(con, {}).get(g) for e in EV}
        with_ci = {e: d for e, d in info.items() if d and d["ci"]}
        sig = {e: d for e, d in with_ci.items() if d["ci"][0] > 0 or d["ci"][1] < 0}
        signs = {e: (1 if d["diff_k"] > 0 else -1) for e, d in with_ci.items()}
        rest = {e: d for e, d in info.items() if d and not d["ci"]}
        ref = next(iter(signs.values())) if signs else None
        rest_ok = all((1 if d["diff_k"] > 0 else -1) == ref for d in rest.values()) if signs else None
        same = len(set(signs.values())) == 1
        agree.append(
            {
                "contribution": con,
                "group": g,
                "evals_with_ci": sorted(with_ci),
                "evals_significant": sorted(sig),
                "evals_without_ci": sorted(rest),
                "points": {e: (round(d["diff_k"], 4) if d else None) for e, d in info.items()},
                "agree_all_three": len(EV) == 3 and len(sig) == 3 and same,
                "agree_all_with_ci_and_rest_consistent": len(with_ci) >= 2
                and len(sig) == len(with_ci)
                and same
                and (rest_ok is not False),
                "rest_point_sign_consistent": rest_ok if rest else None,
                "direction": None if ref is None else ("hilft" if ref > 0 else "schadet"),
            }
        )
R["agreement"] = agree
n_int = sum(1 for e in EV for c in R["evals"][e]["contrib"].values() for d in c.values() if d["ci"])
R["n_intervals"] = n_int
top_lines, top_consensus = top_table()
R["largest_single_contribution_all_three_same"] = top_consensus
(C.OUT / "result.json").write_text(json.dumps(R, indent=1))

strict = [a for a in agree if a["agree_all_three"]]
loose = [
    a for a in agree if a["agree_all_with_ci_and_rest_consistent"] and not a["agree_all_three"]
]


def fmt(a):
    pts = ", ".join(
        f"{SHORT[e]} {sg(v)}" if v is not None else f"{SHORT[e]} n/a" for e, v in a["points"].items()
    )
    extra = ""
    if a["rest_point_sign_consistent"] is not None:
        extra = f"; ohne KI: {', '.join(SHORT[x] for x in a['evals_without_ci'])}, Vorzeichen der Punktschätzung gleich"
    return f"- {a['group']} / {KEY[a['contribution']]}: {a['direction']} ({pts}){extra}"


m_log = [json.loads(x) for x in (C.OUT / "forward_matrix_log.jsonl").read_text().splitlines()]
h_log = [json.loads(x) for x in (C.OUT / "forward_holdout_log.jsonl").read_text().splitlines()]
gates = (
    f"Prüfungen der lokalen Vorwärtsläufe (CPU, 27 + 27 Checkpoints, alle bestanden): Matrix, Validation: größte relative Abweichung der "
    f"Patch-Fehlersumme gegen den gespeicherten Patch-Export {max(x['validation_max_rel_patch_dev'] for x in m_log):.1e}, "
    f"ungeklemmte Validation-MAE gegen `best_model_score` höchstens {max(abs(x['validation_unclamped_mae'] - x['best_model_score']) for x in m_log):.1e} K; "
    f"Matrix, Test: größte Abweichung gegen `eval_test_patches.parquet` {max(x['test_max_rel_patch_dev'] for x in m_log):.1e}; "
    f"Holdout: Fehlersumme und Zellzahl der unseen Anker gegen die Lauf-Evidenz (`validation_report_held_out`) höchstens {max(x['rel_gap_abs_sum'] for x in h_log):.1e} relativ, "
    f"Patch-Summen gegen den Holdout-Export {max(x['max_rel_patch_dev'] for x in h_log):.1e}; keine Abweichung der Zellzahl. "
    "Reproduktion der früheren Analyse: Auswertung Validation, L1 − L4, entspricht der Datei `spatial-error-final` (L4 − L1) in allen 18 Klassen bis 1e-16."
)

# ---------------- result.md
L = ["# Kontext-Featuregruppen nach Stadtstruktur-Klasse (explorativ)\n"]
L.append(
    f"Frage: In welchen Stadtstruktur-Klassen (Proposal B, Umweltatlas-Jahrgang {R['stadtstruktur_vintage']}, 100-m-Zellanteile `share_of_cell`) "
    "hilft welche Kontext-Featuregruppe der Rekonstruktion? Explorativ, Intervalle unadjustiert, keine Modellwahl, keine Deutung.\n"
)
L.append("## Definition\n")
L.append(
    "- Beitrag einer Gruppe = MAE(Arm ohne die Gruppe) − MAE(L4) in K, je Klasse. **Positiv = die Gruppe hilft.** "
    "Morphologie = LOO-M − L4; Schatten = LOO-S − L4; ERA5 = L3 − L4 (L3 ist L4 ohne ERA5); NDVI/NDWI = NO-NDVI-NDWI − L4; "
    "RED/NIR/Indizes = NO-RED-NIR-IDX − L4. **Gesamtkontext wird als L1 − L4 ausgewiesen** (nicht L4 − L1), damit alle Spalten dasselbe Vorzeichen haben.\n"
    "- Methode: `analysis/spatial_error.py` unverändert importiert (`group_weights`, `group_scene_metrics`, `group_paired_differences`): Einheit Szene, "
    "Mittel über die 3 Seeds, paariges Szenen-Bootstrap B = 10 000, rng 0, 95-%-Perzentilintervall; eine Szene-Klasse zählt ab ≥ 50 effektiven Zellen, "
    "ein Intervall gibt es nur bei ≥ 10 gestützten Szenen.\n"
    "- `*` = Intervall schließt 0 aus. „kein KI“ = weniger als 10 gestützte Szenen, nur Punktschätzung.\n"
    "- Auswertungen: "
    + "; ".join(
        f"**{SHORT[e]}**: {R['evals'][e]['label']} ({R['evals'][e]['n_scenes']} Szenen, {R['evals'][e]['n_cells']} Zellen, {R['evals'][e]['n_runs']} Läufe)"
        for e in EV
    )
    + ". Stadtstruktur-Jahrgang 2024 für alle drei (für Test 2025 fortgeschrieben).\n"
    "- Test 2025 wird hier nur beschreibend gelesen (nicht für Modell- oder Auswahlentscheidungen).\n"
)
L.append("## Prüfungen\n\n" + gates + "\n")
for e in EV:
    L.append(f"## {SHORT[e]}: {R['evals'][e]['label']}\n")
    L.append("Differenz in K [95-%-KI]\n")
    L += delta_table(e)
    L.append("")
    if e == "holdout":
        L.append(
            "Sensitivität (Abweichung von der Regel, nur Holdout): Intervall schon ab 5 gestützten Szenen; Szenenzahl in Klammern. Bei 5 bis 9 Szenen ist der Bootstrap schwach.\n"
        )
        L += sens_table()
        L.append("")
    L.append("Stütze und MAE-Niveau (gestützte Szenen; MAE szenengleich, in Klammern zellgepoolt)\n")
    L += level_table(e)
    L.append("")
L.append("## Größter Einzelbeitrag je Klasse (Punktschätzung, ohne Gesamtkontext)\n")
L += top_lines
L.append("\n## Klassen, in denen die Auswertungen übereinstimmen\n")
L.append("Streng: alle drei Auswertungen haben ein Intervall, schließen 0 aus, gleiches Vorzeichen.\n")
L += [fmt(a) for a in strict] or ["- keine"]
L.append(
    "\nLocker: alle Auswertungen mit Intervall (mindestens zwei) schließen 0 aus, gleiches Vorzeichen, und die Auswertungen ohne Intervall widersprechen nicht im Vorzeichen.\n"
)
L += [fmt(a) for a in loose] or ["- keine"]
L.append(
    f"\nHinweis: {n_int} Intervalle über Klassen, Gruppen und Auswertungen, unadjustiert; bei 95 % sind rein zufällig etwa {0.05 * n_int:.0f} Intervalle zu erwarten, die 0 ausschließen.\n"
)
(C.OUT / "result.md").write_text("\n".join(L))

# ---------------- material file
MAT = Path(os.environ.get("THESIS_TEXT_REPO", "<thesis-text-repo>")) / "material/04-ergebnisse/4.x-kontext-stadtstruktur.md"

def counts(e, c):
    d = R["evals"][e]["contrib"][c]
    pts = [x for x in d.values() if x["n_scenes"] > 0]
    ci = [x for x in pts if x["ci"]]
    return {
        "n": len(pts), "pos": sum(x["diff_k"] > 0 for x in pts), "with_ci": len(ci),
        "ci_pos": sum(x["ci"][0] > 0 for x in ci), "ci_neg": sum(x["ci"][1] < 0 for x in ci),
    }  # fmt: skip


def pos_classes(e, c):
    d = R["evals"][e]["contrib"][c]
    return [g for g, x in d.items() if x["ci"] and x["ci"][0] > 0]


OBS = []
for c in CON:
    parts = []
    for e in EV:
        k = counts(e, c)
        parts.append(
            f"{SHORT[e]}: Punktschätzung positiv in {k['pos']} von {k['n']} Klassen; Intervall schließt 0 aus (positiv/negativ) in {k['ci_pos']}/{k['ci_neg']} von {k['with_ci']} Klassen mit Intervall"
        )
    OBS.append(f"- {NAME[c]}: " + "; ".join(parts) + ".")
era_top = {e: sum(1 for g in GROUPS if (lambda v: v and max(v, key=v.get) == "ERA5")({KEY[c]: R["evals"][e]["contrib"][c][g]["diff_k"] for c in CORE if g in R["evals"][e]["contrib"][c]})) for e in EV}
n_cls = {e: len({g for c in CORE for g in R["evals"][e]["contrib"][c]}) for e in EV}
OBS.append(
    "- ERA5 hat die größte Punktschätzung unter den fünf Einzelgruppen in "
    + ", ".join(f"{era_top[e]} von {n_cls[e]} Klassen ({SHORT[e]})" for e in EV)
    + " (Tabelle „Größter Einzelbeitrag“)."
)
def p(e, c, g):
    return sg(R["evals"][e]["contrib"][c][g]["diff_k"])
mo, er = CORE[0], CORE[2]
OBS.append(
    "- Grün-/Freiflächenklassen (forest, park_cemetery, fallow): ERA5 liegt in allen drei Auswertungen über Morphologie ("
    + "; ".join(f"{g}: ERA5 {p('validation', er, g)}/{p('test', er, g)}/{p('holdout', er, g)}, Morphologie {p('validation', mo, g)}/{p('test', mo, g)}/{p('holdout', mo, g)}" for g in ("forest", "park_cemetery", "fallow"))
    + "; Reihenfolge Val/Test/Holdout)."
)
OBS.append(
    "- dense_closed_block: Morphologie "
    + "/".join(p(e, mo, "dense_closed_block") for e in EV)
    + ", ERA5 "
    + "/".join(p(e, er, "dense_closed_block") for e in EV)
    + ", Schatten "
    + "/".join(p(e, CORE[1], "dense_closed_block") for e in EV)
    + " (Val/Test/Holdout); die Morphologie-Differenz liegt in Validation und Test nahe 0 mit Intervallen, die 0 einschließen."
)
OBS.append(
    "- Morphologie hat im Holdout die größte Punktschätzung in commercial_industrial, public_and_special, sport_open, utilities und water (alle ohne Intervall nach Regel; mit der 5-Szenen-Sensitivität schließen die Intervalle 0 aus); in Test 2025 schließt das Intervall der Morphologie 0 aus in "
    + ", ".join(pos_classes("test", mo))
    + "."
)
OBS.append(
    "- NDVI/NDWI: Punktschätzung nahe 0 in fast allen Klassen und in Validation negativ in "
    + str(counts("validation", CORE[3])["n"] - counts("validation", CORE[3])["pos"])
    + " von "
    + str(counts("validation", CORE[3])["n"])
    + " Klassen; Intervalle mit Vorzeichen: Validation negativ in "
    + ", ".join(g for g, x in R["evals"]["validation"]["contrib"][CORE[3]].items() if x["ci"] and x["ci"][1] < 0)
    + "; Test negativ in "
    + ", ".join(g for g, x in R["evals"]["test"]["contrib"][CORE[3]].items() if x["ci"] and x["ci"][1] < 0)
    + ", positiv in "
    + ", ".join(pos_classes("test", CORE[3]))
    + "."
)
def tot_range(e):
    v = [x["diff_k"] for x in R["evals"][e]["contrib"][CON[-1]].values() if x["n_scenes"] >= 3]
    return f"{sg(min(v))} bis {sg(max(v))} K"


OBS.append(
    "- Gesamtkontext (L1 − L4), Spanne der Punktschätzungen über Klassen mit ≥ 3 gestützten Szenen: "
    + "; ".join(f"{SHORT[e]} {tot_range(e)}" for e in EV)
    + "."
)

M = ["# 4.x Kontext-Featuregruppen nach Stadtstruktur-Klasse (Rohmaterial)\n"]
M.append(
    "**Alles in diesem Abschnitt ist explorativ**: nicht Teil der vordeklarierten Familien A–C, KI unadjustiert (95 %-Perzentil, Szenen-Bootstrap B = 10 000, rng 0, Mittel über 3 Seeds), kein Urteil aus den Intervallen. "
    "Richtungen und Fakten, keine Deutung (die Deutung entscheidet die Autorin/der Autor). Test 2025 nur beschreibend, nie für Auswahl. "
    f"Quelle aller Zahlen: {SRC} und `result.md` im selben Ordner; Skripte in `scripts/`. Code `070b33c` (Matrix), Holdout `3dd308c` bzw. `99a71cf` (L1 und L4 Seed 0).\n"
)
M.append("## Frage und Definition\n")
M.append(
    "Welche Kontext-Featuregruppe hilft in welcher Stadtstruktur-Klasse (Proposal B, Umweltatlas 2024, 100-m-Zellanteil `share_of_cell`)? "
    "Beitrag einer Gruppe = MAE(Arm ohne die Gruppe) − MAE(L4) in K; **positiv = die Gruppe hilft**. Morphologie = LOO-M − L4, Schatten = LOO-S − L4, ERA5 = L3 − L4 (L3 ist L4 ohne ERA5), "
    "NDVI/NDWI = NO-NDVI-NDWI − L4, RED/NIR/Indizes = NO-RED-NIR-IDX − L4. **Gesamtkontext ist als L1 − L4 ausgewiesen** (in 4.5 steht L4 − L1; hier gedreht, damit alle Spalten dasselbe Vorzeichen haben). "
    "Verfahren wie 4.5: ≥ 50 effektive Zellen je Szene und Klasse, Intervall nur bei ≥ 10 gestützten Szenen. (src: `analysis/spatial_error.py` unverändert importiert; Parameter in `result.json`, `parameters`)\n"
)
M.append(
    "Drei Auswertungen: (1) Validation 2024 (27 Szenen, 265 832 Zellen), (2) Test 2025 (24 Szenen, 383 356 Zellen; beschreibend), (3) räumlicher Holdout `v1`, nur unseen Anker, Validation 2024 (12 Szenen, 199 Patches, 50 644 Zellen). "
    "Zellvorhersagen aller 27 Matrix-Checkpoints (Validation, Test) und aller 27 Holdout-Checkpoints entstanden durch lokale Vorwärtsläufe (CPU); in GCS liegen keine Zell-Exporte, lokal gab es nur die Validation-Zell-Exporte von L1 und L4, und die lokalen Test-Dateien waren Patch-Summen ohne Zellfehler. "
    "Holdout-Features wurden mit dem für den Holdout neu gefitteten Scaler (Momente aus der Lauf-Evidenz, gleich in allen 27 Läufen) umskaliert (`FeatureRemap` des Repos). (src: `forward_matrix.py`, `forward_holdout.py`)\n"
)
M.append("## Prüfungen\n\n" + gates + " (src: `forward_matrix_log.jsonl`, `forward_holdout_log.jsonl`)\n")
names = {
    "validation": "Validation 2024",
    "test": "Test 2025 (beschreibend)",
    "holdout": "Räumlicher Holdout, unseen Anker",
}
for i, e in enumerate(EV, 1):
    M.append(f"## Tabelle {i}: {names[e]}, Differenz in K [95-%-KI]\n")
    M += delta_table(e)
    M.append(
        f"\n`*` = Intervall schließt 0 aus; „kein KI“ = < 10 gestützte Szenen. (src: {SRC}, `evals.{e}.contrib`; `result.md`)\n"
    )
    M.append(f"Stütze und MAE-Niveau, {names[e]}\n")
    M += level_table(e)
    M.append(
        f"\nSzenen und effektive Zellen = nur gestützte Szenen der Klasse; MAE szenengleich, in Klammern zellgepoolt; Rolle = Rolle in Proposal B. (src: {SRC}, `evals.{e}.levels`)\n"
    )
    if e == "holdout":
        M.append(
            "Sensitivität nur für den Holdout, **Abweichung von der Regel** (Intervall ab 5 statt 10 gestützten Szenen; Szenenzahl in Klammern; bei 5 bis 9 Szenen trägt der Bootstrap schlecht):\n"
        )
        M += sens_table()
        M.append(f"\n(src: {SRC}, `ci_min5_sensitivity`)\n")
M.append("## Größter Einzelbeitrag je Klasse (Punktschätzung, ohne Gesamtkontext)\n")
M += top_lines
M.append(
    f"\n(src: {SRC}; je Klasse die der fünf Gruppen mit dem größten Differenzwert; ohne Intervall bewertet, daher nur als Ordnung der Punktschätzungen lesen)\n"
)
M.append("## Richtung, wo alle Auswertungen übereinstimmen\n")
M.append("Streng (alle drei Auswertungen mit Intervall, 0 ausgeschlossen, gleiches Vorzeichen):\n")
M += [fmt(a) for a in strict] or ["- keine"]
M.append(
    "\nLocker (alle Auswertungen mit Intervall, mindestens zwei, schließen 0 aus und stimmen im Vorzeichen überein; Auswertungen ohne Intervall widersprechen im Vorzeichen der Punktschätzung nicht):\n"
)
M += [fmt(a) for a in loose] or ["- keine"]
M.append("\n(src: " + SRC + ", `agreement`)\n")
M.append("## Beobachtungen aus den Tabellen (nur Fakten)\n")
M.append("\n".join(OBS) + "\n\n(src: " + SRC + ", `evals.*.contrib`; Auszählung aus den Tabellen oben)\n")
M.append("## Grenzen\n")
M.append(
    "- Wenige Szenen je Klasse: In der Validation tragen nur Klassen mit ≥ 10 gestützten Szenen ein Intervall; core_area, heterogeneous_infill, mixed_shed_block, utilities (und construction ohne jede Stütze) haben keins. "
    "Im Holdout (12 Szenen) erreichen nur dense_closed_block (11 Szenen) die Schwelle; alle anderen Klassen sind dort Punktschätzungen. 17 von 27 Validation-Szenen haben höchstens 6 Patches (siehe 4.5), die Szenen sind zeitlich und räumlich nicht unabhängig (15 Überflüge).\n"
    f"- Viele Vergleiche ohne Korrektur: {n_int} Intervalle (Klassen × 6 Beiträge × 3 Auswertungen), unadjustiert; bei 95 % sind rein zufällig etwa {0.05 * n_int:.0f} Intervalle zu erwarten, die 0 ausschließen. Die Intervalle sind keine Tests.\n"
    "- Der Holdout deckt nur einen Teil der Klassen ab: 54 von 263 Ankern, sechs Blöcke, überwiegend Innenstadt (docs/spatial-holdout.md: commercial_industrial 19 %, dense_closed_block 13 % der held-out-Fläche gegen 9 % bzw. 4 % der behaltenen); agriculture, construction und mixed_shed_block haben dort keine Stütze, core_area, fallow nur 3 Szenen. Die Holdout-Differenzen sind größer als in Validation und Test, die MAE-Niveaus ebenfalls (L4 0,7 bis 1,3 K gegen 0,3 bis 0,8 K); wie viel davon Klassen, wie viel Standort und Szenenauswahl ist, trennt die Tabelle nicht.\n"
    "- Die Beiträge sind Differenzen zwischen separat trainierten Armen (3 Seeds, gemittelt), nicht Effekte eines Eingriffs am selben Modell; Seed-Streuung steckt nur indirekt im Szenen-Bootstrap (Seed-Mittel je Szene). Die ERA5-Spalte ist L3 − L4 (laut Holdout-Plan ist L3 das „LOO-ERA5“).\n"
    "- Klassenanteil statt Reinheit: Jede Zelle zählt mit ihrem Flächenanteil (`share_of_cell`) in jeder Klasse, die sie enthält; Klassen sind keine disjunkten Zellmengen. Straßenland ist nicht zugeordnet (zugeordneter Anteil 0,86 der Zellfläche in 4.5). Stadtstruktur-Jahrgang 2024 auch für Test 2025.\n"
    "- Test 2025 hat 24 Szenen und wurde hier nur beschreibend gelesen; die Zahlen dürfen keine Modell- oder Auswahlentscheidung stützen. Ein Vergleich der Richtung über Auswertungen hinweg ist keine unabhängige Wiederholung (gleiche Modelle, zum Teil gleiche Orte).\n"
)
MAT.write_text("\n".join(M))
print("wrote result.md; strict", len(strict), "loose", len(loose), "intervals", n_int)
