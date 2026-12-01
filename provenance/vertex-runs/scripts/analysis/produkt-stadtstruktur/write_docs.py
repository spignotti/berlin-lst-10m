# reads the 2025 test year; reported once, never used for a decision
# Archived record: imports the old `berlin_lst_downscaling` package (the archived working repository); it does not run against `blst`.
"""Builds the two German material files and both result.md from the result JSON/CSV files (no new numbers)."""
import json, pandas as pd, numpy as np, os
from scipy.stats import spearmanr
TA = os.path.expanduser('~/vertex-runs/analysis/thermische-struktur/'); PB = os.path.expanduser('~/vertex-runs/analysis/produkt-stadtstruktur/')
MAT = os.path.join(os.environ.get('THESIS_TEXT_REPO', '<thesis-text-repo>'), 'material/04-ergebnisse/')
DE = dict(agriculture='Landwirtschaft/Gartenbau', allotment='Kleingärten', camping='Camping', commercial_industrial='Gewerbe/Industrie', construction='Baustellen', core_area='Kerngebiet',
          dense_closed_block='Geschlossene Altbaublöcke', fallow='Brachflächen', forest='Wald', heterogeneous_infill='Heterogene Innenstadt-Nachverdichtung', interwar_block_and_row='Blockrand/Zeilen 1920er–40er',
          low_rise_residential='Niedrige Wohnbebauung/Gartenstadt', mixed_shed_block='Gemischte Schuppenhöfe', park_cemetery='Parks/Grünflächen/Friedhöfe', postwar_open_and_highrise='Nachkriegs-Zeilen/Großsiedlung/Hochhaus',
          public_and_special='Gemeinbedarf/Sonderflächen', sealed_plaza='Stadtplätze (versiegelt)', sport_open='Sportflächen (unbedeckt)', transport_mapped='Verkehrsflächen (kartiert)', utilities='Ver-/Entsorgung', water='Wasser', ALL='alle Klassen')
def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return '–'
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return s.replace('.', ',').replace('-', '−')
def i(x): return f'{int(round(x)):,}'.replace(',', ' ')
def table(head, rows): return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(r) + ' |' for r in rows])
A = pd.read_csv(TA + 'a1_a2_classes.csv', index_col=0); S = pd.read_csv(TA + 'a3_spearman.csv', index_col=[0, 1]); Hc = pd.read_csv(TA + 'a3_hotcold.csv', index_col=0)
meta = json.load(open(TA + 'result.json'))['meta']; cells = json.load(open(TA + 'cells_per_class.json'))
order = list(A.index)  # sorted by mean anomaly desc
# ---------- Part A tables
t1 = table(['Klasse', 'Fläche km² (Stand 2020)', 'Flächenanteil %', 'Zellen (100 m, eindeutig)', 'Beobachtungen', 'Anomalie Mittel K', 'SD gesamt K', 'SD innerhalb Szene K', 'SD zwischen Szenen K', 'Szenen'],
           [[DE[c], f(A.loc[c, 'area_km2_2020'], 1), f(100 * A.loc[c, 'area_share_2020'], 1), i(cells['touch'][c]), i(A.loc[c, 'n_obs']), f(A.loc[c, 'anomaly_mean'], 2, True), f(A.loc[c, 'anomaly_sd_total']), f(A.loc[c, 'within_scene_class_sd']), f(A.loc[c, 'across_scene_sd']), str(int(A.loc[c, 'n_scenes_used']))] for c in order])
t1b = table(['Klasse', 'Mittel (Fläche×Beobachtung) K', 'Mittel (jede Zelle einmal, Flächengewicht) K', 'Mittel (dominante Klasse, ungewichtet) K', 'Spannweite der Szenenmittel K'],
            [[DE[c], f(A.loc[c, 'anomaly_mean'], 2, True), f(A.loc[c, 'anomaly_mean_cellweighted'], 2, True), f(A.loc[c, 'anomaly_mean_dominant'], 2, True), f(A.loc[c, 'across_scene_min'], 1, True) + ' bis ' + f(A.loc[c, 'across_scene_max'], 1, True)] for c in order])
t2 = table(['Klasse', 'Versiegelung %', 'NDVI', 'Gebäudehöhe m (Zellmittel)', 'SVF', 'Schatten Gebäude', 'Schatten Vegetation', 'Schatten gesamt'],
           [[DE[c], f(A.loc[c, 'f_imperviousness'], 1), f(A.loc[c, 'f_ndvi'], 2), f(A.loc[c, 'f_building_height_mean'], 1), f(A.loc[c, 'f_svf'], 2), f(A.loc[c, 'f_shadow_building'], 3), f(A.loc[c, 'f_shadow_vegetation'], 3), f(A.loc[c, 'f_shadow_total'], 3)] for c in order])
feats = ['imperviousness', 'ndvi', 'building_height_mean', 'svf']
rows3 = [[DE['ALL'], *[f(S.loc[('ALL', x), 'pooled'], 2, True) for x in feats], *[f(S.loc[('ALL', x), 'per_scene_median'], 2, True) for x in feats]]] + \
        [[DE[c], *[f(S.loc[(c, x), 'pooled'], 2, True) for x in feats], *[f(S.loc[(c, x), 'per_scene_median'], 2, True) for x in feats]] for c in order]
t3 = table(['Klasse (dominant)', 'ρ Versiegelung', 'ρ NDVI', 'ρ Gebäudehöhe', 'ρ SVF', 'je Szene (Median) Versiegelung', 'NDVI', 'Gebäudehöhe', 'SVF'], rows3)
Hs = Hc.sort_values('share_of_hot', ascending=False)
t4 = table(['Klasse (dominant)', 'Beobachtungen', 'Anteil an allen %', 'Anteil heiße Zellen %', 'Faktor heiß', 'Anteil kalte Zellen %', 'Faktor kalt', 'Rate heiß %', 'Rate kalt %'],
           [[DE[c], i(r.n_obs), f(100 * r.share_of_obs, 1), f(100 * r.share_of_hot, 1), f(r.hot_ratio, 2), f(100 * r.share_of_cold, 1), f(r.cold_ratio, 2), f(100 * r.hot_rate, 1), f(100 * r.cold_rate, 1)] for c, r in Hs.iterrows()])
# facts for direction lines
cor = {x: {c: S.loc[(c, x), 'pooled'] for c in order} for x in feats}
neg_ndvi = [c for c in order if cor['ndvi'][c] < 0]; pos_imp = [c for c in order if cor['imperviousness'][c] > 0]
hot_top = Hs.head(3).index.tolist(); cold_top = Hc.sort_values('share_of_cold', ascending=False).head(3).index.tolist()
SRC_A = '`~/vertex-runs/analysis/thermische-struktur/{}`'
md_a = f"""# 4.0 Thermische Struktur nach Stadtstrukturklassen (vor dem Modell)

Stand: Rohmaterial für Kap. 4.0 (Daten, vor dem Modell). Nur Fakten und Richtungen; keine Deutung. Alle Zahlen aus dem Lauf `~/vertex-runs/analysis/thermische-struktur/` (Skript `part_a.py`, `part_a_cells.py`; Ergebnis `result.json`, `result.md`).

## Datenbasis und Definitionen

- Population: Trainingsjahre 2017–2023 (`split == train`), Mai–September, {meta['n_train_scenes']} Landsat-Szenen, {i(meta['n_train_obs'])} Beobachtungen (Szene × 100-m-Zelle, geeignete Zellen), {i(cells['all_unique_cells'])} eindeutige Zellen; 2024 (Validierung) und 2025 (Test) sind nicht enthalten. (src: `~/vertex-runs/analysis/thermische-struktur/part_a.py`, Ausgabe; Beobachtungstabellen aus `gs://<data-bucket>/evaluation/eda/v3/observations/*.parquet`, 265 Szenen, davon 196 `train`)
- LST-Anomalie = LST der Zelle minus Mittel der geeigneten Zellen derselben Szene (K); aus der Spalte `lst_anomaly_k` des EDA v3, nachgerechnet als `lst_k` minus Szenenmittel (größte Abweichung 0). (src: `part_a.py`, Prüfzeile "max |anomaly - (lst-scenemean)|")
- Klassen: Gruppierung "Proposal B" (21 Gruppen, Fingerprint `{meta['proposal_b_fingerprint']}`), Stadtstruktur v1, Stand je Szenenjahr (2017–2020 → 2020, 2021–2023 → eigenes Jahr). Mischzellen: Flächen-Gewichtung (jede Beobachtung geht mit der Klassenfläche in der Zelle ein, wie EDA v3). (src: `part_a.py`; `src/berlin_lst_downscaling/data/eda/rules.py`)
- Gegenprobe der Zuordnung: Interwar, Stand 2020, Trainingsszenen: n = 106 899, Mittel +1,837 K (EDA v3 Tabelle: 106 899; +1,837217). (src: `part_a.py`, Prüfzeile "EDA check"; `~/vertex-runs/analysis/methodik-belege/eda-v3/tables/stadtstruktur_lst.parquet`)
- Für die Rangkorrelationen und heiße/kalte Zellen kann keine Flächengewichtung verwendet werden; dort zählt die Klasse mit dem größten Flächenanteil in der Zelle ("dominant"). Median des Flächenanteils der dominanten Klasse: {f(meta['cell_median_dominant_share'])}; {f(100*meta['frac_cells_dom_ge_half'],1)} % der Beobachtungen haben einen dominanten Anteil ≥ 0,5. (src: `result.json`, `meta`)
- Merkmale (Zellmittel der 10-m-Pixel, physikalische Einheit): Versiegelung in %, NDVI, Gebäudehöhe (Mittel über alle 100 Subpixel, nicht nur Gebäudepixel) in m, SVF [0–1], Schattenanteil (Anteil beschatteter Subpixel; Gebäude- und Vegetationsschatten getrennt, "gesamt" = Summe). (src: `part_a.py`; `src/berlin_lst_downscaling/data/features/contracts.py`)

## A1 Klassen: Anomalie, Streuung, Fläche, Zellzahl

Sortiert nach mittlerer Anomalie. "SD gesamt": flächengewichtete SD der Anomalie über alle Beobachtungen der Klasse. "SD innerhalb Szene": Wurzel aus dem flächengewichteten Mittel der Varianz innerhalb einer Szene. "SD zwischen Szenen": SD der Szenenmittel der Klasse (Szenen mit ≥ 30 wirksamen Zellen der Klasse; Anzahl in der letzten Spalte). Fläche und Anteil: Fläche der Klasse im Berlin-Gebiet (nur Zellen mit Zellmitte im Gebiet), Stand 2020. "Zellen": eindeutige 100-m-Zellen, die die Klasse berühren und mindestens eine Trainingsbeobachtung haben.

{t1}

(src: {SRC_A.format('a1_a2_classes.csv')} Spalten `anomaly_mean`, `anomaly_sd_total`, `within_scene_class_sd`, `across_scene_sd`, `n_scenes_used`, `area_km2_2020`, `area_share_2020`, `n_obs`; Zellen aus {SRC_A.format('cells_per_class.json')}, Feld `touch`; erzeugt von `part_a.py`, `part_a_cells.py`)

Mittel auf drei Wegen (Gegenprobe):

{t1b}

(src: {SRC_A.format('a1_a2_classes.csv')} Spalten `anomaly_mean`, `anomaly_mean_cellweighted`, `anomaly_mean_dominant`, `across_scene_min`, `across_scene_max`)

- Das Mittel nach Flächengewicht und nach dominanter Klasse unterscheidet sich höchstens um {f((A.anomaly_mean - A.anomaly_mean_dominant).abs().max())} K (Klasse {DE[(A.anomaly_mean - A.anomaly_mean_dominant).abs().idxmax()]}). (src: `a1_a2_classes.csv`, Differenz der Spalten)
- Richtung: heißeste Klasse im Mittel {DE[order[0]]} ({f(A.loc[order[0],'anomaly_mean'],2,True)} K), kälteste {DE[order[-1]]} ({f(A.loc[order[-1],'anomaly_mean'],2,True)} K), dann {DE[order[-2]]} ({f(A.loc[order[-2],'anomaly_mean'],2,True)} K). (src: `a1_a2_classes.csv`)

## A2 Klassen: mittlere Merkmale

Flächengewichtetes Mittel über die Beobachtungen der Klasse (Trainingsszenen), gleiche Reihenfolge wie A1.

{t2}

(src: {SRC_A.format('a1_a2_classes.csv')} Spalten `f_imperviousness`, `f_ndvi`, `f_building_height_mean`, `f_svf`, `f_shadow_building`, `f_shadow_vegetation`, `f_shadow_total`)

## A3 Zusammenhang von Anomalie und Merkmalen (100 m)

Spearman-ρ zwischen LST-Anomalie und Merkmal. Links gepoolt über alle Beobachtungen der Klasse (Klasse = dominante Klasse der Zelle); rechts Median der Szenen-ρ (Szenen mit ≥ 200 Beobachtungen in der Klasse; "–" wenn die Klasse in keiner Szene so viele hat). Die Zeile "alle Klassen" ist über alle {i(meta['n_train_obs'])} Beobachtungen gerechnet.

{t3}

(src: {SRC_A.format('a3_spearman.csv')} Spalten `pooled`, `per_scene_median`; `part_a.py`; Gegenrechnung gepoolt "alle Klassen" Versiegelung über Rangvektoren und `numpy.corrcoef`: 0,7106, identisch zu `scipy.stats.spearmanr`)

- Gesamt (alle Klassen): ρ Versiegelung {f(S.loc[('ALL','imperviousness'),'pooled'],2,True)}, NDVI {f(S.loc[('ALL','ndvi'),'pooled'],2,True)}, Gebäudehöhe {f(S.loc[('ALL','building_height_mean'),'pooled'],2,True)}, SVF {f(S.loc[('ALL','svf'),'pooled'],2,True)}. (src: `a3_spearman.csv`)
- Innerhalb der Klassen: ρ(NDVI) ist in {len(neg_ndvi)} von {len(order)} Klassen negativ (Ausnahme: {', '.join(DE[c] for c in order if c not in neg_ndvi) or 'keine'}); ρ(Versiegelung) ist in {len(pos_imp)} von {len(order)} Klassen positiv; ρ(Gebäudehöhe) in {sum(cor['building_height_mean'][c] > 0 for c in order)} positiv; ρ(SVF) in {sum(cor['svf'][c] > 0 for c in order)} positiv und {sum(cor['svf'][c] < 0 for c in order)} negativ. Der Betrag von ρ(NDVI) innerhalb der Klassen liegt zwischen {f(min(abs(v) for v in cor['ndvi'].values()))} und {f(max(abs(v) for v in cor['ndvi'].values()))}. (src: `a3_spearman.csv`, Spalte `pooled`, Auszählung)
- Mit Beschränkung auf Zellen mit dominantem Anteil ≥ 0,5 unterscheiden sich die ρ von den gepoolten Werten um höchstens {f(max(abs(S.loc[(c,x),'pooled_pure']-S.loc[(c,x),'pooled']) for c in order for x in feats))} (größte Abweichung bei kleinen Klassen). (src: `a3_spearman.csv`, Spalte `pooled_pure`)

### Heiße und kalte Zellen

Heiß = Anomalie ≥ Szenen-90-%-Quantil, kalt = ≤ Szenen-10-%-Quantil (Regel EDA v3, auf den Trainingsszenen). Klasse = dominante Klasse. "Faktor" = Anteil an heißen (kalten) Zellen geteilt durch Anteil an allen Beobachtungen; 1 = proportional. "Rate" = Anteil der Beobachtungen der Klasse, die heiß (kalt) sind.

{t4}

(src: {SRC_A.format('a3_hotcold.csv')} Spalten `share_of_obs`, `share_of_hot`, `hot_ratio`, `share_of_cold`, `cold_ratio`, `hot_rate`, `cold_rate`; Gegenrechnung mit einem gepoolten Quantil über alle Trainingsanomalien (Schwellen {f(meta['pooled_q90_q10'][0])} / {f(meta['pooled_q90_q10'][1])} K): Spalten `hot_rate_pooled_q`, `cold_rate_pooled_q`, gleiche Reihenfolge der Klassen)

- Die drei Klassen mit dem größten Anteil an den heißen Zellen: {', '.join(DE[c] + ' (' + f(100*Hc.loc[c,'share_of_hot'],1) + ' %)' for c in hot_top)}; an den kalten Zellen: {', '.join(DE[c] + ' (' + f(100*Hc.loc[c,'share_of_cold'],1) + ' %)' for c in cold_top)}. (src: `a3_hotcold.csv`)

## Grenzen

- Die Anomalie ist relativ zum Mittel der in der Szene sichtbaren (geeigneten) Zellen; bei Szenen mit viel Wolke ist das Referenzmittel von wenigen, nicht zufällig verteilten Zellen bestimmt. Es gibt keine Gewichtung der Szenen; Szenen mit vielen Zellen dominieren die gepoolten Werte. (src: Definition `lst_anomaly_k`; Szenenzahl und Zellen je Szene: `~/vertex-runs/analysis/methodik-belege/eda-v3/tables/eligibility_rates.parquet`)
- Nur Tagesüberflüge mit gültiger LST; Aussagen gelten für wolkenfreie Warmzeit-Tage, nicht für Nacht oder bewölkte Tage. Der Zeitraum ist Mai–September (Monate 5–9); eine Trennung nach Monat oder Jahr wurde hier nicht gerechnet.
- Landsat-LST hat eine native Auflösung von ca. 100 m (TIRS), die Zellen sind Mittel über das 100-m-Gitter; Mischzellen (Median des dominanten Anteils {f(meta['cell_median_dominant_share'])}) vermischen Klassen. Die Klassenmittel in A1/A2 sind flächengewichtet, ρ und heiße/kalte Zellen in A3 dagegen an die dominante Klasse gebunden; beide Zuordnungen sind verschiedene Definitionen.
- Wasser: LST über Wasser ist eine Strahlungstemperatur der Wasseroberfläche mit anderer Emissivität und Unsicherheit als über Land. Baustellen, Camping und Stadtplätze haben wenig Zellen (siehe A1); deren Szenen-ρ fehlen oder sind unsicher.
- Die Stadtstruktur-Stände 2021–2023 werden dem jeweiligen Szenenjahr zugeordnet, 2017–2019 dem Stand 2020 (rückwärts übertragen). Klassenwechsel zwischen den Ständen wurden nicht herausgerechnet.
- Gebäudehöhe ist das Zellmittel über alle 100 Subpixel (Flächenmittel, null für unbebaute Pixel), nicht die Höhe der Gebäude. Der SVF und die Schattenanteile sind modellierte Größen. Versiegelung stammt aus einer Rasterquelle und ist als Prozent geführt (Vertrag `features/contracts.py`).
- Assoziation ist keine Ursache: ρ beschreibt Rangzusammenhang bei 100 m, keine Wirkung einzelner Merkmale; Merkmale sind untereinander korreliert (z. B. Versiegelung und NDVI).
- SD zwischen Szenen nutzt nur Szenen mit ≥ 30 wirksamen Zellen der Klasse; die Auswahl dieser Schwelle ist eine Setzung (nicht variiert).
- Nicht gerechnet: Unsicherheitsintervalle (Bootstrap) für ρ und Klassenmittel; die Beobachtungen benachbarter Zellen und derselben Szene sind räumlich autokorreliert, effektive Stichprobe ist kleiner als n.

Prüfstatus: geprüft (Zeilenzahlen, Nullwerte, Duplikate, Wertebereiche ausgegeben; Klassenzuordnung gegen EDA-v3-Zeile nachgerechnet; Mittel auf drei Wegen; Spearman auf zwei Wegen). Nicht geprüft: Unsicherheitsintervalle, Karte der Ergebnisse (Part A hat kein Raster).
"""
open(MAT + '4.0-thermische-struktur.md', 'w').write(md_a)
open(TA + 'result.md', 'w').write(md_a.replace('# 4.0 Thermische Struktur nach Stadtstrukturklassen (vor dem Modell)', '# Part A result (thermal structure by Proposal-B class, train 2017-2023, May-Sep)\n\nMirror of the German material file 4.0; see scripts part_a.py, part_a_cells.py; data: result.json, *.csv.'))
# ---------- Part B
RB = json.load(open(PB + 'result_b_main.json')); R3 = pd.read_csv(PB + 'b3_correlations.csv'); CL = RB['classes']
b25 = RB['2025']; b26 = RB['2026']
ordB = order  # same order as part A for comparability
t5 = table(['Klasse', 'Mittel 2025 K', 'SD Pixel 2025 K', 'SD der Überflug-Mittel 2025 K', 'Mittel 2026 K', 'SD Pixel 2026 K', 'SD der Überflug-Mittel 2026 K', 'Teil A: Mittel Trainingsjahre K'],
           [[DE[c], f(b25['B1'][c]['mean'], 2, True), f(b25['B1'][c]['sd_px']), f(b25['B1'][c]['sd_across_overpass_of_class_mean']), f(b26['B1'][c]['mean'], 2, True), f(b26['B1'][c]['sd_px']), f(b26['B1'][c]['sd_across_overpass_of_class_mean']), f(A.loc[c, 'anomaly_mean'], 2, True)] for c in ordB])
t6 = table(['Klasse', 'Subpixel-SD 2025 K', 'Streuung der Zell-SD 2025 K', 'Subpixel-SD 2026 K', 'Streuung der Zell-SD 2026 K'],
           [[DE[c], f(b25['B2'][c]['mean_cell_sd']), f(b25['B2'][c]['sd_across_cells']), f(b26['B2'][c]['mean_cell_sd']), f(b26['B2'][c]['sd_across_cells'])] for c in ordB])
P = lambda x, k: R3[(R3.cls == x) & (R3.feat == k)].iloc[0]
rows7 = [[DE[c], i(P(c, 'ndvi').n_px / 100)] + [f(P(c, k).pearson_dev, 2, True) for k in ['ndvi', 'imperviousness', 'building_height_mean']] + [f(P(c, k).spearman_dev_sample, 2, True) for k in ['ndvi', 'imperviousness', 'building_height_mean']] + [f(P(c, 'ndvi').pearson_raw, 2, True), f(P(c, 'imperviousness').pearson_raw, 2, True)] for c in ['ALL'] + ordB]
t7 = table(['Klasse (dominant)', 'Zellen', 'r NDVI', 'r Versiegelung', 'r Gebäudehöhe', 'ρ NDVI (Stichprobe)', 'ρ Versiegelung (Stichprobe)', 'ρ Gebäudehöhe (Stichprobe)', 'r NDVI roh', 'r Versiegelung roh'], rows7)
t7b = table(['Klasse (dominant)', 'Steigung NDVI K je 1,0', 'Steigung Versiegelung K je 1 %-Punkt', 'r SVF'], [[DE[c], f(P(c, 'ndvi').slope_K_per_unit, 2, True), f(P(c, 'imperviousness').slope_K_per_unit, 4, True), f(P(c, 'svf').pearson_dev, 2, True)] for c in ['ALL'] + ordB])
B4 = b25['B4']; Hb = pd.DataFrame(B4['classes']).T.sort_values('share_of_hot', ascending=False)
t8 = table(['Klasse', 'Heiße Fläche km²', 'Anteil an heißer Fläche %', 'Anteil an Gesamtfläche %', 'Faktor', 'Anteil der Klasse, der heiß ist %'], [[DE[c], f(r.hot_area_km2, 2), f(100 * r.share_of_hot, 1), f(100 * r.share_of_valid, 1), f(r.ratio, 2), f(100 * r.frac_of_class_hot, 1)] for c, r in Hb.iterrows()])
nneg = [c for c in ordB if P(c, 'ndvi').pearson_dev < 0]; npos = [c for c in ordB if P(c, 'imperviousness').pearson_dev > 0.005]; nz = [c for c in ordB if abs(P(c, 'imperviousness').pearson_dev) <= 0.005]
hpos = [c for c in ordB if P(c, 'building_height_mean').pearson_dev > 0.005]
b25m = pd.Series({c: b25['B1'][c]['mean'] for c in CL}); b26m = pd.Series({c: b26['B1'][c]['mean'] for c in CL}); rho_a = spearmanr(A.anomaly_mean[CL], b25m)[0]; rho_a26 = spearmanr(A.anomaly_mean[CL], b26m)[0]
sens = {k: RB[k] for k in RB if k.startswith('sens')}
mx = lambda k: max(abs(sens[k]['B1'][c]['mean'] - RB[k[-4:]]['B1'][c]['mean']) for c in CL)
md_b = f"""# 4.8 Berlin-Produkt nach Stadtstrukturklassen (10 m, 2025 und 2026)

Stand: Rohmaterial für Kap. 4.8. Nur Fakten und Richtungen; keine Deutung. Das Produkt ist L4 Seed 2, Form "block1000-masked", Raster EPSG:25833, 10 m, {RB['2025']['overpass_valid_px'] and 3884} × 4 699 Pixel. Es gibt keine 10-m-Wahrheit; nichts hier validiert 10-m-Werte. Alle Zahlen aus `~/vertex-runs/analysis/produkt-stadtstruktur/` (Skripte `part_b_main.py`, `part_b3.py`, `write_docs.py`; Ergebnisse `result_b_main.json`, `result_b3.json`, `b3_correlations.csv`, Raster `season_anomaly_<Jahr>.tif`, `season_count_<Jahr>.tif`).

## Definitionen

- Eingabe: Überflug-Mosaike `~/vertex-runs/final/products/block1000-masked/l4/<Jahr>/overpass/*.lst10m.tif` ({b25['n_overpass_used']} Überflüge 2025, {b26['n_overpass_used']} Überflüge 2026; Gitter, CRS und Ursprung 369190 / 5838410 je Datei per Assertion geprüft). (src: `part_b_main.py`, Zeilen `run`, `read`)
- Anomalie je Überflug = Pixelwert minus Mittel aller gültigen Pixel des Überflugs (K). Saisonmittel = Mittel der Anomalien über die Überflüge, nur Pixel mit mindestens {b25['min_count']} gültigen Überflügen (Setzung). Gültige Saisonpixel: {i(b25['season_valid_px'])} (2025) und {i(b26['season_valid_px'])} (2026). Der Streifen am Rand (4 Pixelzeilen, 9 Pixelspalten) ist abgeschnitten, damit nur ganze 100-m-Zellen eingehen. (src: `result_b_main.json`, `2025.season_valid_px`, `2026.season_valid_px`; Raster `season_anomaly_2025.tif`, `season_anomaly_2026.tif`)
- Klassenzuordnung: es gibt kein 10-m-Klassenraster. Jedes 10-m-Pixel erhält die Klassenanteile seiner 100-m-Zelle (Stadtstruktur-Stand 2024, für 2025 und 2026 übernommen; 2026 hat keinen eigenen Stand). Klassenmittel sind mit dem Klassenanteil der Zelle gewichtet. Für B3 zählt die dominante Klasse mit Anteil ≥ 0,5. (src: `part_b_main.py`, `part_b3.py`)
- Gegenprobe: Mittel der Klasse über Zellen mit dominantem Anteil ≥ 0,5 aus dem geschriebenen Raster 2025: Wald −4,50 K (Anteilsgewicht −4,43), Gewerbe/Industrie +3,74 K (+3,60), Wasser −6,17 K (−5,76), niedrige Wohnbebauung +0,25 K (+0,24). (src: separate Nachrechnung mit `rasterio` auf `season_anomaly_2025.tif`; Werte in `result.md`)
- Die Zahl der gültigen Pixel des Saisonmittels bei Mindestanzahl 1 (8 513 065, 2025; 8 458 844, 2026) stimmt mit den gültigen Pixeln des Differenzkarten-Saisonmittels überein. (src: `result_b_main.json`, `sens_count1_2025.season_valid_px`, `sens_count1_2026.season_valid_px`; `~/vertex-runs/final/products/block1000-masked/diff_l4_minus_l1/diff_summary.json`)

## B1 Saisonmittel der Anomalie je Klasse (10 m)

"SD Pixel": SD der Saisonmittel-Pixel innerhalb der Klasse. "SD der Überflug-Mittel": SD (n−1) des Klassenmittels der Anomalie über die einzelnen Überflüge. Letzte Spalte zum Vergleich: Teil A (Landsat 100 m, Trainingsjahre).

{t5}

(src: `result_b_main.json`, Felder `2025.B1.<Klasse>.{{mean, sd_px, sd_across_overpass_of_class_mean}}` und `2026.B1`; Teil A: `~/vertex-runs/analysis/thermische-struktur/a1_a2_classes.csv`, `anomaly_mean`)

- Saisonmittel-Anomalie über alle Pixel: {f(b25['season_mean_all'],2,True)} K (2025) und {f(b26['season_mean_all'],2,True)} K (2026); SD {f(b25['season_sd_all'])} und {f(b26['season_sd_all'])} K. (src: `result_b_main.json`, `season_mean_all`, `season_sd_all`)
- Rangfolge der 21 Klassen nach Mittel: Spearman-ρ zwischen Teil A (Trainingsjahre, Landsat) und Produkt 2025 {f(rho_a)}, Produkt 2026 {f(rho_a26)}; zwischen Produkt 2025 und 2026 {f(spearmanr(b25m,b26m)[0])}. Heißeste Klasse 2025: {DE[b25m.idxmax()]} ({f(b25m.max(),2,True)} K), kälteste: {DE[b25m.idxmin()]} ({f(b25m.min(),2,True)} K). (src: `result_b_main.json`; `a1_a2_classes.csv`; Berechnung `scipy.stats.spearmanr`)
- Empfindlichkeit: nur Überflüge mit ≥ 4,5 Mio. gültigen Pixeln ({sens['sens_bigoverpass_2025']['n_overpass_used']} Überflüge 2025, {sens['sens_bigoverpass_2026']['n_overpass_used']} 2026) ändern ein Klassenmittel um höchstens {f(mx('sens_bigoverpass_2025'))} K (2025) und {f(mx('sens_bigoverpass_2026'))} K (2026); Mindestanzahl 1 statt {b25['min_count']} um höchstens {f(mx('sens_count1_2025'))} K (2025) und {f(mx('sens_count1_2026'))} K (2026). (src: `result_b_main.json`, Felder `sens_bigoverpass_<Jahr>`, `sens_count1_<Jahr>`)

## B2 Was 10 m hinzufügt: Streuung innerhalb der 100-m-Zelle

SD (Grundgesamtheit, ddof = 0) der 100 Produktpixel einer vollständig gültigen 100-m-Zelle je Überflug, gemittelt über die Überflüge; dann je Klasse klassenanteilsgewichtet gemittelt. "Streuung der Zell-SD": SD dieser Zell-SD über die Zellen der Klasse.

{t6}

(src: `result_b_main.json`, Felder `2025.B2.<Klasse>.{{mean_cell_sd, sd_across_cells}}`, `2026.B2`)

- Über alle Zellen: mittlere Zell-SD {f(b25['B2_all']['mean_cell_sd'])} K (Median {f(b25['B2_all']['median_cell_sd'])} K; {i(b25['B2_all']['n_cells'])} Zellen; im Mittel {f(b25['B2_all']['mean_overpasses_per_cell'],1)} Überflüge je Zelle) 2025 und {f(b26['B2_all']['mean_cell_sd'])} K (Median {f(b26['B2_all']['median_cell_sd'])} K; {i(b26['B2_all']['n_cells'])} Zellen; {f(b26['B2_all']['mean_overpasses_per_cell'],1)} Überflüge) 2026. (src: `result_b_main.json`, `2025.B2_all`, `2026.B2_all`)
- Größte Subpixel-Streuung: {DE[max(CL, key=lambda c: b25['B2'][c]['mean_cell_sd'])]} ({f(max(b25['B2'][c]['mean_cell_sd'] for c in CL))} K, 2025), kleinste {DE[min(CL, key=lambda c: b25['B2'][c]['mean_cell_sd'])]} ({f(min(b25['B2'][c]['mean_cell_sd'] for c in CL))} K). (src: `result_b_main.json`)

## B3 Plausibilität: Abweichung innerhalb der Zelle gegen 10-m-Merkmale

Abweichung des Produkts = 10-m-Wert minus Mittel der 100 Produktpixel der Zelle. Hauptwert: Pearson-r mit der Abweichung des Merkmals von seinem Zellmittel (Pixel minus Zellmittel); "roh": r mit dem Merkmalswert selbst. ρ aus einer Stichprobe von bis zu 15 000 Pixeln je Szene und Klasse. Nur vollständige Zellen (100 gültige Produktpixel, 100 endliche Merkmalspixel, `feature_valid == 1`); {len(json.load(open(PB+'result_b3.json'))['scenes'])} Szenen 2025 (größte Abdeckung: {', '.join(s[5:] for s in json.load(open(PB+'result_b3.json'))['scenes'])}); Zellen = Pixelzahl / 100, über die Szenen summiert (eine Zelle kann mehrfach, je Szene, zählen).

Erwartung: grüner → kälter (NDVI-Koeffizient negativ), versiegelter → wärmer (Versiegelung positiv), höhere Gebäude positiv/offen.

{t7}

(src: `~/vertex-runs/analysis/produkt-stadtstruktur/b3_correlations.csv`, Spalten `pearson_dev`, `spearman_dev_sample`, `pearson_raw`, `n_px`; `part_b3.py`; Pearson aus Summen über die Szenen, Gegenrechnung ρ aus der Stichprobe; Median der Szenen-Pearson in `per_scene_median_pearson_dev`)

{t7b}

(src: `b3_correlations.csv`, Spalten `slope_K_per_unit` (Regressionssteigung der Produktabweichung auf die Merkmalsabweichung), `pearson_dev` für SVF)

- NDVI: r ist in {len(nneg)} von {len(ordB)} Klassen negativ (folgt der Erwartung); positiv nur in: {', '.join(DE[c] for c in ordB if c not in nneg) or 'keiner Klasse'}. Über alle Klassen r = {f(P('ALL','ndvi').pearson_dev,2,True)}; Betrag je Klasse {f(min(abs(P(c,'ndvi').pearson_dev) for c in ordB))} bis {f(max(abs(P(c,'ndvi').pearson_dev) for c in ordB))}. (src: `b3_correlations.csv`)
- Versiegelung: r ist in {len(npos)} von {len(ordB)} Klassen positiv (folgt der Erwartung); etwa null (|r| ≤ 0,005) in: {', '.join(DE[c] for c in nz) or 'keiner Klasse'}. Über alle Klassen r = {f(P('ALL','imperviousness').pearson_dev,2,True)}. (src: `b3_correlations.csv`)
- Gebäudehöhe: r positiv in {len(hpos)} von {len(ordB)} Klassen, Betrag höchstens {f(max(abs(P(c,'building_height_mean').pearson_dev) for c in ordB))}; SVF: r nahe null ({f(min(P(c,'svf').pearson_dev for c in ordB),2,True)} bis {f(max(P(c,'svf').pearson_dev for c in ordB),2,True)}). (src: `b3_correlations.csv`)
- Wasser ist die Klasse, in der das Produkt nicht der Erwartung folgt (NDVI r = {f(P('water','ndvi').pearson_dev,2,True)}, Versiegelung r = {f(P('water','imperviousness').pearson_dev,2,True)}). (src: `b3_correlations.csv`)
- Die Standardabweichung der Produktabweichung innerhalb der Zelle beträgt {f(P('ALL','ndvi').sd_pred_dev)} K, die der NDVI-Abweichung {f(P('ALL','ndvi').sd_feature_dev)}, der Versiegelungsabweichung {f(P('ALL','imperviousness').sd_feature_dev,1)} %-Punkte (alle Stichprobenszenen). (src: `b3_correlations.csv`, `sd_pred_dev`, `sd_feature_dev`)

## B4 Hotspots 2025: obere 5 % der Saisonmittel-Anomalie

Schwelle: 95-%-Perzentil des Saisonmittels 2025 über alle gültigen Pixel = {f(B4['threshold_k'],2,True)} K; {i(B4['n_hot_px'])} Pixel, {f(B4['hot_area_km2_total'],2)} km². Heiße Fläche je Klasse = heiße Pixel × 100 m² × Klassenanteil der Zelle; "Faktor" = Anteil an der heißen Fläche geteilt durch Anteil an der Fläche aller gültigen Pixel.

{t8}

(src: `result_b_main.json`, `2025.B4.classes.<Klasse>.{{hot_area_km2, share_of_hot, share_of_valid, ratio, frac_of_class_hot}}`; Schwelle `2025.B4.threshold_k`; nicht klassifizierte heiße Fläche {f(B4['hot_area_unclassified_km2'],3)} km²)

- Die Klassen mit dem größten Anteil an der heißen Fläche: {', '.join(DE[c] + ' (' + f(100*Hb.loc[c,'share_of_hot'],1) + ' %)' for c in Hb.index[:3])}. (src: `result_b_main.json`)

## Grenzen

- Kein 10-m-Klassenraster: Klassengrenzen innerhalb einer 100-m-Zelle sind unbekannt; die Klassenanteile gelten für alle 100 Pixel einer Zelle. Damit sind B1–B4 klassengemischt, B2 und B3 enthalten Pixel der Nachbarklasse. Stand 2024 wird für 2025 und 2026 verwendet.
- Die Anomalie hängt vom Überflugmittel der jeweils gültigen Pixel ab; Überflüge mit kleiner Abdeckung (bis herab zu einigen Tausend Pixeln) haben ein Referenzmittel aus einem kleinen, nicht repräsentativen Ausschnitt. Das Saisonmittel mittelt über unterschiedliche Überflugmengen je Pixel (Mittel 7,3 Überflüge 2025; mindestens {b25['min_count']}); die Empfindlichkeitsrechnungen oben zeigen die Größenordnung.
- Das Produkt ist nur an wolkenfreien Tagen und nur auf Pixeln mit gültiger 100-m-Beobachtung und `feature_valid == 1` vorhanden; das Saisonmittel ist damit keine vollständige Sommerbeschreibung. Der Unterschied 2025/2026 in einzelnen Klassen (z. B. Landwirtschaft) umfasst andere Überflugdaten und Witterung.
- B3 prüft das Verhalten des Modells, nicht die Wahrheit: NDVI, Versiegelung, Gebäudehöhe und SVF sind Eingangsmerkmale des Modells. Eine Korrelation in erwarteter Richtung zeigt, dass das Modell die Merkmale nutzt, belegt aber nicht, dass die 10-m-Werte stimmen. Die Korrelationen sind klein im Betrag (siehe Tabelle), Ursache oder Wirkung wurden nicht untersucht.
- B3 nutzt {len(json.load(open(PB+'result_b3.json'))['scenes'])} Szenen aus 2025 (Stichprobe nach größter Abdeckung, ein Teil der Monate Mai–September); 2026 und die übrigen 33 Szenen wurden nicht gerechnet. Die Merkmals-Pixel sind die 10-m-Stapel `features/v6`; ob Versiegelung oder Gebäudehöhe nativ bei 10 m vorliegen oder aus gröberen Quellen kommen, wurde nicht geprüft.
- B2: Die Subpixel-SD enthält auch Streuung, die durch die Kachelung (160 × 160 Pixel ohne Überlappung) und die Überflug-Mosaike (Mittel zweier Szenenreihen) entstehen kann; dieser Anteil wurde nicht getrennt. Die SD wird auf ganzen Zellen gerechnet; Randzellen mit teilweise ungültigen Pixeln fehlen.
- Keine Unsicherheitsintervalle; Pixel und Zellen sind räumlich autokorreliert. Die Saisonmittel-Anomalie 2026 beruht auf einer Szenenauswahl bis 23.09.2026; die 100-m-Übereinstimmung 2026 steht nur zur Kontrolle in 4.7.
- Der Vergleich der Klassenmittel mit Teil A (Landsat 100 m, Trainingsjahre) beruht auf anderen Jahren, anderer Auflösung und anderer Klassengewichtung; nur die Rangfolge ist verglichen.

Prüfstatus: geprüft (CRS, Gitter und Ursprung per Assertion; Klassenmittel aus dem geschriebenen Raster zweiter Weg; Pearson aus Summen gegen Spearman aus Stichprobe; Zahl gültiger Pixel gegen Differenzkarte). Nicht geprüft: Karte der Ergebnisse angesehen, Unsicherheitsintervalle, 10-m-Nativität der Merkmale.
"""
open(MAT + '4.8-produkt-stadtstruktur.md', 'w').write(md_b)
open(PB + 'result.md', 'w').write(md_b.replace('# 4.8 Berlin-Produkt nach Stadtstrukturklassen (10 m, 2025 und 2026)', '# Part B result (10 m product by Proposal-B class)\n\nMirror of the German material file 4.8; scripts part_b_main.py, part_b3.py, write_docs.py; data: result_b_main.json, result_b3.json, *.csv; rasters season_anomaly_<year>.tif (K), season_count_<year>.tif.'))
json.dump(dict(A=json.load(open(TA + 'result.json')), B=RB, B3=json.load(open(PB + 'result_b3.json'))), open(PB + 'result.json', 'w'), indent=1)
print('ok')
