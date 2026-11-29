"""Chapter-3 evidence numbers from the v4 selection bundle and the EDA-v3 tables (both read from GCS, copied here).
Run: python methodik_belege.py  (pandas+pyarrow). Writes methodik-belege.json next to this file."""
import json
from pathlib import Path
import pandas as pd
H = Path(__file__).parent
m = pd.read_parquet(H / "v4-bundle/manifest.parquet"); p = pd.read_parquet(H / "v4-bundle/pairings.parquet")
r = json.load(open(H / "v4-bundle/manifest_report.json"))
d = pd.DataFrame(r["dropped_anchors"])
yr = lambda s: s.str.extract(r"_(\d{4})\d{4}_02_")[0].astype(int)
d["year"] = yr(d.scene_id); p["year"] = yr(p.landsat_scene_id)
t = pd.DataFrame({"anchors_coupled": p.groupby("year").size(), "anchors_dropped": d.groupby("year").size()}).fillna(0).astype(int)
t["anchors_total"] = t.sum(axis=1)
reasons = d.groupby(["year", "reason"]).size().unstack(fill_value=0)
acq = pd.to_datetime(m[m.role == "anchor"].acquisition_datetime)
tabs = H / "eda-v3/tables"
inv = pd.read_parquet(tabs / "inventory_by_split_year_season.parquet")
el = pd.read_parquet(tabs / "eligibility_rates.parquet"); ls = pd.read_parquet(tabs / "lst_distribution.parquet")
bw = pd.read_parquet(tabs / "lst_between_within.parquet"); cov = pd.read_parquet(tabs / "coverage_cells.parquet")
sp = inv[inv.grain == "split"].set_index("split")
out = {
 "v4_bundle": {"counts": r["counts"], "dropped_reasons": r["dropped_reasons"], "bundle_id": r["bundle_id"], "cutoff_utc": r["cutoff_utc"],
               "per_year": t.to_dict("index"), "dropped_reason_by_year": reasons.to_dict("index"),
               "landsat_platform_anchors": m[m.role == "anchor"].platform.value_counts().to_dict(),
               "anchor_acq_utc_time_min_max": [acq.dt.strftime("%H:%M:%S").min(), acq.dt.strftime("%H:%M:%S").max()],
               "anchor_acq_utc_time_median": str(acq.dt.time.astype(str).sort_values().iloc[len(acq) // 2]),
               "pairing_abs_dt_days": {"min": float(p.dt_seconds.abs().min() / 86400), "median": float(p.dt_seconds.abs().median() / 86400), "max": float(p.dt_seconds.abs().max() / 86400),
                                       "share_same_day_lt_1h": float((p.dt_seconds.abs() < 3600).mean())},
                "denylist_scenes_in_manifest": int(m.scene_id.str.contains("20220827").sum()),
                "denylist_scenes_dropped_as": d[d.scene_id.str.contains("20220827")][["scene_id", "reason"]].to_dict("records")},
 "eda_v3": {"n_scenes_scanned": 266, "split_inventory": sp[["n_scenes", "n_published", "n_excluded", "n_eligible_cells_manifest", "n_unique_cells"]].to_dict("index"),
            "eligibility_rate_target_valid_aoi": el[el.grain == "split"].set_index("split").eligibility_rate.to_dict(),
            "eligibility_rate_full_rectangle": el[el.grain == "split"].set_index("split").full_rectangle_eligibility_rate.to_dict(),
            "lst_k_observation_weighted": ls[(ls.grain == "split") & (ls.weighting == "observation")].set_index("split")[["n", "mean", "std", "n_scenes"]].to_dict("index"),
            "lst_k_equal_scene": ls[(ls.grain == "split") & (ls.weighting == "equal_scene")].set_index("split")[["mean", "std", "n_scenes"]].to_dict("index"),
            "lst_between_within": bw.set_index("split")[["n_scenes", "n_observations", "between_std", "mean_within_std", "pooled_std", "mean_of_scene_means"]].to_dict("index"),
            "coverage_cells_by_year": cov[cov.grain == "year"].set_index("year")[["n_aoi_cells", "n_unique_eligible_cells", "fraction_aoi_eligible"]].to_dict("index"),
            "coverage_cells_all": cov[cov.grain == "all"].iloc[0].to_dict()},
}
(H / "methodik-belege.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out["v4_bundle"]["anchor_acq_utc_time_min_max"]), out["v4_bundle"]["anchor_acq_utc_time_median"], out["v4_bundle"]["pairing_abs_dt_days"])
