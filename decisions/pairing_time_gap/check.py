"""pairing_time_gap: does the time between a Landsat and a Sentinel-2 image matter?

Question
    Within a few days, is the time between the two images smaller than what
    two Sentinel-2 images differ by anyway (atmospheric correction, viewing
    geometry)? Should the nearest or the clearest Sentinel-2 image win?

Data
    The Sentinel-2 mosaics of the paired overpasses 2017 to 2023: the stage's
    images sentinel2/<overpass>.tif, one per Sentinel-2 acquisition day listed in
    overpasses.parquet, read as exact 10 x 10 means at 100 m. All pairs of mosaics
    of the same year at most 16 days apart. Per pair the median absolute
    difference of NDVI, red and near infrared over 100 m cells that are clear in
    both images. A 100 m cell counts only if all its 100 10 m pixels are valid in
    both images and lie inside Berlin. Pairs with fewer than MIN_CELLS such cells
    are left out. Acquisition times, satellites and relative orbits come from the
    Sentinel-2 items of each day (the cached search).

Method
    difference = a + b * days, ordinary least squares over the pairs, for NDVI.
    a is what two images differ by without any time passing, b is the change
    per day. Uncertainty: bootstrap over mosaics (a pair is drawn with weight
    m_i * m_j when mosaic i is drawn m_i times), 95 % percentile interval.
    The fit is also reported for pairs of the same relative orbit and for
    pairs of different orbits.

Criterion (fixed before the run, decisions/README.md)
    A gap of g days is harmless if b * g < a, for NDVI. The limit is the
    largest whole number of days up to 5 that is harmless. If the present
    limit of 3 days is harmless, the clearest image keeps winning over the
    nearest; if not, the limit drops to the largest harmless gap. Also
    reported: how many paired scenes each limit from 1 to 5 days leaves.

Run
    uv run python decisions/pairing_time_gap/check.py [--config FILE ...] [--out DIR]
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import _tree  # noqa: E402

from blst import grid, landsat, select, sentinel2  # noqa: E402
from blst.channels import BANDS  # noqa: E402

MAX_DAYS = 16  # largest gap between two mosaics
MIN_CELLS = 5000  # least common clear 100 m cells for a pair to count
PRESENT_LIMIT = 3  # days, the value this check backs
N_BOOT = 2000


# --- data ------------------------------------------------------------------------------------
def mosaics(cfg) -> pd.DataFrame:
    """One row per Sentinel-2 acquisition day paired in the check years: time, satellite, orbit."""
    overpasses = _tree.overpasses(cfg)
    days = overpasses.drop_duplicates("s2_date").sort_values("s2_date")
    items = sentinel2.items_by_id(cfg, sorted(days.year.unique()))
    rows = []
    for r in days.itertuples():
        ids = list(r.s2_items)
        rows.append(
            {
                "mosaic": str(r.s2_date),
                "overpass": r.overpass,
                "year": int(r.year),
                "t": pd.Timestamp(select.mean_time([items[i] for i in ids])),
                # two satellites on one day give a combined label
                "orbit": "+".join(sorted({i.split("_")[3][1:] for i in ids})),
                "sat": "+".join(sorted({i[:3] for i in ids})),
            }
        )
    return pd.DataFrame(rows)


def read_cells(cfg, overpass: str, inside: np.ndarray) -> dict:
    """Red and near infrared as exact 10 x 10 means; a cell is clear if all 100 pixels are valid."""
    path, factor = cfg.paths.sentinel2(overpass), cfg.grid.cell_m // cfg.grid.fine_m
    red, nir = (
        grid.block_mean(sentinel2.read_band(cfg, path, BANDS.index(b) + 1), factor)
        for b in ("B04", "B08")
    )
    return {"red": red, "nir": nir, "clear": np.isfinite(red) & np.isfinite(nir) & inside}


def ndvi(red, nir):
    return (nir - red) / (nir + red)


def pair_metrics(a: dict, b: dict) -> dict:
    ok = a["clear"] & b["clear"]
    out = {"n_cells": int(ok.sum())}
    if out["n_cells"] == 0:
        return out
    d_ndvi = ndvi(a["red"][ok], a["nir"][ok]) - ndvi(b["red"][ok], b["nir"][ok])
    out["ndvi"] = float(np.nanmedian(np.abs(d_ndvi)))
    out["red"] = float(np.median(np.abs(a["red"][ok] - b["red"][ok])))
    out["nir"] = float(np.median(np.abs(a["nir"][ok] - b["nir"][ok])))
    return out


def pairs(s2: pd.DataFrame, cells: dict) -> pd.DataFrame:
    """All pairs of mosaics of the same year at most MAX_DAYS apart."""
    rows = []
    for _, g in s2.groupby("year"):
        for a, b in itertools.combinations(g.itertuples(), 2):
            days = abs((a.t - b.t).total_seconds()) / 86400
            if days <= MAX_DAYS:
                rows.append(
                    {
                        "i": a.mosaic,
                        "j": b.mosaic,
                        "days": days,
                        "same_orbit": a.orbit == b.orbit,
                        "sats": "".join(sorted([a.sat[2], b.sat[2]])),
                        **pair_metrics(cells[a.mosaic], cells[b.mosaic]),
                    }
                )
    return pd.DataFrame(rows)


# --- measurement -----------------------------------------------------------------------------
def wls(x, y, w):
    """Weighted least squares y = a + b x; returns (a, b)."""
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    b = np.sum(w * (x - mx) * (y - my)) / np.sum(w * (x - mx) ** 2)
    return my - b * mx, b


def limit_days(a: float, b: float) -> int:
    """Largest whole number of days g in 0..5 with b * g < a (0: not even 1 day)."""
    return max((g for g in range(1, 6) if b * g < a), default=0)


def fit(df: pd.DataFrame, mosaic_ids: list[str], col: str, rng) -> dict:
    """OLS of col on days with a bootstrap over mosaics."""
    if df.days.nunique() < 2:
        raise ValueError(f"fit of {col}: {len(df)} pairs, fewer than two distinct gaps")
    x, y = df["days"].to_numpy(), df[col].to_numpy()
    a, b = wls(x, y, np.ones(len(x)))
    res = y - (a + b * x)
    se_b = np.sqrt(res.var(ddof=2) / np.sum((x - x.mean()) ** 2))
    idx = {m: k for k, m in enumerate(mosaic_ids)}
    i, j = df["i"].map(idx).to_numpy(), df["j"].map(idx).to_numpy()
    boot = []
    for _ in range(N_BOOT):
        m = rng.multinomial(len(mosaic_ids), np.full(len(mosaic_ids), 1 / len(mosaic_ids)))
        w = (m[i] * m[j]).astype(float)
        if w.sum() == 0 or np.ptp(x[w > 0]) == 0:
            continue
        boot.append(wls(x, y, w))
    boot = np.array(boot)
    lim = np.array([limit_days(*ab) for ab in boot])

    def q(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {
        "n_pairs": len(df),
        "days_min": float(x.min()),
        "days_max": float(x.max()),
        "a": float(a),
        "a_ci95": q(boot[:, 0]),
        "b": float(b),
        "b_ci95": q(boot[:, 1]),
        "b_ols_se": float(se_b),
        "limit_days": limit_days(a, b),
        "limit_ge_present_share_boot": float((lim >= PRESENT_LIMIT).mean()),
        "n_boot": len(boot),
    }


def fits(used: pd.DataFrame, mosaic_ids: list[str]) -> dict:
    rng = np.random.default_rng(0)
    res = {
        "fit_all": fit(used, mosaic_ids, "ndvi", rng),
        "fit_same_orbit": fit(used[used.same_orbit], mosaic_ids, "ndvi", rng),
        "fit_different_orbit": fit(used[~used.same_orbit], mosaic_ids, "ndvi", rng),
        "fit_all_red": fit(used, mosaic_ids, "red", rng),
        "fit_all_nir": fit(used, mosaic_ids, "nir", rng),
    }
    # second way: numpy polyfit gives the same line as the hand-written least squares
    assert np.allclose(
        np.polyfit(used.days, used.ndvi, 1), [res["fit_all"]["b"], res["fit_all"]["a"]]
    )
    # aggregation the other way: median per whole number of days, then the line through those
    med = used.groupby(used.days.round().astype(int)).ndvi.median()
    res["fit_through_medians_per_day"] = dict(
        zip(("b", "a"), map(float, np.polyfit(med.index, med.values, 1)), strict=True)
    )
    return res


def scenes_per_limit(cfg) -> dict:
    """Paired Landsat scenes whose overpass has its partner within g days; the pairing window
    is max_gap_days, so larger limits cannot be counted."""
    overpasses = _tree.overpasses(cfg)
    scenes = overpasses.landsat_items.map(len)
    counts = {"paired_scenes_2017_2023": int(scenes.sum())}
    for g in range(1, 6):
        within = scenes[overpasses.gap_days <= g].sum()
        counts[f"limit_{g}_days"] = int(within) if g <= cfg.select.max_gap_days else None
    return counts


# --- output ----------------------------------------------------------------------------------
def plausibility(cells: dict, share: dict) -> None:
    """NDVI and reflectance of the clearest mosaic, printed as a hand check."""
    c = cells[max(share, key=share.get)]
    ok = c["clear"]
    nd = ndvi(c["red"][ok], c["nir"][ok])
    p1, p50, p99 = np.percentile(nd, [1, 50, 99])
    print(
        f"clearest mosaic NDVI p1 {p1:.2f} p50 {p50:.2f} p99 {p99:.2f}, "
        f"share < 0 {(nd < 0).mean():.3f}, > 0.7 {(nd > 0.7).mean():.3f}; "
        f"red max {c['red'][ok].max():.2f}, nir max {c['nir'][ok].max():.2f}"
    )


def main() -> None:
    cfg, out = _tree.setup(__file__, __doc__)
    s2 = mosaics(cfg)
    print(f"mosaics: {len(s2)}", s2.groupby("year").size().to_dict())
    factor = cfg.grid.cell_m // cfg.grid.fine_m
    inside = grid.block_mean(landsat.berlin_mask(cfg, cfg.grid.fine_m).astype(float), factor) == 1
    cells = {r.mosaic: read_cells(cfg, r.overpass, inside) for r in s2.itertuples()}
    share = {k: float(v["clear"].sum() / inside.sum()) for k, v in cells.items()}
    plausibility(cells, share)

    all_pairs = pairs(s2, cells)
    used = all_pairs[all_pairs.n_cells >= MIN_CELLS].reset_index(drop=True)
    if len(used) < 3:
        raise ValueError(f"{len(used)} pairs with at least {MIN_CELLS} common clear cells")
    print(f"pairs within {MAX_DAYS} days: {len(all_pairs)}, used: {len(used)}")
    res = fits(used, list(s2.mosaic))
    f = res["fit_all"]
    res |= {
        "check": "pairing_time_gap",
        "data": {
            "mosaics": len(s2),
            "mosaics_per_year": s2.groupby("year").size().to_dict(),
            "satellites": s2.sat.value_counts().to_dict(),
            "relative_orbits": s2.orbit.value_counts().to_dict(),
            "pairs_within_16_days": len(all_pairs),
            "pairs_used": len(used),
            "min_cells": MIN_CELLS,
            "pairs_by_orbit_relation": {
                "same": int(used.same_orbit.sum()),
                "different": int((~used.same_orbit).sum()),
            },
            "aoi_cells_100m": int(inside.sum()),
        },
        "criterion": "limit = largest whole g in 1..5 with b*g < a (NDVI, all pairs); "
        "keep present limit if limit >= 3",
        "limit_days": f["limit_days"],
        "present_limit_days": PRESENT_LIMIT,
        "present_limit_harmless": f["limit_days"] >= PRESENT_LIMIT,
        "decision": (
            "present limit of 3 days is harmless: the clearest image keeps winning over the nearest"
            if f["limit_days"] >= PRESENT_LIMIT
            else f"limit drops to {f['limit_days']} days"
        ),
        "scenes_per_limit": scenes_per_limit(cfg),
        "gaps_by_day": {
            int(k): {
                "n": len(v),
                "same_orbit": int(v.same_orbit.sum()),
                "median_ndvi_diff": float(v.ndvi.median()),
            }
            for k, v in used.groupby(used.days.round().astype(int))
        },
        "pairs": used.round({"days": 4, "ndvi": 6, "red": 6, "nir": 6}).to_dict("records"),
    }
    _tree.write_result(out, res)
    print("fit_all:", f)
    print("limit by criterion:", res["limit_days"], "->", res["decision"])


if __name__ == "__main__":
    main()
