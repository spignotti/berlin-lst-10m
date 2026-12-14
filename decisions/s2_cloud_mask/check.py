"""s2_cloud_mask: does the Sentinel-2 scene classification leave cloud or shadow in clear pixels?

Question
    Does the scene classification (SCL) leave cloud or cloud shadow in pixels
    it calls clear, how far around its mask, and does the projected cloud
    shadow (so far one cloud base height of 1 000 m) do its job?

Data
    Sentinel-2 L2A items (Planetary Computer, cached under raw/ by blst.sources)
    of the acquisition days paired with the overpasses 2017 to 2023
    (overpasses.parquet, one mosaic per day). The tiles of a day are mosaicked
    and read by the pipeline (blst.sentinel2.donors, .reflectance) on the 10 m
    grid; the analysis runs on 60 m pixels aligned with the Sentinel-2 20 m and
    60 m lattice: B04 and B08 as means of their 6 x 6 10 m pixels, a 60 m pixel
    in M (or cloud) if any of its 10 m pixels is. Sun azimuth (clockwise from
    north) and zenith: item properties, weighted by donor share as the pipeline
    does. The unit is the acquisition day (mosaic).

Definitions
    M = SCL classes 0, 1, 3, 8, 9, 10, 11 (0 also where no tile gives a pixel).
    Only pixels wholly inside Berlin are analysed; distance = from a pixel centre
    to the nearest centre of an M pixel (so at least 60 m), measured to M
    anywhere in the grid.
    Anomaly of a pixel = reflectance minus the pixel's median over its clear
    (not in M) observations of the same year (at least MIN_OBS), then minus the
    median anomaly of the pixels at least FAR_M from M in the same scene,
    so seasonal change of vegetation within a year drops out.
    Shifted masks: the pipeline's shadow zone (blst.sentinel2.shadow_zone) at
    60 m, the cloud mask (classes 8, 9) moved away from the sun by
    height x tan(zenith).

Criteria (fixed before the run in decisions/README.md, section s2_cloud_mask)
    Part 1. Per scene the median anomaly of red and near infrared per 100 m
    bin of distance to M, then the median over scenes (95 % bootstrap
    interval over scenes). Limits L_RED = 0.0043, L_NIR = 0.011 (half the
    intercepts of pairing_time_gap). The buffer is the smallest multiple of
    100 m from whose bin on, and for the following 500 m, red stays at most
    +L_RED (cloud left over lifts red) and near infrared stays at least
    -L_NIR (shadow left over darkens it). Also reported: the same with
    absolute values, and the share of clear pixels each buffer 100..1000 m removes.
    Part 2. Scenes with at least 1 % cloud (classes 8, 9) and at least 20 %
    clear pixels. The cloud mask is shifted for 250 ... 6000 m. Per height the
    median near-infrared anomaly of the pixels under the shifted mask that M
    leaves clear; the strongest darkening is the scene's cloud height.
    Projection is dropped if, with the part 1 buffer applied, the darkening
    stays below L_NIR. The text allows two readings, both reported side by
    side: (i) the median over scenes of each scene's strongest darkening (at
    its own height) stays below L_NIR: the projection is dropped; (ii) every
    scene stays below it: otherwise heights between the 10th and 90th
    percentile of the scenes' cloud heights are projected on top of the
    buffer. The per-height median over scenes is reported too.

Supplement (decisions/README.md, "Supplement to `s2_cloud_mask`")
    Scenes with at least 1 % cloud and 20 % clear, far field or not. Corridor =
    union of the cloud mask shifted for 250 ... 6000 m in steps of 250 m.
    Reference of a scene = median near-infrared anomaly of the pixels M leaves
    clear outside the corridor. Missed shadow = clear pixels in the corridor
    with an anomaly at least 0.05 below the reference (blst.sentinel2.shadow,
    rule (d) as the pipeline applies it). Rules: (a) M alone, (b) M +
    corridor, (c) M + corridor pixels with near infrared below 0.15, (d) M +
    corridor pixels at least 0.05 below the reference. A rule replaces M alone
    if it removes at least 80 % of the missed shadow (summed over scenes) and
    costs at most 5 % of the clear pixels in the median scene; of those that
    pass the first of (c), (d), (b) wins. If the missed shadow is below 0.5 %
    of the clear pixels in every scene, M alone stays. Water (permanently dark)
    is my definition: year median near infrared of the pixel below 0.05.

Run
    uv run python decisions/s2_cloud_mask/check.py [--config FILE ...] [--out DIR]
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import _tree  # noqa: E402

from blst import landsat, select, sentinel2  # noqa: E402
from blst.sources import stac  # noqa: E402

RES = 60  # m, analysis pixel
M_CLASSES, CLOUD_CLASSES = (0, 1, 3, 8, 9, 10, 11), (8, 9)
L_RED, L_NIR = 0.0043, 0.011
MIN_OBS = 5  # clear observations of a pixel in a year for its median
FAR_M, MIN_FAR_PX = 3000, 500  # far field: distance and least pixels for a scene to count
BIN_M, N_BINS, STAY_BINS = 100, 30, 5  # bin k = [100k, 100k+100) m; bin k and the next 500 m
MIN_PX_BIN, MIN_SCENES_BIN = 30, 10
HEIGHTS = (250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000)
PRESENT_HEIGHT = 1000
BUFFERS = range(100, 1001, 100)
MIN_CLOUD, MIN_CLEAR = 0.01, 0.20
COMPACT_CLOUD = 0.10  # cloud share of the scene the direction illustration may use
MAX_MISSING_AOI = 0.005  # coverage gate the pipeline had when the check was first run
N_BOOT = 2000
PICK = (0, 1, 2, 3, 5)  # bins printed on screen
CURVE_KEYS = ("median", "lo", "hi")
TILE_BANDS = {"nir": "B08", "red": "B04"}
# supplement
CORRIDOR_M, CORRIDOR_STEP_M = (250, 6000), 250
DROP_NIR, DARK_NIR, WATER_NIR = 0.05, 0.15, 0.05  # below reference by; dark pixel; water
MIN_REMOVED, MAX_COST, NEGLIGIBLE = 0.80, 0.05, 0.005
RULES = {
    "a": "M alone",
    "b": "M + corridor",
    "c": "M + corridor below 0.15",
    "d": "M + corridor 0.05 below reference",
}
KNOWN_SHADOW_DAYS = ("2018-05-22", "2022-09-03")


# --- the pipeline's functions at 60 m with the check's values ----------------------------------
def at60(cfg, heights=CORRIDOR_M):
    """Settings for blst.sentinel2's mask functions: 60 m pixels, M, the cloud classes, the
    shift heights (low, high) in CORRIDOR_STEP_M steps and the darkness step DROP_NIR."""
    shadow = cfg.sentinel2.shadow.model_copy(
        update={
            "cloud_heights_m": heights,
            "height_step_m": CORRIDOR_STEP_M,
            "nir_drop": DROP_NIR,
            "cloud_classes": list(CLOUD_CLASSES),
        }
    )
    s2 = cfg.sentinel2.model_copy(update={"mask_classes": list(M_CLASSES), "shadow": shadow})
    return cfg.model_copy(
        update={"grid": cfg.grid.model_copy(update={"fine_m": RES}), "sentinel2": s2}
    )


def shifted(cfg, s, height, offset_deg=0.0):
    """The cloud mask of a scene moved away from the sun (turned by offset_deg) for one height."""
    return sentinel2.shadow_zone(
        at60(cfg, (height, height)), s["cloud"], s["az"] + offset_deg, s["zen"]
    )


def corridor(cfg, s):
    return sentinel2.shadow_zone(at60(cfg), s["cloud"], s["az"], s["zen"])


# --- data ------------------------------------------------------------------------------------
def to60(cfg, a: np.ndarray, how) -> np.ndarray:
    """10 m array of the area to 60 m pixels on multiples of 60 m (cut to whole pixels)."""
    west, south, east, north = cfg.area.bounds
    f, k = cfg.grid.fine_m, RES // cfg.grid.fine_m
    r0, c0 = int(north % RES // f), int(-west % RES // f)
    rows, cols = (a.shape[0] - r0) // k, (a.shape[1] - c0) // k
    return how(a[r0 : r0 + rows * k, c0 : c0 + cols * k].reshape(rows, k, cols, k), axis=(1, 3))


def acquisitions(cfg) -> pd.DataFrame:
    """One row per paired Sentinel-2 acquisition day of the check years: mosaic id, year, items."""
    overpasses = _tree.overpasses(cfg)
    days = overpasses.drop_duplicates("s2_date").sort_values("s2_date")
    items = sentinel2.items_by_id(cfg, sorted(days.year.unique()))
    return pd.DataFrame(
        {
            "mosaic": days.s2_date.astype(str).to_numpy(),
            "year": days.year.astype(int).to_numpy(),
            "items": [[items[i] for i in ids] for ids in days.s2_items],
        }
    )


def read_day(cfg, items: list[dict], aoi: np.ndarray) -> dict:
    """Mosaic of one day at 60 m: red, nir (NaN in M), M, cloud, sun angles, AOI without a tile."""
    order, donor, classes = sentinel2.donors(cfg, items)
    used = [(k, it) for k, it in enumerate(order) if (donor == k).any()]
    stac.read_many(cfg, [(it, band, 0.0) for _, it in used for band in ("B04", "B08")])
    m10 = ~sentinel2.clear(at60(cfg), classes)
    red, nir = (np.full(donor.shape, np.nan, np.float32) for _ in range(2))
    az = zen = 0.0
    for k, item in used:
        take = donor == k
        red[take] = sentinel2.reflectance(cfg, item, "B04")[take]
        nir[take] = sentinel2.reflectance(cfg, item, "B08")[take]
        weight = take.sum() / (donor >= 0).sum()  # as blst.sentinel2.mosaic weights the angles
        az += weight * item["properties"]["s2:mean_solar_azimuth"]
        zen += weight * item["properties"]["s2:mean_solar_zenith"]
    m = to60(cfg, m10, np.any)
    return {
        "red": np.where(m, np.nan, to60(cfg, red, np.mean)),
        "nir": np.where(m, np.nan, to60(cfg, nir, np.mean)),
        "m": m,
        "cloud": to60(cfg, np.isin(classes, CLOUD_CLASSES), np.any),
        "az": az,
        "zen": zen,
        "missing": float((to60(cfg, donor < 0, np.any) & aoi).sum() / aoi.sum()),
        "n_items": len(used),
    }


def year_anomalies(scenes: dict, years: dict) -> dict:
    """reflectance - per-pixel median over the clear observations of the same year (red, nir)."""
    out = {}
    for y in sorted(set(years.values())):
        ids = [s for s in scenes if years[s] == y]
        for band in ("red", "nir"):
            stack = np.stack([scenes[s][band] for s in ids])  # NaN in M
            med = np.where(np.isfinite(stack).sum(0) >= MIN_OBS, np.nanmedian(stack, 0), np.nan)
            for s, layer in zip(ids, stack - med, strict=True):
                out.setdefault(s, {})[band] = layer
                out[s][band + "_median"] = med
    return out


def load_scenes(cfg):
    """All mosaics, the coverage gate, the AOI and the anomalies."""
    days = acquisitions(cfg)
    print("mosaics:", len(days), days.groupby("year").size().to_dict())
    aoi = to60(cfg, landsat.berlin_mask(cfg, cfg.grid.fine_m), np.all)
    print("grid", aoi.shape, "pixels", RES, "m; inside Berlin:", int(aoi.sum()))
    mosaics = {}
    for r in days.itertuples():
        mosaics[r.mosaic] = read_day(cfg, r.items, aoi)
        print(r.mosaic, f"M {mosaics[r.mosaic]['m'][aoi].mean():.1%}", flush=True)
    years = dict(zip(days.mosaic, days.year, strict=True))
    gate = sorted(k for k, v in mosaics.items() if v["missing"] > MAX_MISSING_AOI)
    print(f"coverage gate (> {MAX_MISSING_AOI:.1%} of the AOI without a tile): {gate}")
    scenes = {k: v for k, v in mosaics.items() if k not in gate}
    lat, lon = select.area_centre(cfg)
    sun = {
        r.mosaic: select.sun_position(select.mean_time(r.items), lat, lon)
        for r in days.itertuples()
    }
    print(
        "sun azimuth / zenith of the items against the pipeline's NOAA formula, max abs (deg):",
        max(abs(scenes[k]["az"] - sun[k][0]) for k in scenes),
        max(abs(scenes[k]["zen"] - (90 - sun[k][1])) for k in scenes),
    )
    return days, aoi, scenes, years, gate, year_anomalies(scenes, years)


def check_data(cfg, days, scenes, aoi) -> dict:
    """Plausibility of the clearest scene's reflectances and a zone 32 against 33 tile check."""
    best = min(scenes, key=lambda k: scenes[k]["m"][aoi].mean())
    sb = scenes[best]
    ok = aoi & ~sb["m"]
    nd = (sb["nir"][ok] - sb["red"][ok]) / (sb["nir"][ok] + sb["red"][ok])
    plaus = {
        "scene": best,
        "M_share_aoi": float(sb["m"][aoi].mean()),
        "red_p1_p50_p99": np.percentile(sb["red"][ok], [1, 50, 99]).tolist(),
        "nir_p1_p50_p99": np.percentile(sb["nir"][ok], [1, 50, 99]).tolist(),
        "ndvi_p1_p50_p99": np.percentile(nd, [1, 50, 99]).tolist(),
    }
    print("plausibility of the clearest scene:", plaus)
    items = days.set_index("mosaic")["items"][best]
    return {"plausibility": plaus, "read_check": zone_check(cfg, best, items)}


def zone_check(cfg, scene: str, items: list[dict]) -> dict:
    """A UTM 32 tile, put on the grid by nearest neighbour, against a UTM 33 tile of the same
    acquisition, at 60 m where both are clear."""
    tiles = {}
    for zone in ("T32", "T33"):
        item = next((it for it in items if f"_{zone}" in it["id"]), None)
        if item is None:
            return {"scene": scene, "t32_vs_t33_pixels": 0}
        clear = sentinel2.clear(at60(cfg), sentinel2.scl(cfg, item))
        tiles[zone] = {
            "m": ~to60(cfg, clear, np.all),
            **{
                name: to60(cfg, sentinel2.reflectance(cfg, item, band), np.mean)
                for name, band in TILE_BANDS.items()
            },
        }
    both = ~tiles["T32"]["m"] & ~tiles["T33"]["m"]
    out = {"scene": scene, "t32_vs_t33_pixels": int(both.sum())}
    for band in TILE_BANDS:
        diff = np.abs(tiles["T32"][band] - tiles["T33"][band])[both]
        out[f"t32_vs_t33_median_abs_diff_{band}"] = float(np.median(diff)) if both.any() else None
    print("zone 32 against zone 33:", out)
    return out


def nanlist(a) -> list:
    return [None if not np.isfinite(x) else float(x) for x in a]


# --- part 1: distance ------------------------------------------------------------------------
def relative(anom: np.ndarray, far: np.ndarray) -> np.ndarray:
    """Anomaly minus the median anomaly of the far-field pixels."""
    return anom - np.median(anom[far & np.isfinite(anom)])


def distance(mask: np.ndarray) -> np.ndarray:
    """m from a pixel centre to the nearest centre of a masked pixel (inf if nothing is masked)."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return distance_transform_edt(~mask, sampling=RES)


def far_field(mask, aoi, anom):
    far = (distance(mask) >= FAR_M) & aoi & np.isfinite(anom["red"]) & np.isfinite(anom["nir"])
    return far if far.sum() >= MIN_FAR_PX else None


def scene_curve(mask, aoi, anom) -> np.ndarray | None:
    """(2, N_BINS) median relative anomaly of red and nir per distance bin (None: no far field)."""
    far = far_field(mask, aoi, anom)
    if far is None:
        return None
    k = np.minimum(distance(mask) // BIN_M, N_BINS).astype(int)
    ok = aoi & ~mask
    out = np.full((2, N_BINS), np.nan)
    for b, band in enumerate(("red", "nir")):
        rel = relative(anom[band], far)
        for j in range(N_BINS):
            v = rel[ok & (k == j) & np.isfinite(rel)]
            if len(v) >= MIN_PX_BIN:
                out[b, j] = np.median(v)
    return out


def over_scenes(curves: np.ndarray, rng) -> dict:
    """Median over scenes per bin (needs MIN_SCENES_BIN) with a bootstrap interval over scenes."""
    n = np.isfinite(curves).sum(0)
    med = np.where(n >= MIN_SCENES_BIN, np.nanmedian(curves, 0), np.nan)
    boot = np.stack(
        [np.nanmedian(curves[rng.integers(0, len(curves), len(curves))], 0) for _ in range(N_BOOT)]
    )
    lo, hi = np.percentile(boot, [2.5, 97.5], 0)
    return {"median": med, "lo": lo, "hi": hi, "n": n, "boot": boot}


def buffer_m(med: np.ndarray, absolute=False) -> int | None:
    """Smallest multiple of 100 m from whose bin on (and 500 m further) red <= +L_RED and
    nir >= -L_NIR."""
    red, nir = med[0], med[1]
    if absolute:
        good = (np.abs(red) <= L_RED) & (np.abs(nir) <= L_NIR)
    else:
        good = (red <= L_RED) & (nir >= -L_NIR)
    for k in range(N_BINS - STAY_BINS):
        if good[k : k + STAY_BINS + 1].all():  # an empty (NaN) bin is never good
            return k * BIN_M
    return None


def pooled_removed(scenes, aoi) -> dict:
    """Share of the pixels M leaves clear (inside Berlin) that a buffer of b metres removes."""
    total, removed = 0, {b: 0 for b in BUFFERS}
    for s in scenes.values():
        d, ok = distance(s["m"]), aoi & ~s["m"]
        total += ok.sum()
        for b in BUFFERS:
            removed[b] += ((d < b) & ok).sum()
    return {b: float(v / total) for b, v in removed.items()}


def run_part1(scenes, aoi, anomalies, rng) -> dict:
    names, curves = [], []
    for k, s in scenes.items():
        c = scene_curve(s["m"], aoi, anomalies[k])
        if c is not None and np.isfinite(c[:, :5]).any():
            names.append(k)
            curves.append(c)
    if not curves:
        raise ValueError("part 1: no scene with M and a far field")
    curves = np.stack(curves)
    print("part 1 scenes (with M and a far field):", len(names), "of", len(scenes))
    cv = {band: over_scenes(curves[:, b], rng) for b, band in enumerate(("red", "nir"))}
    med = np.stack([cv["red"]["median"], cv["nir"]["median"]])
    buf = buffer_m(med)
    boot_buf = [
        buffer_m(np.stack([cv["red"]["boot"][i], cv["nir"]["boot"][i]])) for i in range(N_BOOT)
    ]
    removed = pooled_removed(scenes, aoi)
    print(
        "distance curves (bin start m):",
        {band: {BIN_M * k: round(float(cv[band]["median"][k]), 4) for k in PICK} for band in cv},
    )
    print("buffer by criterion:", buf, "removed:", {b: round(v, 3) for b, v in removed.items()})
    return {
        "n_scenes": len(names),
        "curve": {
            b: {k: nanlist(cv[b][k]) for k in CURVE_KEYS} | {"n_scenes": cv[b]["n"].tolist()}
            for b in cv
        },
        "buffer_m": buf,
        "buffer_m_absolute_rule": buffer_m(med, absolute=True),
        "buffer_m_bootstrap_p2.5_p50_p97.5": nanlist(
            np.percentile([-1 if b is None else b for b in boot_buf], [2.5, 50, 97.5])
        ),
        "bootstrap_draws_without_buffer": sum(b is None for b in boot_buf),
        "share_clear_pixels_removed_by_buffer_m": removed,
    }


# --- part 2: direction -----------------------------------------------------------------------
def darkening(under: np.ndarray, rel: np.ndarray) -> float:
    v = rel[under & np.isfinite(rel)]
    return float(-np.median(v)) if len(v) >= MIN_PX_BIN else np.nan


def part2_scene(cfg, s, anom, aoi, buf) -> dict | None:
    m = s["m"]
    far = far_field(m, aoi, anom)
    cloud_share, clear_share = (s["cloud"] & aoi).sum() / aoi.sum(), (aoi & ~m).sum() / aoi.sum()
    if far is None or cloud_share < MIN_CLOUD or clear_share < MIN_CLEAR:
        return None
    rel, d = relative(anom["nir"], far), distance(m)
    res = {"cloud_share": cloud_share, "clear_share": clear_share}
    res |= {"dark": {}, "dark_buffer": {}, "toward": {}}
    for h in HEIGHTS:
        sh = shifted(cfg, s, h) & aoi & ~m
        res["dark"][h] = darkening(sh, rel)
        res["dark_buffer"][h] = darkening(sh & (d >= (buf or 0)), rel)
        res["toward"][h] = darkening(shifted(cfg, s, h, 180.0) & aoi & ~m, rel)
    best = max(HEIGHTS, key=lambda h: -np.inf if np.isnan(res["dark"][h]) else res["dark"][h])
    res["height"], res["dark_best"] = best, res["dark"][best]
    res["dark_best_buffer"], res["dark_toward_best"] = res["dark_buffer"][best], res["toward"][best]
    res["dark_present"] = res["dark"][PRESENT_HEIGHT]
    sh = shifted(cfg, s, PRESENT_HEIGHT)
    res["present_removes_share"] = float((sh & aoi & ~m).sum() / (aoi & ~m).sum())
    return res


def run_part2(cfg, scenes, aoi, anomalies, buf) -> tuple[dict, dict, dict]:
    """Darkening under the shifted masks per scene and height, both readings, the 1 000 m rule."""
    p2 = {k: part2_scene(cfg, s, anomalies[k], aoi, buf) for k, s in scenes.items()}
    p2 = {k: v for k, v in p2.items() if v is not None}
    if not p2:
        raise ValueError("part 2: no scene with enough cloud, clear pixels and a far field")
    heights = np.array([v["height"] for v in p2.values()])
    p10, p90 = (float(np.percentile(heights, q)) for q in (10, 90))
    best_dark = np.array([v["dark_best"] for v in p2.values()])
    best_dark_buf = np.array([v["dark_best_buffer"] for v in p2.values()])
    median_reading = float(np.nanmedian(best_dark_buf))
    strict_max = float(np.nanmax([x for v in p2.values() for x in v["dark_buffer"].values()]))
    kept = [h for h in HEIGHTS if p10 <= h <= p90]
    # away against toward at the same fixed height for all scenes (no choice of the height)
    away_toward = {}
    for h in HEIGHTS:
        diff = np.array([v["dark"][h] - v["toward"][h] for v in p2.values()])
        away_toward[h] = {
            "scenes_away_darker": int((diff > 0).sum()),
            "of": int(np.isfinite(diff).sum()),
            "median_difference": float(np.nanmedian(diff)),
        }

    def consequence(below: bool, kept_text: str = "projection kept") -> str:
        return "projection dropped, buffer replaces it" if below else kept_text

    present = np.array([v["dark_present"] for v in p2.values()])
    result = {
        "n_scenes": len(p2),
        "heights_per_scene": heights.tolist(),
        "height_counts": {h: int((heights == h).sum()) for h in HEIGHTS},
        "p10": p10,
        "p90": p90,
        "scenes_with_detected_shadow": int((best_dark > L_NIR).sum()),
        "darkening_own_height_median": float(np.nanmedian(best_dark)),
        "darkening_per_height_with_buffer_median": {
            h: float(np.nanmedian([v["dark_buffer"][h] for v in p2.values()])) for h in HEIGHTS
        },
        "scenes_above_limit_with_buffer": int(np.nansum(best_dark_buf > L_NIR)),
        "readings_of_the_criterion": {
            "limit": L_NIR,
            "median_over_scenes_of_own_height_darkening": {
                "value": median_reading,
                "below_limit": median_reading < L_NIR,
                "consequence": consequence(median_reading < L_NIR),
            },
            "every_scene_every_height": {
                "max": strict_max,
                "below_limit": strict_max < L_NIR,
                "consequence": consequence(
                    strict_max < L_NIR, f"projection kept for heights {kept} on top of the buffer"
                ),
            },
        },
        "away_against_toward_at_fixed_height": away_toward,
        "scenes": {k: {a: b for a, b in v.items() if a != "toward"} for k, v in p2.items()},
    }
    present_rule = {
        "median_darkening_under_1000m_shifted_mask": float(np.nanmedian(present)),
        "median_removed_share_of_clear": float(
            np.median([v["present_removes_share"] for v in p2.values()])
        ),
        "share_scenes_height_within_500m_of_1000": float(
            np.mean(np.abs(heights - PRESENT_HEIGHT) <= 500)
        ),
    }
    print("part 2 scenes:", len(p2), "heights:", result["height_counts"], "p10/p90:", p10, p90)
    print("readings:", result["readings_of_the_criterion"])
    return result, p2, present_rule


def direction_check(cfg, scenes, p2, anomalies, aoi) -> dict:
    """Illustration: the compact-cloud scene with the strongest darkening, shifted in eight
    directions at its own height. The scene and the height are chosen for the strongest
    darkening away from the sun, so this shows where the dark pixels are, not a test of the
    direction."""
    cand = {k: v for k, v in p2.items() if v["cloud_share"] <= COMPACT_CLOUD}
    if not cand:
        return {"scene": None}
    k = max(cand, key=lambda k: cand[k]["dark_best"])
    s, v = scenes[k], cand[k]
    rel = relative(anomalies[k]["nir"], far_field(s["m"], aoi, anomalies[k]))
    # offset 0 = away from the sun, 180 = toward it, clockwise
    compass = {
        off: darkening(shifted(cfg, s, v["height"], off) & aoi & ~s["m"], rel)
        for off in range(0, 360, 45)
    }
    out = {
        "scene": k,
        "sun_azimuth": s["az"],
        "sun_zenith": s["zen"],
        "height": v["height"],
        "cloud_share": v["cloud_share"],
        "darkening_by_offset_from_away_direction_deg": compass,
    }
    print("direction illustration:", out)
    assert compass[0] == max(compass.values()), "shadow is not darkest away from the sun"
    return out


def run_present_rule(cfg, scenes, aoi, anomalies, rng, present: dict) -> dict:
    """What the present rule (M plus the mask shifted by 1 000 m) removes and leaves behind."""
    curves = []
    for k, s in scenes.items():
        shadow = shifted(cfg, s, PRESENT_HEIGHT) if s["cloud"].any() else False
        c = scene_curve(s["m"] | shadow, aoi, anomalies[k])
        if c is not None and np.isfinite(c[:, :5]).any():
            curves.append(c)
    cv = {band: over_scenes(np.stack(curves)[:, b], rng) for b, band in enumerate(("red", "nir"))}
    print(
        "residual after the present rule, scenes:",
        len(curves),
        {band: {BIN_M * j: round(float(cv[band]["median"][j]), 4) for j in PICK} for band in cv},
    )
    return present | {
        "residual_scenes": len(curves),
        "residual_curve": {b: {k: nanlist(cv[b][k]) for k in CURVE_KEYS} for b in cv},
    }


# --- supplement: does the corridor of possible shadow help? --------------------------------
def shadow_masks(cfg, s, anom, aoi) -> dict | None:
    """Clear pixels, corridor, missed shadow by rule (d) and the same darkness test outside the
    corridor (None: too few reference pixels)."""
    clear = aoi & ~s["m"]
    zone = corridor(cfg, s)
    an = anom["nir"]
    outside = clear & ~zone & np.isfinite(an)
    if outside.sum() < MIN_PX_BIN:
        return None
    missed = sentinel2.shadow(at60(cfg), s["nir"], zone, anom["nir_median"], aoi) & clear
    false_alarm = outside & (an - np.median(an[outside]) <= -DROP_NIR)
    return {
        "clear": clear,
        "corridor": zone,
        "outside": outside,
        "missed": missed,
        "false_alarm": false_alarm,
    }


def supplement_scene(cfg, s, anom, aoi) -> dict | None:
    """Missed shadow, false alarms and the cost of rules (a) to (d) in one scene."""
    m = s["m"]
    n_clear = int((aoi & ~m).sum())
    if (s["cloud"] & aoi).sum() / aoi.sum() < MIN_CLOUD or n_clear / aoi.sum() < MIN_CLEAR:
        return None
    masks = shadow_masks(cfg, s, anom, aoi)
    if masks is None:
        return {"no_reference": True}
    clear, zone, outside = masks["clear"], masks["corridor"], masks["outside"]
    missed, false_alarm = masks["missed"], masks["false_alarm"]
    # darkness test of the same pixels if the corridor were not special: rate outside, inside
    chance = false_alarm.sum() / outside.sum() * (clear & zone & np.isfinite(anom["nir"])).sum()
    water = clear & (anom["nir_median"] < WATER_NIR)
    removed = {
        "a": np.zeros(m.shape, bool),
        "b": clear & zone,
        "c": clear & zone & (s["nir"] < DARK_NIR),
        "d": missed,
    }
    return {
        "n_clear": n_clear,
        "corridor_share_of_clear": float((clear & zone).sum() / n_clear),
        "missed_share": float(missed.sum() / n_clear),
        "false_alarm_share": float(false_alarm.sum() / n_clear),
        "n_missed": int(missed.sum()),
        "missed_by_chance_share": float(min(chance, missed.sum()) / n_clear),
        "water_share_of_clear": float(water.sum() / n_clear),
        "rules": {
            r: {
                "cost": float(x.sum() / n_clear),
                "n_removed": int(x.sum()),
                "n_missed_removed": int((x & missed).sum()),
                "n_water_removed": int((x & water).sum()),
            }
            for r, x in removed.items()
        },
    }


def rule_table(used: dict) -> dict:
    table = {}
    n_missed = max(sum(v["n_missed"] for v in used.values()), 1)
    for r in RULES:
        n_removed = sum(v["rules"][r]["n_removed"] for v in used.values())
        costs = [v["rules"][r]["cost"] for v in used.values()]
        table[r] = {
            "rule": RULES[r],
            "cost_median": float(np.median(costs)),
            "cost_max": float(np.max(costs)),
            "missed_removed_share": sum(v["rules"][r]["n_missed_removed"] for v in used.values())
            / n_missed,
            "water_share_of_removed": sum(v["rules"][r]["n_water_removed"] for v in used.values())
            / n_removed
            if n_removed
            else None,
        }
    return table


def run_supplement(cfg, scenes, anomalies, aoi) -> dict:
    sup = {k: supplement_scene(cfg, s, anomalies[k], aoi) for k, s in scenes.items()}
    candidates = {k: v for k, v in sup.items() if v is not None}
    used = {k: v for k, v in candidates.items() if "no_reference" not in v}
    if not used:
        raise ValueError("supplement: no scene with enough cloud, clear pixels and a reference")
    missed = np.array([v["missed_share"] for v in used.values()])
    false = np.array([v["false_alarm_share"] for v in used.values()])
    table = rule_table(used)
    passing = [
        r
        for r in ("c", "d", "b")
        if table[r]["missed_removed_share"] >= MIN_REMOVED and table[r]["cost_median"] <= MAX_COST
    ]
    if missed.max() < NEGLIGIBLE:
        outcome = (
            f"M alone stays: missed shadow below {NEGLIGIBLE:.1%} in every scene "
            f"(maximum {missed.max():.2%})"
        )
    elif passing:
        outcome = f"rule ({passing[0]}) {RULES[passing[0]]} replaces M alone (passing: {passing})"
    else:
        outcome = "no rule passes: M alone stays"
    n_clear = {k: v["n_clear"] for k, v in used.items()}
    res = {
        "n_candidate_scenes": len(candidates),
        "n_scenes_used": len(used),
        "n_without_reference": len(candidates) - len(used),
        "missed_share": {
            "median": float(np.median(missed)),
            "max": float(missed.max()),
            "scenes_above_0.5pct": int((missed >= NEGLIGIBLE).sum()),
            "known_shadow_scenes": {
                k: v["missed_share"] for k, v in used.items() if k in KNOWN_SHADOW_DAYS
            },
        },
        "missed_by_chance_share": {
            "median": float(np.median([v["missed_by_chance_share"] for v in used.values()])),
            "sum_over_sum_of_missed": float(
                sum(v["missed_by_chance_share"] * n_clear[k] for k, v in used.items())
                / max(sum(v["n_missed"] for v in used.values()), 1)
            ),
        },
        "corridor_share_of_clear": {
            "median": float(np.median([v["corridor_share_of_clear"] for v in used.values()])),
            "scenes_above_90pct": sum(v["corridor_share_of_clear"] > 0.9 for v in used.values()),
        },
        "false_alarm_share": {"median": float(np.median(false)), "max": float(false.max())},
        "water_share_of_clear_median": float(
            np.median([v["water_share_of_clear"] for v in used.values()])
        ),
        "rules": table,
        "passing_rules": passing,
        "outcome": outcome,
        "scenes": used,
    }
    print("supplement: scenes", len(used), "of", len(candidates), "missed", res["missed_share"])
    for r, t in table.items():
        print(" rule", r, t)
    print("supplement outcome:", outcome)
    return res


# --- output ----------------------------------------------------------------------------------
def main() -> None:
    warnings.filterwarnings("ignore", "All-NaN slice")  # pixels never clear in a year stay NaN
    cfg, out = _tree.setup(__file__, __doc__)
    days, aoi, scenes, years, gate, anomalies = load_scenes(cfg)
    data = check_data(cfg, days, scenes, aoi)
    rng = np.random.default_rng(0)
    part1 = run_part1(scenes, aoi, anomalies, rng)
    part2, p2, present = run_part2(cfg, scenes, aoi, anomalies, part1["buffer_m"])
    part2["direction_illustration"] = direction_check(cfg, scenes, p2, anomalies, aoi)
    present = run_present_rule(cfg, scenes, aoi, anomalies, rng, present)
    supplement = run_supplement(cfg, scenes, anomalies, aoi)
    counts = pd.Series([years[k] for k in scenes]).value_counts().sort_index()
    result = {
        "check": "s2_cloud_mask",
        "data": {
            "mosaics_2017_2023": len(days),
            "per_year": days.groupby("year").size().to_dict(),
            "left_out_by_coverage_gate": gate,
            "scenes_used": len(scenes),
            "scenes_used_per_year": counts.to_dict(),
            "items_per_mosaic": pd.Series([v["n_items"] for v in scenes.values()])
            .value_counts()
            .to_dict(),
            "pixel_m": RES,
            "grid_shape": list(aoi.shape),
            "aoi_pixels": int(aoi.sum()),
            "min_obs_per_year": MIN_OBS,
            "far_field_m": FAR_M,
            "min_far_pixels": MIN_FAR_PX,
            "min_pixels_per_bin": MIN_PX_BIN,
            "min_scenes_per_bin": MIN_SCENES_BIN,
            **data,
        },
        "limits": {"red": L_RED, "nir": L_NIR},
        "part1": part1,
        "part2": part2,
        "present_rule": present,
        "supplement": supplement,
    }
    _tree.write_result(out, result)


if __name__ == "__main__":
    main()
