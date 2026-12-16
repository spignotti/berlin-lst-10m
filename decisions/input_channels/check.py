"""input_channels: which candidate input channels carry the same information as another one?

Question
    The channels in use came from a larger set; eight candidates were left out. Which of the
    candidates (and which pairs of the channels in use) are so strongly correlated that one of
    the two is redundant?

Data
    Overpasses 2017 to 2023 of overpasses.parquet, in time order. Unit: the overpass (its
    Sentinel-2 image, Landsat target and weather). Channels in use: the pipeline's 22
    (blst.channels), spectral and shadow channels composed as the model reads them
    (blst.inputs.compose), static channels from the static stage at the building vintage
    used up to 2023 (2022) with its vegetation and imperviousness vintages. Candidates:
      building_height_std, building_height_max   from raw LoD2 of that vintage, on the same
                                                 area-exact overlaps as the pipeline
                                                 (blst.static.buildings.cells)
      vegetation_height_max                      blst.static.vegetation.layers (highest pixel)
      ndwi_mcfeeters                             (B03 - B08) / (B03 + B08), the index MNDWI
                                                 replaced (supplement below)
      ssrd_72h_mean, vpd, precip_72h, tp_0_24h,  from raw ERA5-Land with the pipeline's own
      tp_24_48h, tp_48_72h                       weather (blst.weather.at, Berlin mean), the
                                                 precipitation window varied; radiation
                                                 mean and VPD as in decisions/weather_scalars

Method (fixed before looking at any correlation)
    Image channels (spectral, static, shadow): the 20 tiles of 1.6 km of decisions/svf_radius.
      static x static   pooled over the 10 m pixels of the tiles, once.
      all other pairs   per overpass on the 10 m pixels where all image channels are finite
                        ("clear"), then the median over every 10th overpass of the time-ordered
                        list (overpasses with fewer than 5 000 such pixels are skipped).
    Weather channels: one value per overpass, all overpasses. Pearson is the criterion;
    Spearman is reported next to it. Weather is not correlated with image channels.

Criterion (README, fixed before the run)
    Of two channels with |Pearson r| >= 0.95 only one is kept: the mean before the maximum or
    the spread, the value at the overpass before the antecedent mean, the sum before its parts.
    Pairs above the threshold among the channels in use are reported too; measured Sentinel-2
    bands are kept as measured, whether a derived channel of such a pair stays is decided with
    the author.

Supplement: MNDWI (B03 - B11) / (B03 + B11), as the pipeline computes it, against every
image channel in use and against the McFeeters index, same overpasses and clear pixels; it
replaces the McFeeters index if |median Pearson| < 0.95 with every other channel in use.
"""

import sys
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

from blst import inputs, weather  # noqa: E402
from blst.channels import CHANNELS  # noqa: E402
from blst.sources import geoportal  # noqa: E402
from blst.static import buildings, vegetation  # noqa: E402
from blst.static.vintage import pick  # noqa: E402

THRESHOLD = 0.95
N_TILES, MARGIN_PX = 20, 40  # as decisions/svf_radius
EVERY_NTH, MIN_CLEAR_PX = 10, 5000

GROUPS = {
    g: [c.name for c in CHANNELS if c.group == g] for g in ("spectral", "structure", "shadow")
}
SPECTRAL, STATIC, SHADOW = GROUPS["spectral"], GROUPS["structure"], GROUPS["shadow"]
WEATHER = [c.name for c in CHANNELS if c.group == "weather"]
STATIC_CAND = ["building_height_std", "building_height_max", "vegetation_height_max"]
INDEX_CAND = ["ndwi_mcfeeters"]
WEATHER_CAND = ["ssrd_72h_mean", "vpd", "precip_72h", "tp_0_24h", "tp_24_48h", "tp_48_72h"]
IMAGE = [*SPECTRAL, *INDEX_CAND, *STATIC, *STATIC_CAND, *SHADOW]
WEATHER_ALL = [*WEATHER, *WEATHER_CAND]
CANDIDATES = [
    *STATIC_CAND,
    *(c for c in WEATHER_CAND if c != "precip_72h"),
]  # 72 h sum: partner of its parts
# README: the channel each candidate is judged against (vpd has no rule: reported, not ruled)
RULE_PARTNER = {
    "building_height_std": "building_height",
    "building_height_max": "building_height",
    "vegetation_height_max": "vegetation_height",
    "ssrd_72h_mean": "ssrd",
    "tp_0_24h": "precip_72h",
    "tp_24_48h": "precip_72h",
    "tp_48_72h": "precip_72h",
}


def clean(a: np.ndarray) -> list:
    """Matrix to nested lists, NaN as null, 4 decimals."""
    return np.where(np.isnan(a), None, np.round(a, 4)).tolist()


def pearson_by_hand(x: np.ndarray, y: np.ndarray) -> float:
    dx, dy = x - x.mean(), y - y.mean()
    return float((dx * dy).sum() / np.sqrt((dx**2).sum() * (dy**2).sum()))


# ── static channels and candidates on the tiles ──────────────────────────


def building_candidates(cfg, vintage: int, tiles) -> dict[str, list[np.ndarray]]:
    """Area-weighted mean, cover, spread and maximum of building height per 10 m pixel.

    Spread: sqrt(sum a h^2 / sum a - mean^2) over the buildings overlapping the pixel, 0 with
    fewer than two; maximum: highest overlapping building; 0 where there is no building.
    """
    units = gpd.read_parquet(geoportal.buildings(cfg, vintage))
    geoms, heights = units.geometry.values, units["height"].to_numpy("float64")
    out = {k: [] for k in ("mean", "cover", "std", "max")}
    for row, col in tiles:
        gbox = _tree.tile_geobox(cfg, row, col)
        unit, r, c, area = buildings.cells(geoms, gbox)
        h = heights[unit]
        acc = {k: np.zeros(gbox.shape) for k in ("a", "ah", "ah2", "n", "max")}
        for k, v in (("a", area), ("ah", area * h), ("ah2", area * h * h), ("n", 1.0)):
            np.add.at(acc[k], (r, c), v)
        np.maximum.at(acc["max"], (r, c), h)
        a = np.maximum(acc["a"], 1e-12)
        mean = np.where(acc["a"] > 0, acc["ah"] / a, 0.0)
        var = np.clip(acc["ah2"] / a - mean**2, 0, None)
        out["mean"].append(mean)
        out["cover"].append(np.clip(acc["a"] / gbox.resolution.x**2, 0, 1))
        out["std"].append(np.where(acc["n"] > 1, np.sqrt(var), 0.0))
        out["max"].append(acc["max"])
    return out


def static_block(cfg, tiles) -> tuple[dict, dict]:
    """Static channels in use (stored layers) and the candidates, on the tiles."""
    v = cfg.static.vintages
    vintage = pick(v["buildings"], 2022)
    use = {layer: pick(v[inputs.SOURCE[layer]], vintage) for layer in STATIC}
    out = {
        layer: np.stack([_tree.static_tile(cfg, layer, use[layer], r, c) for r, c in tiles])
        for layer in STATIC
    }
    b = building_candidates(cfg, vintage, tiles)
    veg = [
        vegetation.layers(cfg, use["vegetation_height"], _tree.tile_geobox(cfg, r, c))
        for r, c in tiles
    ]
    gap = np.isnan(out["building_height"])  # a source gap stays NaN, as in the stored layer
    for name, k in (("building_height_std", "std"), ("building_height_max", "max")):
        out[name] = np.where(gap, np.nan, np.stack(b[k])).astype(np.float32)
    out["vegetation_height_max"] = np.stack([x[1] for x in veg]).astype(np.float32)
    d_mean = np.abs(np.stack(b["mean"]) - out["building_height"])
    d_cov = np.abs(np.stack(b["cover"]) - out["building_cover"])
    d_veg = np.abs(np.stack([x[0] for x in veg]) - out["vegetation_height"])
    check = {
        "vintages": use,
        "buildings_max_abs_diff_mean_m": float(np.nanmax(d_mean)),
        "buildings_max_abs_diff_cover": float(np.nanmax(d_cov)),
        "buildings_share_pixels_mean_within_1e-3_m": float(np.nanmean(d_mean < 1e-3)),
        "vegetation_max_abs_diff_mean_m": float(np.nanmax(d_veg)),
        "vegetation_max_below_mean_pixels": int(
            (out["vegetation_height_max"] < out["vegetation_height"] - 1e-4).sum()
        ),
        "stored_nan_pixels": {k: int(np.isnan(out[k]).sum()) for k in STATIC},
    }
    print("recomputed vs stored static layers:", check, flush=True)
    return out, check


# ── image correlations ───────────────────────────────────────────────────


def corr_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df.corr().to_numpy(), df.rank().corr().to_numpy()  # Pearson, Spearman (ties averaged)


def static_corr(static: dict) -> dict:
    """Pooled and per-tile correlation of the static channels on the pixels where all are finite."""
    names = [*STATIC, *STATIC_CAND]
    arr = np.stack([static[n] for n in names], -1)  # tiles, y, x, channel
    ok = np.isfinite(arr).all(-1)
    pooled = pd.DataFrame(arr[ok].astype(np.float64), columns=names)
    p, s = corr_matrices(pooled)
    per_tile = np.stack(
        [
            pd.DataFrame(arr[t][ok[t]].astype(np.float64), columns=names).corr().to_numpy()
            for t in range(len(arr))
        ]
    )
    a, b = names.index("building_height"), names.index("building_height_max")  # second way
    assert abs(p[a, b] - pearsonr(pooled.iloc[:, a], pooled.iloc[:, b])[0]) < 1e-9
    assert abs(s[a, b] - spearmanr(pooled.iloc[:, a], pooled.iloc[:, b])[0]) < 1e-9
    return {
        "names": names,
        "pearson": p,
        "spearman": s,
        "n_pixels": int(ok.sum()),
        "tile_min": np.nanmin(per_tile, 0),
        "tile_max": np.nanmax(per_tile, 0),
    }


def clear_pixels(cfg, overpass: str, tiles, static: dict) -> np.ndarray:
    """Rows = pixels where all image channels are finite, columns = IMAGE."""
    names = [*SPECTRAL, *SHADOW]
    windows = [
        inputs.compose(cfg, overpass, r, c, cfg.patches.cells, names).channels for r, c in tiles
    ]
    img = {n: np.stack([w[k] for w in windows]) for k, n in enumerate(names)}
    with np.errstate(invalid="ignore", divide="ignore"):
        b03, b08 = img["B03"], img["B08"]
        img["ndwi_mcfeeters"] = np.where(b03 + b08 != 0, (b03 - b08) / (b03 + b08), np.nan)
    img |= {n: static[n] for n in [*STATIC, *STATIC_CAND]}
    arr = np.stack([img[n] for n in IMAGE], -1).reshape(-1, len(IMAGE))
    return arr[np.isfinite(arr).all(1)].astype(np.float64)


def overpass_corr(overpass: str, arr: np.ndarray) -> dict | None:
    """Correlation matrix of the image channels on the clear pixels of one overpass."""
    if len(arr) < MIN_CLEAR_PX:
        print(f"{overpass}: {len(arr)} clear pixels, skipped", flush=True)
        return None
    df = pd.DataFrame(arr, columns=IMAGE)
    p, s = corr_matrices(df)
    hand = pearson_by_hand(df.ndvi.to_numpy(), df.B08.to_numpy())
    assert abs(hand - p[IMAGE.index("ndvi"), IMAGE.index("B08")]) < 1e-9
    print(f"{overpass}: {len(arr)} clear pixels; r(ndvi, B08) = {hand:.4f}", flush=True)
    return {"overpass": overpass, "n": len(arr), "pearson": p, "spearman": s}


def supplement_mndwi(clear: dict[str, np.ndarray]) -> dict:
    """MNDWI against every image channel in use and against the McFeeters index."""
    in_use = [
        c for c in IMAGE if c not in STATIC_CAND and c != "mndwi"
    ]  # McFeeters kept as reference
    rest = [c for c in in_use if c != "ndwi_mcfeeters"]
    per = []
    for overpass, arr in clear.items():
        if len(arr) < MIN_CLEAR_PX:
            continue
        df = pd.DataFrame(arr, columns=IMAGE)[["mndwi", *in_use]]
        hand = pearson_by_hand(df.mndwi.to_numpy(), df.ndwi_mcfeeters.to_numpy())
        p, s = df.corr()["mndwi"], df.rank().corr()["mndwi"]
        assert abs(hand - p["ndwi_mcfeeters"]) < 1e-9
        per.append({"overpass": overpass, "n": len(df), "pearson": p, "spearman": s})
    table = {
        c: {
            k: {
                "median": float(np.median(v)),
                "min": float(v.min()),
                "max": float(v.max()),
            }
            for k in ("pearson", "spearman")
            for v in [np.array([r[k][c] for r in per])]
        }
        for c in in_use
    }
    worst = max(rest, key=lambda c: abs(table[c]["pearson"]["median"]))
    return {
        "index": "(B03 - B11) / (B03 + B11)",
        "overpasses_used": [r["overpass"] for r in per],
        "against_channels_in_use": {c: table[c] for c in rest},
        "against_ndwi_mcfeeters": table["ndwi_mcfeeters"],
        "largest_without_mcfeeters": {
            "channel": worst,
            "pearson_median": table[worst]["pearson"]["median"],
        },
        "criterion": f"replaces McFeeters if |median Pearson| < {THRESHOLD} with all others",
        "replaces_mcfeeters": bool(abs(table[worst]["pearson"]["median"]) < THRESHOLD),
    }


def image_part(cfg, table: pd.DataFrame, tiles) -> tuple[dict, dict]:
    static, check = static_block(cfg, tiles)
    st = static_corr(static)
    sample = table.overpass.iloc[::EVERY_NTH]
    clear = {op: clear_pixels(cfg, op, tiles, static) for op in sample}
    per = [r for op, arr in clear.items() if (r := overpass_corr(op, arr))]
    stack_p, stack_s = (np.stack([r[k] for r in per]) for k in ("pearson", "spearman"))
    image = {
        "pearson": np.nanmedian(stack_p, 0),
        "spearman": np.nanmedian(stack_s, 0),
        "scene_min": np.nanmin(stack_p, 0),
        "scene_max": np.nanmax(stack_p, 0),
    }
    ix = np.ix_(*[[IMAGE.index(c) for c in st["names"]]] * 2)
    for key, src in (
        ("pearson", "pearson"),
        ("spearman", "spearman"),
        ("scene_min", "tile_min"),
        ("scene_max", "tile_max"),
    ):
        image[key][ix] = st[src]
    meta = {
        "overpass_sample": list(sample),
        "overpasses_used": [r["overpass"] for r in per],
        "clear_pixels_per_overpass": {r["overpass"]: r["n"] for r in per},
        "static_pixels_pooled": st["n_pixels"],
        "recomputed_vs_stored": check,
        "supplement_mndwi": supplement_mndwi(clear),
    }
    return image, meta


# ── weather ──────────────────────────────────────────────────────────────


def weather_part(cfg, table: pd.DataFrame) -> dict:
    """The channels in use and the weather candidates, one value per overpass."""
    months, rows = {}, []
    for when in table.datetime_utc:
        p = {h: _tree.weather_at(cfg, when, months, h)["precip_48h"] for h in (24, 48, 72)}
        rows.append(
            weather.at(cfg, when, months)
            | {
                "ssrd_72h_mean": _tree.radiation_mean(cfg, when, months, 72),
                "vpd": _tree.vapour_pressure_deficit(cfg, when),
                "precip_72h": p[72],
                "tp_0_24h": p[24],
                "tp_24_48h": p[48] - p[24],
                "tp_48_72h": p[72] - p[48],
            }
        )
    days = pd.DataFrame(rows)[WEATHER_ALL]
    stage = pd.read_parquet(cfg.paths.weather).set_index("overpass").loc[table.overpass, WEATHER]
    vs_stage = {c: float(np.abs(days[c].to_numpy() - stage[c].to_numpy()).max()) for c in WEATHER}
    p, s = days.corr().to_numpy(), spearmanr(days).statistic
    a, b = WEATHER_ALL.index("precip_72h"), WEATHER_ALL.index("tp_0_24h")  # second way
    assert abs(p[a, b] - pearsonr(days.iloc[:, a], days.iloc[:, b])[0]) < 1e-9
    return {
        "names": WEATHER_ALL,
        "n_overpasses": len(days),
        "pearson": p,
        "spearman": s,
        "vs_stage": vs_stage,
    }


# ── criterion ────────────────────────────────────────────────────────────


def pairs_above(image: dict, wx: dict) -> list[dict]:
    out = []
    for kind, names, m in (("image", IMAGE, image), ("weather", WEATHER_ALL, wx)):
        for a, b in combinations(range(len(names)), 2):
            r, rho = m["pearson"][a, b], m["spearman"][a, b]
            if abs(r) >= THRESHOLD or abs(rho) >= THRESHOLD:
                pair = (names[a], names[b])
                out.append(
                    {
                        "kind": kind,
                        "a": pair[0],
                        "b": pair[1],
                        "pearson": round(float(r), 4),
                        "spearman": round(float(rho), 4),
                        "above_pearson_threshold": bool(abs(r) >= THRESHOLD),
                        "candidate": any(c in pair for c in [*CANDIDATES, *INDEX_CAND]),
                        "provisional_shadow": any(c in SHADOW for c in pair),
                    }
                    | (
                        {
                            "scene_min": round(float(m["scene_min"][a, b]), 4),
                            "scene_max": round(float(m["scene_max"][a, b]), 4),
                        }
                        if kind == "image"
                        else {}
                    )
                )
    return out


def verdicts(image: dict, wx: dict) -> dict:
    out = {}
    for c in CANDIDATES:
        partner = RULE_PARTNER.get(c)
        if partner is None:
            out[c] = "no rule in the criterion, pairs reported only"
            continue
        names, m = (WEATHER_ALL, wx) if c in WEATHER_ALL else (IMAGE, image)
        r = float(m["pearson"][names.index(c), names.index(partner)])
        verdict = (
            "redundant, stays removed"
            if abs(r) >= THRESHOLD
            else "below 0.95: correlation does not show it redundant"
        )
        out[c] = f"r = {r:.4f} with {partner}: {verdict}"
    return out


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    table = _tree.overpasses(cfg)
    tiles = _tree.sample_tiles(cfg, N_TILES, MARGIN_PX)
    image, meta = image_part(cfg, table, tiles)
    wx = weather_part(cfg, table)
    out = {
        "criterion": f"|Pearson r| >= {THRESHOLD}",
        "threshold": THRESHOLD,
        "tiles": [list(t) for t in tiles],
        "n_overpasses": wx["n_overpasses"],
        **meta,
        "weather_vs_stage_max_abs_diff": wx["vs_stage"],
        "image_channels": {"names": IMAGE, **{k: clean(v) for k, v in image.items()}},
        "weather_channels": {
            "names": WEATHER_ALL,
            "pearson": clean(wx["pearson"]),
            "spearman": clean(wx["spearman"]),
        },
        "pairs_at_or_above_threshold": pairs_above(image, wx),
        "candidate_verdicts": verdicts(image, wx),
    }
    _tree.write_result(out_dir, out)


if __name__ == "__main__":
    main()
