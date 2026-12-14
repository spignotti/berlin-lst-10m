"""svf_radius: what search radius does the sky view factor need?

Data
    The combined 10 m surface model of the static stage (terrain plus the higher of the
    tallest building and the tallest vegetation pixel; building vintage used up to 2023,
    2022, with its vegetation and terrain vintages), built from raw/ with the stage's own
    functions on a fixed random sample (default_rng(0)) of 20 patch positions of 1.6 km
    whose tile lies wholly inside Berlin. Each tile is computed with a 400 m margin and only
    the inner tile is compared. The sky view factor is the pipeline's own
    (blst.static.svf.svf, 16 directions), called with radius 50, 100, 200 and 400 m.

Criterion (fixed before the run)
    The smallest radius among 50, 100 and 200 m whose sky view factor agrees with that of
    the doubled radius with a Pearson correlation of at least 0.99 and a median absolute
    difference of at most 0.02. Agreement is judged on all pixels of the 20 tiles pooled; the
    per-tile values are reported as spread. If no radius qualifies, 200 m is not enough.

Also reported: the result at the configured radius against the stored sky view layer on
the same tiles (same function and surface model, so they should agree closely).
Unit: the 10 m pixel.
"""

import sys
from pathlib import Path

import numpy as np
from odc.geo.geobox import GeoBox
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

from blst.static import buildings, svf, terrain, vegetation  # noqa: E402
from blst.static.vintage import pick  # noqa: E402

N_TILES, MARGIN_M = 20, 400
RADII_M = (50, 100, 200, 400)
MIN_R, MAX_MEDIAN_AD = 0.99, 0.02


def surface_model(cfg, vintage: int, gbox: GeoBox) -> np.ndarray:
    """Terrain plus the higher of building and vegetation top, as the static stage builds it."""
    v = cfg.static.vintages
    ground = terrain(cfg, pick(v["terrain"], vintage), gbox)
    top_b = buildings.layers(cfg, vintage, gbox)[2]
    top_v = vegetation.layers(cfg, pick(v["vegetation"], vintage), gbox)[1]
    return np.fmax(
        np.where(top_b > 0, ground + top_b, ground), np.where(top_v > 0, ground + top_v, ground)
    )


def svf_at(cfg, dsm: np.ndarray, radius_m: float) -> np.ndarray:
    """The pipeline's sky view factor with another search radius."""
    static = cfg.static.model_copy(update={"svf_radius_m": radius_m})
    return svf.svf(cfg.model_copy(update={"static": static}), dsm)


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    x, y = a[ok].astype(np.float64), b[ok].astype(np.float64)
    r = float(np.corrcoef(x, y)[0, 1])
    assert abs(r - pearsonr(x, y)[0]) < 1e-9  # second way
    return {"pearson": r, "median_abs_diff": float(np.median(np.abs(x - y))), "n": int(ok.sum())}


def pooled(tiles: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([t.ravel() for t in tiles])


def compare(small: list[np.ndarray], big: list[np.ndarray]) -> dict:
    per_tile = [agreement(a, b) for a, b in zip(small, big, strict=True)]
    r_t, m_t = [p["pearson"] for p in per_tile], [p["median_abs_diff"] for p in per_tile]
    whole = agreement(pooled(small), pooled(big))
    return {
        "pooled": whole,
        "per_tile_pearson": {"min": min(r_t), "median": np.median(r_t), "max": max(r_t)},
        "per_tile_median_abs_diff": {"min": min(m_t), "median": np.median(m_t), "max": max(m_t)},
        "tiles_meeting_criterion": sum(
            r >= MIN_R and m <= MAX_MEDIAN_AD for r, m in zip(r_t, m_t, strict=True)
        ),
        "meets_criterion": whole["pearson"] >= MIN_R and whole["median_abs_diff"] <= MAX_MEDIAN_AD,
    }


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    vintage = pick(cfg.static.vintages["buildings"], max(_tree.YEARS))
    margin = round(MARGIN_M / cfg.grid.fine_m)
    tiles = _tree.sample_tiles(cfg, N_TILES, margin)
    values = {r: [] for r in RADII_M}
    ref, margin_nan = [], []
    for row, col in tiles:
        dsm = surface_model(cfg, vintage, _tree.tile_geobox(cfg, row, col, MARGIN_M))
        margin_nan.append(float(np.isnan(dsm).mean()))
        for r in RADII_M:
            values[r].append(svf_at(cfg, dsm, r)[margin:-margin, margin:-margin])
        ref.append(_tree.static_tile(cfg, "svf", vintage, row, col))
        print(f"tile {row} {col} done", flush=True)

    out = {
        "vintage": vintage,
        "tiles": [list(t) for t in tiles],
        "tile_with_margin_nan_share": {"mean": np.mean(margin_nan), "max": np.max(margin_nan)},
        "svf_mean_by_radius": {r: float(np.nanmean(pooled(values[r]))) for r in RADII_M},
        "pairs": {f"{a}_vs_{2 * a}": compare(values[a], values[2 * a]) for a in RADII_M[:-1]},
    }
    used = cfg.static.svf_radius_m
    if used in values:
        mine, theirs = pooled(values[used]), pooled(ref)
        out[f"stored_vs_radius_{used:g}"] = agreement(mine, theirs) | {
            "max_abs_diff": float(np.nanmax(np.abs(mine - theirs)))
        }
    qualifying = [s for s in RADII_M[:-1] if out["pairs"][f"{s}_vs_{2 * s}"]["meets_criterion"]]
    out["decision_radius_m"] = qualifying[0] if qualifying else None
    _tree.write_result(out_dir, out)


if __name__ == "__main__":
    main()
