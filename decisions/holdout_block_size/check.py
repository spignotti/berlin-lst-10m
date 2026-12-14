"""holdout_block_size: over what distance are neighbouring 100 m cells of one overpass alike?

Question
    Over what distance are neighbouring 100 m cells of one overpass still alike, compared
    with the 4.8 km blocks (3 x 3 patches of 1.6 km) that the spatial holdout keeps out of
    training without a buffer?

Data
    The 100 m Landsat target of the Landsat stage (landsat/<overpass>.tif: the pipeline's
    mask, buffer and area mean, both frames of an overpass merged, cells inside Berlin) of
    the overpasses 2017 to 2023 in overpasses.parquet. Unit: the overpass day. Days with
    fewer than 20 000 valid cells are left out.

Quantities per day
    learning     a valid cell minus the mean of the valid cells of its 1 km block (blocks
                 with at least 50 valid cells)
    temperature  the temperature minus the day's mean over the valid cells

Method
    Empirical semivariogram per day over all cell pairs (exact, by FFT), gamma(h) = mean of
    (z_i - z_j)^2 / 2, in 100 m bins: bin k holds the lattice offsets of length k to k + 1
    cells, up to 10 km (bin 0 stays empty: the closest cells are 100 m apart). The sill is
    the variance of the quantity over the day's cells. The range of a day is the lower edge
    of the first bin from which gamma stays at or above 95 % of the sill for that bin and the
    following 500 m; if that never happens within 10 km the day has no range within 10 km.
    Reported: the median range over days with a 95 % interval (bootstrap over days, no range
    counts as above 10 km), the share of days without a range, the share of days with a
    range of at most 1 600 m, the day with the longest range, and the median curve.

Reasoning fixed before the run
    The model gets the 1 km block mean of every block as an input, in the holdout as in the
    application, so what must not leak from training cells into held-out cells is the
    learning quantity. Its range decides. The range of the temperature is reported as the
    conservative reading and decides nothing.

Criterion, on the median range of the learning quantity
    at most 1 600 m          blocks of 4.8 km without a buffer stay
    above 1 600, below 2 400 a buffer of one patch (1 600 m) around every held-out block
    2 400 m or more          larger blocks or a named limit; the author decides

Checks on the script itself (run every time, reported in result.json)
    synthetic   Gaussian-smoothed white noise and white noise on the cells of a real day:
                the range of the field and of its block residual against the range the same
                rule gives on their expected curves
    hand check  cells, variance and the first three bins of one day a second way (all pairs
                by shifted arrays)
"""

import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _tree  # noqa: E402

MIN_CELLS_DAY, MIN_CELLS_BLOCK = 20_000, 50
N_BINS, BIN_M = 100, 100  # bins up to 10 km
SILL_SHARE, STAY_BINS = 0.95, 5  # the bin itself and the following 500 m
PATCH_M, BUFFER_LIMIT_M = 1600, 2400
BOOT, SEED = 2000, 0
NO_RANGE = 1e9  # a day without a range counts as "above 10 km" in medians
QUANTITIES = ("learning", "temperature")

# lattice offsets (dy, dx) in cells, grouped by bin: bin k holds k <= |offset| < k + 1 cells
_a = np.arange(-N_BINS + 1, N_BINS)
DY, DX = (g.ravel() for g in np.meshgrid(_a, _a, indexing="ij"))
_r = np.sqrt(DY**2 + DX**2)
OFFSETS = {
    k: (DY[(_r >= k) & (_r < k + 1)], DX[(_r >= k) & (_r < k + 1)]) for k in range(1, N_BINS)
}


# ── data ────────────────────────────────────────────────────────────────


def quantities(cfg, lst: np.ndarray) -> dict:
    """The two fields of a day, NaN outside the valid cells."""
    valid = np.isfinite(lst)
    plain = lst - lst[valid].mean() if valid.any() else lst
    return {
        "learning": _tree.block_residual(cfg, lst, MIN_CELLS_BLOCK).astype(np.float64),
        "temperature": plain.astype(np.float64),
        "n_cells": int(valid.sum()),
    }


def read_day(cfg, overpass: str) -> np.ndarray:
    with rasterio.open(cfg.paths.landsat(overpass)) as src:
        return src.read(1)


# ── semivariogram ───────────────────────────────────────────────────────


def semivariogram(z: np.ndarray) -> np.ndarray:
    """Semivariance per 100 m bin over all pairs of finite cells (NaN for an empty bin).

    Sum over pairs at offset h of (z_i - z_j)^2 = C(m z^2, m) + C(m, m z^2) - 2 C(z, z), with
    C(a, b)(h) = sum_i a_i b_(i+h) and m the mask, computed by FFT on a grid padded so that
    offsets up to 10 km do not wrap (Marcotte 1996).
    """
    m = np.isfinite(z).astype(np.float64)
    z0 = np.where(m > 0, z, 0.0)
    shape = (z.shape[0] + N_BINS, z.shape[1] + N_BINS)

    def corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(np.conj(np.fft.rfft2(a, shape)) * np.fft.rfft2(b, shape), shape)

    pairs = corr(m, m)
    squares = corr(m * z0**2, m) + corr(m, m * z0**2) - 2 * corr(z0, z0)
    gamma = np.full(N_BINS, np.nan)
    for k, (dy, dx) in OFFSETS.items():
        idx = (dy % shape[0], dx % shape[1])
        n = np.rint(pairs[idx]).sum()
        gamma[k] = squares[idx].sum() / n / 2 if n else np.nan
    return gamma


def range_m(ratio: np.ndarray) -> int | None:
    """Lower edge (m) of the first bin from which gamma/sill stays >= 95 % for that bin and the
    following 500 m; None if that never happens within 10 km. A NaN bin never qualifies."""
    for k in range(1, N_BINS - STAY_BINS):
        if np.all(ratio[k : k + STAY_BINS + 1] >= SILL_SHARE):
            return BIN_M * k
    return None


def last_dip_m(ratio: np.ndarray) -> int | None:
    """Diagnostic only: lower edge of the bin after the last bin below 95 % of the sill within
    10 km (None if the last bin is below it)."""
    below = np.nonzero(ratio[1:] < SILL_SHARE)[0] + 1
    k = int(below.max()) + 1 if len(below) else 1
    return BIN_M * k if k < N_BINS else None


def day_curves(fields: dict) -> dict:
    """Share of the sill per bin, the range and the sill of each quantity of one day."""
    out = {}
    for q in QUANTITIES:
        z = fields[q]
        sill = float(np.nanvar(z))
        ratio = semivariogram(z) / sill
        out[q] = {
            "ratio": ratio,
            "range_m": range_m(ratio),
            "last_dip_m": last_dip_m(ratio),
            "n_cells": int(np.isfinite(z).sum()),
            "sill": sill,
        }
    return out


# ── statistics ──────────────────────────────────────────────────────────


def range_summary(days: list[str], ranges: list) -> dict:
    """Median range with a 95 % bootstrap interval over days (no range = above 10 km), the
    shares of days without a range and with a range of at most 1 600 m, the longest day."""
    r = np.array([NO_RANGE if x is None else x for x in ranges], dtype=float)
    boot = np.median(r[np.random.default_rng(SEED).integers(0, len(r), (BOOT, len(r)))], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5], method="nearest")

    def show(x: float) -> float | None:
        return None if x >= NO_RANGE else float(x)

    finite = r[r < NO_RANGE]
    longest = int(np.argmax(r))
    return {
        "median_range_m": show(np.median(r)),
        "ci95_lo_m": show(lo),
        "ci95_hi_m": show(hi),
        "share_days_without_range": float((r >= NO_RANGE).mean()),
        "share_days_range_at_most_1600m": float((r <= PATCH_M).mean()),
        "median_range_m_of_days_with_a_range": float(np.median(finite)) if len(finite) else None,
        "q10_m": show(np.percentile(r, 10, method="nearest")),
        "q90_m": show(np.percentile(r, 90, method="nearest")),
        "longest": {"day": days[longest], "range_m": show(r[longest])},
    }


def decide(median: float | None) -> str:
    """The criterion on the median range of the learning quantity."""
    if median is not None and median <= PATCH_M:
        return "blocks of 4.8 km without a buffer stay"
    if median is not None and median < BUFFER_LIMIT_M:
        return "buffer of one patch (1 600 m) around every held-out block"
    return "larger blocks or a named limit; the author decides"


# ── checks on the script ────────────────────────────────────────────────


def expected_ratio(sigma: float, block: int) -> dict[str, np.ndarray]:
    """Expected share of the sill per bin, on a full lattice, of white noise smoothed with a
    Gaussian of sigma cells (covariance c(h) = exp(-h^2 / (4 sigma^2)); sigma 0: white noise)
    and of its block residual r_i = z_i - mean of the block x block cells of i's block.

    With g(v) = mean over the cells l of block 0 of c(v - l) and D(b) = mean of g over the
    cells of block b: Var(r_i) = 1 - 2 g(i) + D(0) and, for j = i + h in block b,
    Cov(r_i, r_j) = c(h) - g(i - block b) - g(j) + D(b). Averaged over the positions i in a
    block and the offsets h of a bin; the sill is the mean of Var(r_i).
    """
    o = N_BINS + 3 * block
    u = np.arange(-o, o + 1)
    uy, ux = np.meshgrid(u, u, indexing="ij")
    c = np.exp(-(uy**2 + ux**2) / (4 * sigma**2)) if sigma else ((uy == 0) & (ux == 0)) * 1.0
    n, g0 = len(u) - block + 1, o - block + 1  # g holds v = -g0 .. o
    g = (
        sum(
            c[block - 1 - a : block - 1 - a + n, block - 1 - b : block - 1 - b + n]
            for a in range(block)
            for b in range(block)
        )
        / block**2
    )
    b_min = -(N_BINS // block) - 2
    cells = np.arange(b_min, -b_min + 1)[:, None] * block + np.arange(block)[None] + g0
    d = g[cells[:, :, None, None], cells[None, None]].mean(axis=(1, 3))  # D(b) at b - b_min
    d0 = d[-b_min, -b_min]
    py, px = (a.ravel()[:, None] for a in np.meshgrid(*[np.arange(block)] * 2, indexing="ij"))
    var_i = 1 - 2 * g[py + g0, px + g0] + d0
    sill = var_i.mean()
    field, resid = np.full(N_BINS, np.nan), np.full(N_BINS, np.nan)
    for k, (dy, dx) in OFFSETS.items():
        jy, jx = py + dy, px + dx
        by, bx = jy // block, jx // block
        qy, qx = jy - block * by, jx - block * bx
        ch = c[dy + o, dx + o]
        cov = ch - g[py - block * by + g0, px - block * bx + g0] - g[jy + g0, jx + g0]
        cov = cov + d[by - b_min, bx - b_min]
        var_j = 1 - 2 * g[qy + g0, qx + g0] + d0
        field[k] = np.mean(1 - ch)
        resid[k] = np.mean(var_i + var_j - 2 * cov) / 2 / sill
    return {"field": field, "residual": resid}


def synthetic_test(cfg, mask: np.ndarray) -> dict:
    """Smoothed white noise on a real day's cells, 8 draws each: the range found for the field
    and for its block residual, and the range the same rule gives on the expected curves."""
    rng, out = np.random.default_rng(SEED + 1), {}
    block = cfg.grid.block_m // cfg.grid.cell_m
    for name, sigma in (
        ("white_noise", 0),
        ("correlated_sigma_5_cells", 5),
        ("correlated_sigma_10_cells", 10),
    ):
        found = {"field": [], "residual": []}
        for _ in range(8):
            f = rng.standard_normal(mask.shape)
            f = gaussian_filter(f, sigma, mode="wrap") if sigma else f
            fields = quantities(cfg, np.where(mask, f, np.nan).astype(np.float32))
            curves = day_curves(fields)
            found["field"].append(curves["temperature"]["range_m"])
            found["residual"].append(curves["learning"]["range_m"])
        expected = expected_ratio(sigma, block)
        out[name] = {
            "covariance_sigma_m": BIN_M * sigma * np.sqrt(2),
            "expected_range_m": range_m(expected["field"]),
            "ranges_of_the_field_m": found["field"],
            "expected_range_of_its_block_residual_m": range_m(expected["residual"]),
            "ranges_of_its_block_residual_m": found["residual"],
        }
    return out


def hand_check(fields: dict, curves: dict) -> dict:
    """Cells, variance and bins 1 to 3 a second way: variance as E[z^2] - E[z]^2 over the cell
    list, bins as the exact mean over all pairs by shifted arrays."""
    out = {}
    for q in QUANTITIES:
        z = fields[q]
        h, w = z.shape
        cells = z[np.isfinite(z)]
        variance = float((cells**2).mean() - cells.mean() ** 2)
        res = {"n_cells": len(cells), "n_cells_in_script": curves[q]["n_cells"]}
        res |= {"variance": variance, "variance_in_script": curves[q]["sill"], "bins": {}}
        for k in (1, 2, 3):
            d2, n = 0.0, 0
            for dy, dx in zip(*OFFSETS[k], strict=True):
                a = z[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
                b = z[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)]
                both = np.isfinite(a) & np.isfinite(b)
                d2, n = d2 + ((a[both] - b[both]) ** 2).sum(), n + int(both.sum())
            res["bins"][BIN_M * k] = {
                "share_of_sill_shifted_arrays": d2 / n / 2 / variance,
                "share_of_sill_in_script": float(curves[q]["ratio"][k]),
                "n_pairs": n,
            }
        out[q] = res
    return out


# ── output ──────────────────────────────────────────────────────────────


def curve_stats(curves: dict) -> dict:
    lags = np.arange(N_BINS) * BIN_M
    big = (lags >= 8000) & (lags < 10_000)
    out = {}
    for q in QUANTITIES:
        c = np.array(curves[q])
        median = np.nanmedian(c, axis=0)
        out[q] = {
            "median": median,
            "p10": np.nanpercentile(c, 10, axis=0),
            "p90": np.nanpercentile(c, 90, axis=0),
            "median_share_of_sill_8_to_10_km": float(np.nanmean(median[big])),
            "highest_median_share_of_sill": float(np.nanmax(median)),
            "at_lag_m": int(lags[np.nanargmax(median)]),
        }
    return out


def listed(a: np.ndarray) -> list:
    return [None if np.isnan(x) else float(x) for x in a]


def main() -> None:
    cfg, out_dir = _tree.setup(__file__, __doc__)
    days = _tree.overpasses(cfg)
    recs = []
    for op in days.itertuples():
        fields = quantities(cfg, read_day(cfg, op.overpass))
        rec = {"day": op.overpass, "year": op.year, "n_frames": len(op.landsat_items)}
        rec["n_cells"] = fields["n_cells"]
        if rec["n_cells"] >= MIN_CELLS_DAY:
            rec["curves"] = day_curves(fields)
        print(f"{op.overpass}: {rec['n_cells']} cells", flush=True)
        recs.append(rec)
    used = [r for r in recs if "curves" in r]
    if not used:
        raise ValueError(f"no overpass has {MIN_CELLS_DAY} valid cells")
    names = [r["day"] for r in used]
    summary = {
        q: range_summary(names, [r["curves"][q]["range_m"] for r in used]) for q in QUANTITIES
    }
    diag = {
        q: range_summary(names, [r["curves"][q]["last_dip_m"] for r in used]) for q in QUANTITIES
    }
    stats = curve_stats({q: [r["curves"][q]["ratio"] for r in used] for q in QUANTITIES})
    first = quantities(cfg, read_day(cfg, used[0]["day"]))
    out = {
        "bins_lower_edge_m": list(range(0, N_BINS * BIN_M, BIN_M)),
        "min_cells_day": MIN_CELLS_DAY,
        "n_overpass_days": len(recs),
        "n_days_used": len(used),
        "days_left_out": [
            {"day": r["day"], "n_cells": r["n_cells"]} for r in recs if "curves" not in r
        ],
        "days_used_per_year": {y: sum(r["year"] == y for r in used) for y in _tree.YEARS},
        "days_per_year_all": {y: sum(r["year"] == y for r in recs) for y in _tree.YEARS},
        "median_cells_per_day": {
            q: float(np.median([r["curves"][q]["n_cells"] for r in used])) for q in QUANTITIES
        },
        "learning": summary["learning"],
        "temperature": summary["temperature"],
        "diagnostic_last_dip_not_the_criterion": diag,
        "decision_by_criterion": decide(summary["learning"]["median_range_m"]),
        "median_curve_share_of_sill": {q: listed(stats[q].pop("median")) for q in QUANTITIES},
        "curve_band_over_days_share_of_sill": {
            q: {p: listed(stats[q].pop(f"p{p}")) for p in (10, 90)} for q in QUANTITIES
        },
        "curve_shape": stats,
        "per_day": [
            {k: r[k] for k in ("day", "n_frames", "n_cells")}
            | {
                f"{q}_{k}": r["curves"][q][k]
                for q in QUANTITIES
                for k in ("range_m", "last_dip_m", "n_cells", "sill")
            }
            for r in used
        ],
        "synthetic_test": synthetic_test(cfg, np.isfinite(first["temperature"])),
        "hand_check": {"day": used[0]["day"], **hand_check(first, used[0]["curves"])},
    }
    _tree.write_result(out_dir, out)


if __name__ == "__main__":
    main()
