"""landsat_cloud_mask: how far from a cloud is the surface temperature still depressed?

Question
    How far from a detected cloud is the Landsat surface temperature still
    depressed, and how many 100 m cells does the documented cloud mask remove
    that the previous mask kept?

Data
    Raw Landsat Collection 2 Level-2 ST_B10 and QA_PIXEL (30 m) of the scenes of
    the paired overpasses 2017 to 2023 (overpasses.parquet), read through the
    pipeline (blst.landsat, Planetary Computer, cached under raw/). The unit is
    the scene: the two scenes of an overpass count separately.

Method
    "Cloud" is a 30 m pixel with the QA_PIXEL bit dilated cloud (1), cirrus (2),
    cloud (3) or cloud shadow (4), the pipeline's buffer bits. A 100 m cell is
    cloud-free when the pipeline's mask without its buffer passes it: none of the
    30 m pixels that overlap it has a mask bit (fill, the four cloud bits, snow) or
    lies outside 150 to 400 K. Its temperature is the pipeline's area mean of the
    30 m pixels. Distance d of a cell: from the centre of the 30 m pixel that
    contains the cell centre to the nearest cloud pixel centre, in metres
    (blst.landsat.cell_centre_distance, the distance the pipeline buffers by).
    Anomaly of a cell in a scene = (cell minus scene median) minus the cell's own
    mean of that difference over all scenes in which the cell lies at least
    2 km from any cloud (cells with fewer than 5 such scenes are dropped).
    Per scene the median anomaly in each 100 m distance bin (bin k = [100k,
    100k+100) m; a scene counts in a bin with at least 10 cells), then the median
    over scenes (bins with fewer than 20 scenes are left empty) with a 95 %
    bootstrap interval over scenes (2000 resamples, seed 0).

Criterion (fixed before the run)
    The buffer is the smallest multiple of 100 m, b = 100k, for which the median
    anomaly of bins k to k+5 (the bin at b and the following 500 m) is smaller in
    magnitude than 10 % of its value in the first bin (0 to 100 m). If the
    first-bin anomaly is smaller than 0.2 K in magnitude, no buffer beyond the
    mask is needed. The share of cloud-free cells that each candidate buffer
    removes is reported with it.
    Mask comparison (no criterion): of the cells that pass the previous mask
    (cloud confidence medium or high, shadow, cirrus, snow, fill), how many carry
    the cloud or dilated-cloud bit in at least one 30 m pixel.

Supplement (added after the first result, before its own run; see decisions/README.md)
    The same analysis for the deviation of a cell from the mean of the cloud-free
    cells of its 1 km block (blocks with at least 50 cloud-free cells; the scene
    median is not used), anomaly = residual minus the cell's own mean residual
    over the scenes in which it lies at least 2 km from cloud, same bins,
    thresholds and criterion. Reported next to the first result under
    "supplement_block_residual".

Run
    uv run python decisions/landsat_cloud_mask/check.py [--config FILE ...] [--out DIR]
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import _landsat_raw as L  # noqa: E402
import _tree  # noqa: E402

from blst import landsat  # noqa: E402

BIN_M, N_BINS = 100, 40  # distance bins up to 4 km
REF_DIST_M, MIN_REF_SCENES = 2000.0, 5
MIN_CELLS_BIN, MIN_SCENES_BIN = 10, 20
MIN_BLOCK_CELLS = 50  # cloud-free cells a 1 km block needs for its mean (supplement)
FIRST_BIN_MIN_K, FALL, STAY_BINS = 0.2, 0.10, 5
BOOT, SEED = 2000, 0
REPORT_BINS_M = (100, 200, 300, 500, 1000)
REPORT_BUFFERS_M = (200, 300, 500, 1000)
REPORT_KEYS = ("median_anomaly_K_at_bin_start_m", "share_of_cells_removed_by_buffer_m")


# --- data ------------------------------------------------------------------------------------
def previous_mask(cfg, qa):
    """Cells the previous mask passed, without (0) and with (2) its 2-cell cloud dilation: no
    30 m pixel with fill, cloud confidence medium or high, cirrus, cloud shadow or snow."""
    cloudy = L.any_cells(cfg, ((qa >> 8) & 0b11) >= 2)
    passed = ~cloudy & ~L.any_cells(cfg, landsat.has_bits(qa, [0, 2, 4, 5]))
    dilated = binary_dilation(cloudy, structure=np.ones((5, 5), bool))
    return {0: passed, 2: passed & ~dilated}


def one_scene(cfg, item, berlin):
    """Cloud-free cell temperature, distance to cloud and the mask comparison of one scene,
    counted inside Berlin; a cloud outside the city counts for the distance."""
    kelvin, qa = landsat.read_scene(cfg, item)
    free = berlin & ~L.any_cells(cfg, landsat.pixel_mask(cfg, kelvin, qa))
    temp = np.where(free, L.to_cells(cfg, kelvin), np.nan)
    prev = {k: ok & berlin for k, ok in previous_mask(cfg, qa).items()}
    dilated_bit, cloud_bit = (L.any_cells(cfg, landsat.has_bits(qa, [b])) for b in (1, 3))
    stats = {
        f"prev_dilate{k}": [
            int(ok.sum()),
            int((ok & (dilated_bit | cloud_bit)).sum()),
            int((ok & cloud_bit).sum()),
            int((ok & dilated_bit).sum()),
        ]
        for k, ok in prev.items()
    }
    stats["new_clear_prev_flagged"] = int((free & ~prev[0]).sum())
    return temp, L.cloud_distance(cfg, qa), stats


def read_scenes(cfg):
    scenes = L.paired_scenes(cfg)
    print(f"{len(scenes)} scenes of the paired overpasses", flush=True)
    berlin = L.berlin_cells(cfg)
    results = [one_scene(cfg, item, berlin) for _, item in scenes]
    ids = [item["id"] for _, item in scenes]
    temp = np.stack([r[0] for r in results])  # scenes x rows x cols, NaN where not cloud-free
    dist = np.stack([r[1] for r in results])
    return ids, temp, dist, [r[2] for r in results]


# --- measurement -----------------------------------------------------------------------------
def reference_anomaly(values, dist):
    """Values minus the cell's own mean over the scenes in which it lies >= 2 km from cloud."""
    ref = np.isfinite(values) & (dist >= REF_DIST_M)
    n_ref = ref.sum(0)
    base = np.where(ref, values, 0).sum(0) / np.maximum(n_ref, 1)
    print(f"cells with >= {MIN_REF_SCENES} reference scenes: {(n_ref >= MIN_REF_SCENES).sum()}")
    return np.where(n_ref >= MIN_REF_SCENES, values - base, np.nan)


def bootstrap_median(per_scene, rng):
    idx = rng.integers(0, len(per_scene), (BOOT, len(per_scene)))
    return np.nanpercentile(np.nanmedian(per_scene[idx], axis=1), [2.5, 97.5], axis=0)


def distance_curve(anom, dist):
    """Median anomaly per 100 m distance bin: per scene, then over scenes, with its interval."""
    bins = np.minimum(dist // BIN_M, N_BINS).astype(int)  # N_BINS = beyond range
    finite = np.isfinite(anom)
    per_scene = np.full((len(anom), N_BINS), np.nan)
    for s in range(len(anom)):
        for k in range(N_BINS):
            v = anom[s][(bins[s] == k) & finite[s]]
            if len(v) >= MIN_CELLS_BIN:
                per_scene[s, k] = np.median(v)
    n_scenes = np.isfinite(per_scene).sum(0)
    ok = n_scenes >= MIN_SCENES_BIN
    lo, hi = bootstrap_median(per_scene, np.random.default_rng(SEED))
    pooled = [np.median(anom[(bins == k) & finite]) if ok[k] else np.nan for k in range(N_BINS)]
    return {
        "median": np.where(ok, np.nanmedian(per_scene, axis=0), np.nan),
        "lo": np.where(ok, lo, np.nan),
        "hi": np.where(ok, hi, np.nan),
        "n_scenes": n_scenes,
        "pooled": np.array(pooled),
        "cells": [int(((bins == k) & finite).sum()) for k in range(N_BINS)],
    }


def find_buffer(curve):
    """Smallest multiple of 100 m that meets the criterion on a median-anomaly curve."""
    a0 = curve[0]
    if abs(a0) < FIRST_BIN_MIN_K:
        return 0, "first bin below 0.2 K: no buffer beyond the mask"
    for k in range(N_BINS - STAY_BINS):
        # an empty (NaN) bin never qualifies
        if np.all(np.abs(curve[k : k + STAY_BINS + 1]) < FALL * abs(a0)):
            return BIN_M * k, (
                "first bin with the anomaly and the following 500 m below 10 % of bin 0"
            )
    return None, "no multiple of 100 m up to 3.4 km satisfies the criterion"


def removed_share(free, dist, buffer_m):
    """Share of the usable cells (pooled over scenes) closer to cloud than the buffer."""
    return float((free & (dist < buffer_m)).sum() / free.sum())


def analysis(values, dist):
    """Distance curve, buffer by the criterion and the summary of one quantity."""
    anom = reference_anomaly(values, dist)
    cv = distance_curve(anom, dist)
    buffer_m, rule = find_buffer(cv["median"])
    free = np.isfinite(values)
    return {
        "bins_m": [BIN_M * k for k in range(N_BINS)],
        "median_anomaly_K": nanlist(cv["median"]),
        "ci95_lo_K": nanlist(cv["lo"]),
        "ci95_hi_K": nanlist(cv["hi"]),
        "pooled_median_anomaly_K": nanlist(cv["pooled"]),
        "n_scenes_per_bin": cv["n_scenes"].tolist(),
        "n_cells_per_bin": cv["cells"],
        "first_bin_anomaly_K": cv["median"][0],
        "buffer_m": buffer_m,
        "rule": rule,
        "buffer_m_if_pooled_over_cells": find_buffer(cv["pooled"])[0],
        "median_anomaly_K_at_bin_start_m": {m: cv["median"][m // BIN_M] for m in REPORT_BINS_M},
        "share_of_cells_removed_by_buffer_m": {
            b: removed_share(free, dist, b) for b in REPORT_BUFFERS_M
        },
    }


def mask_comparison(stats):
    """Cells passing the previous mask that carry the cloud or dilated-cloud bit, pooled."""
    out = {}
    for key in ("prev_dilate0", "prev_dilate2"):
        passed, either, cloud, dilated = np.sum([s[key] for s in stats], axis=0)
        out[key] = {
            "cells_passing_previous_mask": int(passed),
            "with_cloud_or_dilated_bit": int(either),
            "share": float(either / passed),
            "with_cloud_bit": int(cloud),
            "with_dilated_bit": int(dilated),
        }
    return out


def nanlist(a) -> list:
    return [None if not np.isfinite(x) else float(x) for x in a]


# --- output ----------------------------------------------------------------------------------
def main():
    cfg, out = _tree.setup(__file__, __doc__)
    ids, temp, dist, stats = read_scenes(cfg)
    free = np.isfinite(temp)
    pairs = list(zip(free, dist, strict=True))
    first = analysis(temp - np.nanmedian(temp.reshape(len(ids), -1), axis=1)[:, None, None], dist)
    per_scene_removed = {  # scenes without a cloud-free cell count as 0
        b: np.median([(f & (d < b)).sum() / max(f.sum(), 1) for f, d in pairs])
        for b in (100, 200, 300, 500)
    }
    result = {
        "n_scenes": len(ids),
        "years": sorted({int(i[17:21]) for i in ids}),
        "n_scenes_with_cloud_free_cells_within_1km": int(((dist < 1000) & free).any((1, 2)).sum()),
        **{k: v for k, v in first.items() if k not in REPORT_KEYS},
        "share_of_cloud_free_cells_removed_by_buffer": {
            b: removed_share(free, dist, b) for b in range(100, 2100, 100)
        },
        "median_scene_share_removed": per_scene_removed,
        "mask_comparison": mask_comparison(stats),
        "per_scene_median_share_dilate0": np.median(
            [s["prev_dilate0"][1] / max(s["prev_dilate0"][0], 1) for s in stats]
        ),
        "cells_kept_by_new_bits_but_flagged_by_previous_mask": sum(
            s["new_clear_prev_flagged"] for s in stats
        ),
        "first_result_summary": {k: first[k] for k in REPORT_KEYS},
        # Supplement: the deviation of a cell from the mean of the cloud-free cells of its block.
        "supplement_block_residual": analysis(
            _tree.block_residual(cfg, temp, MIN_BLOCK_CELLS), dist
        ),
    }
    _tree.write_result(out, result)
    sup = result["supplement_block_residual"]
    for name, part in (("first result", result), ("supplement", sup)):
        print(f"{name}: first bin {part['first_bin_anomaly_K']:+.3f} K, buffer {part['buffer_m']}")
    print("mask comparison:", result["mask_comparison"])


if __name__ == "__main__":
    main()
