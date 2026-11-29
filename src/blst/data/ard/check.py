"""Strict ARD release check: exact manifest/ledger key equality plus per-scene artifacts.

Port of the step-2 validator (``validate_ard``). It checks, for one ARD root:

* the ledger and the manifest hold exactly the same ``(scene_id, source)`` keys;
* every source reaches its full done count (Sentinel-2 rows failed by the mosaic AOI
  coverage gate are explicit, reported exclusions, see :mod:`blst.data.ard.coverage_gate`);
* every done scene has its COG, flag COG, STAC item, ``provenance.json`` and
  ``complete.json``, and their content matches the ledger (STAC extensions, schema
  version, six-band Sentinel-2 COG contract).

:func:`check_ledger` is the offline part (keys, counts, gate exclusions): it works on
plain rows and is what the golden checks run on the published ledger. The artifact part
opens COGs and JSON files at the stored URIs.
"""

from __future__ import annotations

import io
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import pyarrow.parquet as pq

from blst.data.ard.coverage_gate import collect_gate_exclusions
from blst.io import exists, read_bytes, resolve_canonical_uri

_S2_BAND_ORDER = ("B02", "B03", "B04", "B08", "B11", "B12")


@dataclass
class SceneResult:
    scene_id: str = ""
    source: str = ""
    ok: bool = True
    errors: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)


@dataclass
class LedgerVerdict:
    """Outcome of the offline ledger-vs-manifest check."""

    errors: list[str]
    lines: list[str]
    done_by_source: dict[str, int]
    expected_by_source: dict[str, int]
    exclusions: list[dict]
    real_failures: list[dict]

    @property
    def ok(self) -> bool:
        return not self.errors


def _read_table(uri: str):
    """Read a Parquet table from a local path or ``gs://``."""
    if uri.startswith("gs://"):
        return pq.read_table(io.BytesIO(read_bytes(uri)))
    return pq.read_table(os.path.expanduser(uri))


def check_ledger(
    manifest_keys: Iterable[tuple[str, str]],
    ledger_rows: Sequence[dict],
) -> LedgerVerdict:
    """Compare ledger rows with the manifest keys; no file access.

    ``ledger_rows`` are dicts with at least ``scene_id``, ``source``, ``status`` and
    optionally ``last_error``. Mirrors the key-set, gate-exclusion and per-source done
    count checks of the strict validator.
    """
    manifest_keys = set(manifest_keys)
    ledger_keys = {(str(r["scene_id"]), str(r["source"])) for r in ledger_rows}
    done_rows = [r for r in ledger_rows if r["status"] == "done"]
    errors: list[str] = []
    lines: list[str] = []

    if manifest_keys != ledger_keys:
        missing_in_ledger = manifest_keys - ledger_keys
        extra_in_ledger = ledger_keys - manifest_keys
        if missing_in_ledger:
            errors.append(f"Missing from ledger: {len(missing_in_ledger)} keys")
            errors.extend(f"  {k}" for k in sorted(missing_in_ledger)[:10])
        if extra_in_ledger:
            errors.append(f"Extra in ledger: {len(extra_in_ledger)} keys")
            errors.extend(f"  {k}" for k in sorted(extra_in_ledger)[:10])
    else:
        lines.append(f"Key-set equality: {len(manifest_keys)} == {len(ledger_keys)}")

    source_counts = Counter(str(r["source"]) for r in done_rows)
    lines.append(f"Done by source: {dict(source_counts)}")

    # Every manifest source must reach its full done count, including a source with
    # zero done rows (absent from source_counts), so a missing gap pass fails here
    # instead of passing silently. Exception: S2 rows failed by the mosaic AOI coverage
    # gate are explicit exclusions, never silent.
    gate_input = [
        {
            "scene_id": str(r["scene_id"]),
            "source": str(r["source"]),
            "status": str(r["status"]),
            "last_error": r.get("last_error"),
        }
        for r in ledger_rows
    ]
    exclusions, real_failures = collect_gate_exclusions(gate_input)
    if exclusions:
        lines.append(
            "Coverage-gate exclusions (S2 mosaic AOI gate, reported, not failures): "
            f"{len(exclusions)}"
        )
        for row in sorted(exclusions, key=lambda r: str(r["scene_id"])):
            lines.append(
                f"  excluded {row['scene_id']}: missing "
                f"{row['aoi_missing_px']}/{row['aoi_total_px']} AOI px "
                f"({float(row['missing_aoi_fraction']) * 100:.2f}% > "
                f"{float(row['max_missing_aoi_fraction']) * 100:.2f}% gate)"
            )
    for failure in real_failures:
        errors.append(
            f"failed {failure['source']}:{failure['scene_id']} "
            f"status={failure['status']} error={failure.get('last_error')}"
        )
    expected_by_source: dict[str, int] = {}
    for src in sorted({s for _, s in manifest_keys}):
        expected = sum(1 for _, s in manifest_keys if s == src)
        expected_by_source[src] = expected
        count = source_counts.get(src, 0)
        if src == "sentinel-2-l2a":
            n_excluded = sum(1 for r in exclusions if r["source"] == src)
            if count + n_excluded != expected:
                errors.append(f"{src}: {count}/{expected} done ({n_excluded} gate exclusions)")
            elif n_excluded:
                lines.append(f"  {src}: {count}/{expected} done + {n_excluded} gate exclusions")
            else:
                lines.append(f"  {src}: {count}/{expected} done")
        elif count != expected:
            errors.append(f"{src}: {count}/{expected} done")
        else:
            lines.append(f"  {src}: {count}/{expected} done")
    return LedgerVerdict(
        errors=errors,
        lines=lines,
        done_by_source=dict(source_counts),
        expected_by_source=expected_by_source,
        exclusions=list(exclusions),
        real_failures=list(real_failures),
    )


def validate_release(ledger_uri: str, manifest_uri: str, *, verbose: bool = False) -> int:
    """Run the strict check on one ARD root; return 0 when everything passes."""
    try:
        from blst.io import ensure_gdal_gcs_auth

        ensure_gdal_gcs_auth()
    except Exception:  # noqa: S110 — auth is best-effort; COG opens fail loudly
        pass

    try:
        manifest_tbl = _read_table(manifest_uri)
    except Exception as exc:
        print(f"Error: cannot read manifest at {manifest_uri}: {exc}", file=sys.stderr)
        return 1
    manifest_keys = {
        (str(s), str(src))
        for s, src in zip(
            manifest_tbl.column("scene_id").to_pylist(),
            manifest_tbl.column("source").to_pylist(),
            strict=True,
        )
    }
    print(f"Manifest: {len(manifest_keys)} scene+source keys")

    try:
        ledger_tbl = _read_table(ledger_uri)
    except Exception as exc:
        print(f"Error: cannot read ledger at {ledger_uri}: {exc}", file=sys.stderr)
        return 1
    ledger_rows = ledger_tbl.to_pylist()
    done_rows = [r for r in ledger_rows if r["status"] == "done"]
    print(f"Ledger: {len(ledger_rows)} rows, {len(done_rows)} done")

    verdict = check_ledger(manifest_keys, ledger_rows)
    for line in verdict.lines:
        print(line)
    errors = list(verdict.errors)

    print(f"\nValidating {len(done_rows)} done scenes...")
    scene_errors = 0
    for row in done_rows:
        res = validate_scene(row)
        if not res.ok:
            errors.extend(res.errors)
            scene_errors += 1

    if scene_errors == 0:
        print(f"All {len(done_rows)} scenes validated")
    else:
        print(f"\nSCENE ERRORS: {scene_errors}/{len(done_rows)}")

    if errors:
        print(f"\nTotal errors: {len(errors)}")
        if verbose or scene_errors <= 20:
            for e in errors:
                print(f"  FAIL {e}")
        return 1

    print("\nAll checks passed.")
    return 0


def validate_scene(row: dict) -> SceneResult:
    """Validate the artifacts of one done ledger row (opens files at the stored URIs)."""
    scene_id = str(row["scene_id"])
    source = str(row["source"])
    res = SceneResult(scene_id=scene_id, source=source)
    # Stored URIs of the retired bucket resolve to their canonical copies at read time.
    path_cog = resolve_canonical_uri(str(row.get("path_cog") or ""))
    path_flag = row.get("path_flag")
    path_flag = resolve_canonical_uri(str(path_flag)) if path_flag else path_flag
    path_stac = resolve_canonical_uri(str(row.get("path_stac") or ""))
    schema_version = row.get("schema_version")

    if not path_cog:
        res.fail("No path_cog in ledger")
        return res

    scene_dir = os.path.dirname(path_cog)
    prov_path = f"{scene_dir}/provenance.json"
    comp_path = f"{scene_dir}/complete.json"

    for label, uri in [
        ("COG", path_cog),
        ("STAC", path_stac),
        ("provenance", prov_path),
        ("complete", comp_path),
    ]:
        if not exists(uri):
            res.fail(f"Missing {label}: {uri}")
    if path_flag and not exists(path_flag):
        res.fail(f"Missing flag COG: {path_flag}")

    if path_stac and exists(path_stac):
        _validate_stac(path_stac, res, schema_version)
    if source == "sentinel-2-l2a" and path_cog and exists(path_cog):
        _validate_s2_six_bands(path_cog, res)
    if exists(prov_path):
        _validate_provenance(prov_path, source, scene_id, res, schema_version)
    if exists(comp_path):
        _validate_completion(comp_path, res)
    return res


def _validate_s2_six_bands(cog_uri: str, res: SceneResult) -> None:
    """Validate the six-band Sentinel-2 ARD COG contract.

    Checks band count, band description order, and a sampled
    reflectance range of [0, 1] per band (overviews).
    """
    try:
        import numpy as np
        import rasterio

        try:
            from blst.io import ensure_gdal_gcs_auth

            ensure_gdal_gcs_auth()
        except Exception:  # noqa: S110 — auth is best-effort; open fails loudly
            pass

        with rasterio.open(cog_uri) as src:
            if src.count != len(_S2_BAND_ORDER):
                res.fail(
                    f"S2 band count: got {src.count}, expected {len(_S2_BAND_ORDER)} "
                    f"{list(_S2_BAND_ORDER)}"
                )
            descriptions = [src.descriptions[i] for i in range(src.count)]
            if descriptions != list(_S2_BAND_ORDER):
                res.fail(f"S2 band order: got {descriptions}, expected {list(_S2_BAND_ORDER)}")

            for i in range(src.count):
                out_h = max(1, src.height // 32)
                out_w = max(1, src.width // 32)
                arr = src.read(i + 1, out_shape=(out_h, out_w)).astype(np.float64)
                valid = arr[np.isfinite(arr)]
                if valid.size == 0:
                    res.fail(f"S2 band {src.descriptions[i]} is entirely NaN (sampled overview)")
                    continue
                if valid.min() < 0.0 or valid.max() > 1.0:
                    res.fail(
                        f"S2 band {src.descriptions[i]} sampled range "
                        f"{valid.min():.3f}..{valid.max():.3f} outside [0, 1]"
                    )
    except Exception as exc:
        res.fail(f"Cannot validate S2 six-band COG: {exc}")


def _validate_stac(stac_uri: str, res: SceneResult, schema_version: int | None = None) -> None:
    """Validate STAC item structure and extension schemas."""
    try:
        item = json.loads(read_bytes(stac_uri))

        if item.get("stac_version") != "1.0.0":
            res.fail(f"STAC version: expected 1.0.0, got {item.get('stac_version')}")
        if item.get("type") != "Feature":
            res.fail(f"STAC type: expected Feature, got {item.get('type')}")
        for key in ("bbox", "geometry", "properties", "assets"):
            if key not in item:
                res.fail(f"STAC item missing {key}")

        expected_exts = {
            "https://stac-extensions.github.io/projection/v2.0.0/schema.json",
            "https://stac-extensions.github.io/raster/v1.1.0/schema.json",
        }
        missing_exts = expected_exts - set(item.get("stac_extensions", []))
        if missing_exts:
            res.fail(f"Missing STAC extensions: {sorted(missing_exts)}")

        # Raster nodata: must be number or "nan"/"inf"/"-inf", not null
        for asset_name, asset in item.get("assets", {}).items():
            for band in asset.get("raster:bands", []):
                nodata = band.get("nodata")
                if nodata is None:
                    continue  # absent is fine; explicit null is not
                if isinstance(nodata, str) and nodata in ("nan", "inf", "-inf"):
                    continue
                if isinstance(nodata, (int, float)):
                    continue
                res.fail(f"Asset {asset_name}: invalid nodata {nodata!r}")

        props = item.get("properties", {})
        if "proj:code" not in props:
            res.fail("STAC properties missing proj:code")

        if schema_version is not None:
            stac_version = props.get("ard:schema_version")
            if stac_version != str(schema_version):
                res.fail(f"STAC ard:schema_version {stac_version!r} != ledger {schema_version!r}")
    except Exception as exc:
        res.fail(f"Cannot validate STAC: {exc}")


def _validate_provenance(
    prov_uri: str,
    source: str,
    scene_id: str,
    res: SceneResult,
    schema_version: int | None = None,
) -> None:
    """Validate provenance.json structure."""
    try:
        prov = json.loads(read_bytes(prov_uri))

        if prov.get("source") != source:
            res.fail(f"Provenance source mismatch: {prov.get('source')} != {source}")
        if prov.get("scene_id") != scene_id:
            res.fail(f"Provenance scene_id mismatch: {prov.get('scene_id')} != {scene_id}")
        for key in ("run_id", "completed_at", "output_bands"):
            if key not in prov:
                res.fail(f"Provenance missing {key}")

        if schema_version is not None and prov.get("schema_version") != schema_version:
            res.fail(
                f"Provenance schema_version {prov.get('schema_version')!r} != "
                f"ledger {schema_version!r}"
            )
    except Exception as exc:
        res.fail(f"Cannot validate provenance: {exc}")


def _validate_completion(comp_uri: str, res: SceneResult) -> None:
    """Validate complete.json structure."""
    try:
        comp = json.loads(read_bytes(comp_uri))
        for key in ("published_at", "run_id"):
            if key not in comp:
                res.fail(f"Completion marker missing {key}")
    except Exception as exc:
        res.fail(f"Cannot validate completion marker: {exc}")


__all__ = [
    "LedgerVerdict",
    "SceneResult",
    "check_ledger",
    "validate_release",
    "validate_scene",
]
