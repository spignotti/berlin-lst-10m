"""Write the evidence record of a Vertex run (``evidence.json``) and upload the run's outputs.

Port of the part of the archived ``vertex_evidence.py`` that produced the ``full`` profile record
the provenance relies on; the smoke, probe, efficiency and verification profiles are dropped.
Uploads are create-only (``if_generation_match=0``): an existing object is never overwritten.
The best checkpoint, the epoch curve and an optional validation export go up first, then the
sealed test block (only when the run scored test data), then ``evidence.json`` last, so a record
never refers to a missing object.

The record keeps the run's epoch curve, its summary without any ``test*`` key, the test scope,
the checkpoint reference (uri, sha256, bytes) and, when a run scored the test split, only the
sha256 of the sealed block; the block itself goes to ``sealed/test.json`` next to the record.
Only the optional ``--submit`` path of ``launch.py`` and the container run this; tests do not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path


def _read_json(path: Path) -> object:
    if not path.is_file():
        print(f"WARNING: {path} not found", file=sys.stderr)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARNING: could not read {path}: {exc}", file=sys.stderr)
        return None


def _as_dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def partition_test_block(summary: dict) -> tuple[dict, dict | None]:
    """Split the keys starting with ``test`` out of a run summary (they are sealed)."""
    public = dict(summary)
    sealed = {key: public.pop(key) for key in list(public) if str(key).startswith("test")}
    return public, sealed or None


def sealed_test_bytes(sealed: dict) -> bytes:
    """Canonical JSON of the sealed block; the record stores the hash of these bytes."""
    return json.dumps(sealed, indent=2, sort_keys=True, default=str).encode("utf-8")


def sealed_test_uri(evidence_uri: str) -> str:
    suffix = "/evidence.json"
    if not evidence_uri.endswith(suffix):
        raise ValueError(f"evidence URI must end in {suffix}, got {evidence_uri!r}")
    return f"{evidence_uri[: -len(suffix)]}/sealed/test.json"


def run_status(epochs: object, summary: dict) -> tuple[bool, bool]:
    """Return ``(epochs_complete, test_skipped)``; the skip marker and the config must agree.

    A missing ``evaluate_test`` means the test split is closed, like everywhere else.
    """
    resolved = summary.get("resolved_config")
    evaluate_test = resolved.get("evaluate_test", False) if isinstance(resolved, dict) else False
    test_skipped = summary.get("test") == {"skipped": True}
    if test_skipped and evaluate_test is not False:
        raise ValueError("test pass skipped but evaluate_test=false is not recorded")
    if evaluate_test is False and not test_skipped:
        raise ValueError("evaluate_test=false is recorded but the test pass is not marked skipped")
    stopped = summary.get("stopped_epoch")
    expected = int(summary.get("max_epochs", -1)) if stopped is None else stopped
    return isinstance(epochs, list) and bool(summary) and len(epochs) == expected, test_skipped


def build_record(
    run_root: Path,
    *,
    run_label: str,
    source_sha: str,
    image_digest: str,
    checkpoint: dict | None = None,
) -> dict:
    """Build the non-secret evidence record of one finished run (no cloud access)."""
    epochs = _read_json(run_root / "epoch_metrics.json")
    summary = _as_dict(_read_json(run_root / "full_summary.json"))
    public, sealed = partition_test_block(summary)
    epochs_complete, test_skipped = run_status(epochs, summary)
    full: dict = {
        "epoch_metrics": epochs if isinstance(epochs, list) else [],
        "summary": public,
        "lr_schedule": summary.get("lr_schedule") or {"name": "constant"},
        "test_scope": _as_dict(_read_json(run_root / "test_scope.json")),
        "epochs_complete": epochs_complete,
    }
    if sealed:
        full["sealed_test"] = {"sha256": hashlib.sha256(sealed_test_bytes(sealed)).hexdigest()}
    if "evaluate_test" in _as_dict(summary.get("resolved_config")):
        full["test_skipped"] = test_skipped
    record = {
        "run_label": run_label,
        "source_sha": source_sha,
        "image_digest": image_digest,
        "generated_at": datetime.now(UTC).isoformat(),
        "data_scope": _as_dict(_read_json(run_root / "data_scope.json")),
        "profile": "full",
        "full": full,
    }
    if checkpoint is not None:
        record["checkpoint"] = checkpoint
    return record


def _blob(uri: str):
    from google.cloud import storage  # lazy: not needed to build a record

    bucket, _, name = uri.removeprefix("gs://").partition("/")
    if not uri.startswith("gs://") or not bucket or not name:
        raise ValueError(f"expected gs://<bucket>/<object>, got {uri!r}")
    return storage.Client().bucket(bucket).blob(name)


def _upload(uri: str, data: bytes, content_type: str) -> dict:
    _blob(uri).upload_from_string(data, content_type=content_type, if_generation_match=0)
    return {"uri": uri, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-root", required=True, type=Path)
    p.add_argument("--evidence-uri", required=True)
    p.add_argument("--run-label", required=True)
    p.add_argument("--source-sha", required=True)
    p.add_argument("--image-digest", required=True)
    p.add_argument("--checkpoint-path", type=Path)
    p.add_argument("--checkpoint-uri", help="gs:// destination ending in .ckpt")
    p.add_argument("--epoch-metrics-uri")
    p.add_argument("--validation-export-uri", help="gs:// destination ending in .parquet")
    p.add_argument("--epoch-metrics-only", action="store_true", help="failed run: curve only")
    args = p.parse_args(argv)

    if args.epoch_metrics_uri:
        curve = args.run_root / "epoch_metrics.json"
        if curve.is_file():
            _upload(args.epoch_metrics_uri, curve.read_bytes(), "application/json")
        elif not args.epoch_metrics_only:
            raise SystemExit(f"ERROR: {curve} not found")
    if args.epoch_metrics_only:
        return 0

    checkpoint = None
    if args.checkpoint_path is not None:
        if not args.checkpoint_uri or not args.checkpoint_uri.endswith(".ckpt"):
            raise SystemExit("ERROR: --checkpoint-path needs --checkpoint-uri ending in .ckpt")
        checkpoint = _upload(
            args.checkpoint_uri, args.checkpoint_path.read_bytes(), "application/octet-stream"
        )
    export = None
    if args.validation_export_uri:
        path = args.run_root / "eval_validation_patches.parquet"
        if not path.is_file():
            raise SystemExit(f"ERROR: validation export not found: {path}")
        export = _upload(args.validation_export_uri, path.read_bytes(), "application/octet-stream")

    record = build_record(
        args.run_root,
        run_label=args.run_label,
        source_sha=args.source_sha,
        image_digest=args.image_digest,
        checkpoint=checkpoint,
    )
    sealed = partition_test_block(_as_dict(_read_json(args.run_root / "full_summary.json")))[1]
    if sealed:
        uri = sealed_test_uri(args.evidence_uri)
        _upload(uri, sealed_test_bytes(sealed), "application/json")
        record["full"]["sealed_test"]["uri"] = uri
    if export is not None:
        record["validation_export"] = export
    payload = json.dumps(record, indent=2, sort_keys=True, default=str).encode("utf-8")
    _upload(args.evidence_uri, payload, "application/json")
    print(f"evidence uploaded: {args.evidence_uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
