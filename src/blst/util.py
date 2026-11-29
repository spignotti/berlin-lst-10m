"""Small shared helpers used across pipeline modules."""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime

DATA_ROOT_ENV = "BLST_DATA_ROOT"
LEGACY_DATA_ROOT_ENV = "BLST_LEGACY_DATA_ROOT"
_PLACEHOLDER_DATA_ROOT = "gs://YOUR-BUCKET"
_PLACEHOLDER_LEGACY_ROOT = "gs://YOUR-LEGACY-BUCKET"


def data_root() -> str:
    """Return the data bucket root (``gs://<bucket>``, no trailing slash).

    The archived runs read one cloud bucket whose name is not part of this
    repository. It comes from ``$BLST_DATA_ROOT``; without it a placeholder is
    returned, so the constants built from it are well-formed but point nowhere.
    """
    return os.environ.get(DATA_ROOT_ENV, _PLACEHOLDER_DATA_ROOT).rstrip("/")


def legacy_data_root() -> str:
    """Return the root of the bucket used before the 2026-09-25 cutover.

    From ``$BLST_LEGACY_DATA_ROOT``, else a placeholder. Only the read-time URI
    mapping in :mod:`blst.io.uri_mapping` uses it.
    """
    return os.environ.get(LEGACY_DATA_ROOT_ENV, _PLACEHOLDER_LEGACY_ROOT).rstrip("/")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    """SHA-256 hex digest of a file (streamed in 64 KiB chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_utc(dt: datetime) -> datetime:
    """Return ``dt`` localised to UTC.

    Naive datetimes are assumed UTC. Aware datetimes are converted.
    """
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


__all__ = ["sha256_bytes", "sha256_file", "ensure_utc", "data_root", "legacy_data_root"]
