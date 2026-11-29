"""Storage I/O — local and GCS atomic writes, path detection."""

from blst.io.gdal_gcs import (
    default_adc_candidate,
    ensure_gdal_gcs_auth,
)
from blst.io.run_logging import (
    RunLogSession,
    log_event,
    run_context_path,
    run_log_path,
    write_run_context,
)
from blst.io.storage import (
    OutputLocation,
    PublishLock,
    atomic_upload,
    atomic_write,
    download_to_file,
    exists,
    publish_lock,
    read_bytes,
)
from blst.io.uri_mapping import (
    CANONICAL_BUCKET,
    LEGACY_CANONICAL_BUCKET,
    resolve_canonical_uri,
)

__all__ = [
    "CANONICAL_BUCKET",
    "LEGACY_CANONICAL_BUCKET",
    "OutputLocation",
    "PublishLock",
    "RunLogSession",
    "atomic_upload",
    "atomic_write",
    "default_adc_candidate",
    "download_to_file",
    "ensure_gdal_gcs_auth",
    "exists",
    "log_event",
    "publish_lock",
    "read_bytes",
    "resolve_canonical_uri",
    "run_context_path",
    "run_log_path",
    "write_run_context",
]
