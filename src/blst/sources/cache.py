"""The single door to the network: a resource is fetched once into raw/ and read from there."""

import json
import time
from collections.abc import Callable
from http.client import HTTPException
from typing import TYPE_CHECKING, Any

from blst.narrate import step

if TYPE_CHECKING:
    from pathlib import Path

    from blst.settings import Settings


WAITS_S = (10, 60, 300)  # before the second, third and fourth attempt


class OfflineError(RuntimeError):
    pass


def patient(request: Callable[[], Any]) -> Any:
    """Result of a request; after a dropped connection or a server error it is tried again."""
    for wait in WAITS_S:
        try:
            return request()
        except (OSError, HTTPException) as error:  # URLError, timeouts and rasterio's are OSError
            if getattr(error, "code", 500) < 500:
                raise  # the server answered: the address or the request is wrong
            step(f"download failed ({type(error).__name__}), next attempt in {wait} s")
            time.sleep(wait)
    return request()


def fetch(cfg: "Settings", name: str, download: "Callable[[Path], None]") -> "Path":
    """Path of raw/<name>; download(target) fills it only if it is missing.

    download writes a file (or directory) at the path it is given; it is moved into place
    only when it returns, so an interrupted download never looks complete.
    """
    path = cfg.paths.raw / name
    if path.exists():
        return path
    if cfg.offline:
        raise OfflineError(f"{path} is missing and offline is set; run once with offline: false")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    download(partial)
    partial.replace(path)
    return path


def cached_json(cfg: "Settings", name: str, query: Callable[[], Any]) -> Any:
    """Result of query() (e.g. a STAC search), stored as raw/<name> and read from there."""
    path = fetch(cfg, name, lambda target: target.write_text(json.dumps(query(), default=str)))
    return json.loads(path.read_text())
