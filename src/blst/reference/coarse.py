"""3.10 Coarse value without refinement: the coarse input the network sees."""

from typing import TYPE_CHECKING

from blst.reference import Method, per_window

if TYPE_CHECKING:
    from blst.settings import Settings


def method(cfg: "Settings", name: str, force: bool = False) -> Method:
    """1 km tiles, or the smooth field if the frozen training block has smooth_coarse."""
    # compose needs one channel; the coarse value reads none of them.
    coarse = per_window(lambda op, row, col, w: w.coarse)
    return Method(["ndvi"], cfg.training.smooth_coarse, coarse)
