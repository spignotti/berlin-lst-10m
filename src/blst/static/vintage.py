"""The one rule for the vintage of every static source (decisions/static_vintages)."""


def pick(vintages: list[int], year: int) -> int:
    """Latest vintage not after the acquisition year, else the earliest."""
    earlier = [v for v in vintages if v <= year]
    return max(earlier) if earlier else min(vintages)
