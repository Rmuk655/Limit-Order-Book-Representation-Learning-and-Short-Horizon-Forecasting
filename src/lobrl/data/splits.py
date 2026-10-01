"""Leakage-safe chronological splits.

Random shuffling of overlapping LOB windows leaks the future into training
(neighbouring windows share up to T-1 snapshots and labels look h steps ahead).
We therefore split by time and drop a "purge" gap of `window + horizon`
samples at every boundary.
"""
from __future__ import annotations

import numpy as np


def chronological_split(
    n: int, fractions: tuple[float, ...] = (0.7, 0.15, 0.15), purge: int = 0
) -> list[np.ndarray]:
    """Split range(n) into consecutive blocks, removing `purge` samples after each boundary."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    edges = np.round(np.cumsum((0.0,) + tuple(fractions)) * n).astype(int)
    parts = []
    for i in range(len(fractions)):
        start = edges[i] + (purge if i > 0 else 0)
        stop = edges[i + 1]
        parts.append(np.arange(start, max(start, stop)))
    return parts


def day_splits(day_ids: np.ndarray, train_days, val_days, test_days) -> list[np.ndarray]:
    """Index arrays for whole-day splits (preferred when day boundaries are known)."""
    return [np.flatnonzero(np.isin(day_ids, d)) for d in (train_days, val_days, test_days)]
