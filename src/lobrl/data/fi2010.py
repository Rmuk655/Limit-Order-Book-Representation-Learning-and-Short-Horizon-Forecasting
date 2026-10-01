"""FI-2010 benchmark loader (Ntakaris et al. 2018).

The DeepLOB repo ships the "NoAuction / DecPre" variant (decimal-precision
normalisation, i.e. prices and volumes are only rescaled, so level ordering and
OFI are preserved). Each .txt file is a (149, N) matrix, one column per event:

* rows   0..39 : 10-level LOB, per level [ask_p, ask_v, bid_p, bid_v]
* rows  40..143: hand-crafted features from the paper (time-insensitive/-sensitive)
* rows 144..148: labels for horizons k = 10, 20, 30, 50, 100 events (1=up, 2=stat, 3=down)

Setup "CF_7": train = first 7 days, tests = days 8, 9, 10 (anchored walk-forward).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HORIZONS = (10, 20, 30, 50, 100)
LOB_ROWS = slice(0, 40)
HANDCRAFTED_ROWS = slice(40, 144)
LABEL_ROWS = slice(144, 149)

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "fi2010"
CACHE_DIR = ROOT / "data" / "processed" / "fi2010"


def load_file(path: str | Path, cache: bool = True) -> np.ndarray:
    """Load one FI-2010 txt file as an (N, 149) float32 array (cached as .npy)."""
    path = Path(path)
    cached = CACHE_DIR / (path.stem + ".npy")
    if cache and cached.exists():
        return np.load(cached)
    data = np.loadtxt(path, dtype=np.float32).T
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cached, data)
    return data


def split_arrays(data: np.ndarray, horizon: int = 10, n_levels: int = 10):
    """Return (lob, handcrafted, labels) with labels re-coded to 0=up, 1=stat, 2=down."""
    if horizon not in HORIZONS:
        raise ValueError(f"FI-2010 horizon must be one of {HORIZONS}")
    lob = data[:, : 4 * n_levels]
    handcrafted = data[:, HANDCRAFTED_ROWS]
    y = data[:, LABEL_ROWS][:, HORIZONS.index(horizon)].astype(np.int64) - 1
    return lob, handcrafted, y


def load_setup(raw_dir: str | Path = RAW_DIR, norm: str = "DecPre"):
    """Load the CF_7 setup: (train, [test_day8, test_day9, test_day10]) as (N, 149) arrays."""
    raw_dir = Path(raw_dir)
    train = load_file(raw_dir / f"Train_Dst_NoAuction_{norm}_CF_7.txt")
    tests = [load_file(raw_dir / f"Test_Dst_NoAuction_{norm}_CF_{k}.txt") for k in (7, 8, 9)]
    return train, tests
