"""Hand-crafted order-flow features: the interpretable baseline representation.

Order-flow imbalance (Cont, Kukanov & Stoikov 2014), per level i:
  e_n = q^b_n 1{P^b_n >= P^b_{n-1}} - q^b_{n-1} 1{P^b_n <= P^b_{n-1}}
      - q^a_n 1{P^a_n <= P^a_{n-1}} + q^a_{n-1} 1{P^a_n >= P^a_{n-1}}
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ofi(lob: np.ndarray, segment: np.ndarray | None = None) -> np.ndarray:
    """Per-event multi-level OFI, shape (N, L), from raw (not z-scored) prices and volumes. The first row,
    and the first row of every segment (e.g. FI-2010 stock-day), is 0 so no flow is taken across segments."""
    b = lob.reshape(len(lob), -1, 4)
    ap, av, bp, bv = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    e = np.zeros(ap.shape)
    e[1:] = (bv[1:] * (bp[1:] >= bp[:-1]) - bv[:-1] * (bp[1:] <= bp[:-1])
             - av[1:] * (ap[1:] <= ap[:-1]) + av[:-1] * (ap[1:] >= ap[:-1]))
    if segment is not None:
        e[np.r_[True, segment[1:] != segment[:-1]]] = 0
    return e


def last_move(lob: np.ndarray, segment: np.ndarray | None = None) -> np.ndarray:
    """No-learning baseline: class of the last mid-price change m_t - m_{t-1} (0 = up, 1 = stationary, 2 = down).
    Uses rows t-1 and t only; stationary on the first row of every segment (no previous row)."""
    d = np.r_[0.0, np.diff((lob[:, 0] + lob[:, 2]) / 2)]
    if segment is not None:
        d[np.r_[True, segment[1:] != segment[:-1]]] = 0
    return np.where(d > 0, 0, np.where(d < 0, 2, 1))


def handcrafted_features(lob: np.ndarray, ofi_windows=(10, 50, 100), segment: np.ndarray | None = None) -> np.ndarray:
    """(N, F) matrix: relative spread, micro-price offset, volume imbalance (depth 1/5/all), rolling OFI
    per level. Rolling sums restart at each segment boundary."""
    ap, av, bp, bv = lob[:, 0], lob[:, 1], lob[:, 2], lob[:, 3]
    mid = (ap + bp) / 2
    b = lob.reshape(len(lob), -1, 4)

    def imbalance(d):
        bid, ask = b[:, :d, 3].sum(1), b[:, :d, 1].sum(1)
        return (bid - ask) / (bid + ask + 1e-12)

    micro = (ap * bv + bp * av) / (av + bv + 1e-12)
    cols = [(ap - bp) / mid, (micro - mid) / mid, imbalance(1), imbalance(5), imbalance(b.shape[1])]
    # one group per contiguous run, so a segment id that reappears later does not continue the earlier run
    run = np.zeros(len(lob), int) if segment is None else np.cumsum(np.r_[0, segment[1:] != segment[:-1]])
    e = pd.DataFrame(ofi(lob, segment)).groupby(run)
    return np.column_stack(cols + [e.rolling(w, min_periods=1).sum().to_numpy() for w in ofi_windows])
