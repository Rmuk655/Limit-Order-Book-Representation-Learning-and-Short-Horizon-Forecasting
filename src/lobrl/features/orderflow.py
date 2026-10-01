"""Hand-crafted order-flow features -- the interpretable baseline representation.

Order-flow imbalance (Cont, Kukanov & Stoikov 2014), per level i:

  e_n^i =  q^b_n 1{P^b_n >= P^b_{n-1}} - q^b_{n-1} 1{P^b_n <= P^b_{n-1}}
         - q^a_n 1{P^a_n <= P^a_{n-1}} + q^a_{n-1} 1{P^a_n >= P^a_{n-1}}

Multi-level OFI stacks e^1..e^L (Xu, Gould & Howison 2019).
"""
from __future__ import annotations

import numpy as np


def _levels(lob: np.ndarray) -> np.ndarray:
    return lob.reshape(len(lob), -1, 4)  # (N, L, [ask_p, ask_v, bid_p, bid_v])


def ofi(lob: np.ndarray) -> np.ndarray:
    """Per-event multi-level OFI, shape (N, L); first row is 0."""
    b = _levels(lob)
    ap, av, bp, bv = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    e = np.zeros(ap.shape, dtype=np.float64)
    e[1:] = (
        bv[1:] * (bp[1:] >= bp[:-1]) - bv[:-1] * (bp[1:] <= bp[:-1])
        - av[1:] * (ap[1:] <= ap[:-1]) + av[:-1] * (ap[1:] >= ap[:-1])
    )
    return e


def rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing sum over the last w rows (inclusive), same length as x."""
    c = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:]), x]), axis=0)
    idx = np.arange(1, len(x) + 1)
    return c[idx] - c[np.maximum(idx - w, 0)]


def volume_imbalance(lob: np.ndarray, depth: int | None = None) -> np.ndarray:
    """(sum bid vol - sum ask vol) / total over the first `depth` levels, in [-1, 1]."""
    b = _levels(lob)[:, :depth]
    bid, ask = b[..., 3].sum(1), b[..., 1].sum(1)
    return (bid - ask) / (bid + ask + 1e-12)


def microprice(lob: np.ndarray) -> np.ndarray:
    """Size-weighted mid: (P^a q^b + P^b q^a) / (q^a + q^b) at level 1."""
    ap, av, bp, bv = lob[:, 0], lob[:, 1], lob[:, 2], lob[:, 3]
    return (ap * bv + bp * av) / (av + bv + 1e-12)


def handcrafted_features(lob: np.ndarray, ofi_windows=(10, 50, 100)) -> np.ndarray:
    """Feature matrix for the logistic/GBM baselines (N, F)."""
    mid = (lob[:, 0] + lob[:, 2]) / 2
    e = ofi(lob)
    feats = [
        (lob[:, 0] - lob[:, 2])[:, None] / mid[:, None],  # relative spread
        ((microprice(lob) - mid) / mid)[:, None],
        volume_imbalance(lob, 1)[:, None],
        volume_imbalance(lob, 5)[:, None],
        volume_imbalance(lob)[:, None],
    ]
    feats += [rolling_sum(e, w) for w in ofi_windows]
    return np.hstack(feats)
