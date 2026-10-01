"""Mid-price and direction-label construction.

Three labelling schemes, all returning 0 = up, 1 = stationary, 2 = down and
NaN-free int arrays aligned with the input (the last `h` entries, and for
"deeplob" the first `h-1`, are marked invalid via the returned mask):

* "point"   : r_t = (m_{t+h} - m_t) / m_t                    (handbook definition)
* "fi2010"  : r_t = (mean(m_{t+1..t+h}) - m_t) / m_t         (Ntakaris et al. 2018)
* "deeplob" : r_t = (mean(m_{t+1..t+h}) - mean(m_{t-h+1..t})) / mean(m_{t-h+1..t})
              (Zhang et al. 2019, smoothed both sides)
"""
from __future__ import annotations

import numpy as np

UP, STAT, DOWN = 0, 1, 2


def mid_price(lob: np.ndarray) -> np.ndarray:
    """Mid-price from a (N, 4L) snapshot array ordered [ask_p, ask_v, bid_p, bid_v, ...]."""
    return (lob[:, 0] + lob[:, 2]) / 2.0


def spread(lob: np.ndarray) -> np.ndarray:
    return lob[:, 0] - lob[:, 2]


def _rolling_mean_forward(x: np.ndarray, h: int) -> np.ndarray:
    """out[t] = mean(x[t+1 .. t+h]); NaN where the window runs past the end."""
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    out = np.full(len(x), np.nan)
    n_valid = len(x) - h
    if n_valid > 0:
        t = np.arange(n_valid)
        out[:n_valid] = (c[t + h + 1] - c[t + 1]) / h
    return out


def _rolling_mean_backward(x: np.ndarray, h: int) -> np.ndarray:
    """out[t] = mean(x[t-h+1 .. t]); NaN for t < h-1."""
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    out = np.full(len(x), np.nan)
    t = np.arange(h - 1, len(x))
    out[h - 1:] = (c[t + 1] - c[t + 1 - h]) / h
    return out


def relative_change(mid: np.ndarray, h: int, method: str = "deeplob") -> np.ndarray:
    mid = np.asarray(mid, dtype=np.float64)
    if method == "point":
        out = np.full(len(mid), np.nan)
        out[:-h] = (mid[h:] - mid[:-h]) / mid[:-h]
        return out
    fwd = _rolling_mean_forward(mid, h)
    if method == "fi2010":
        return (fwd - mid) / mid
    if method == "deeplob":
        bwd = _rolling_mean_backward(mid, h)
        return (fwd - bwd) / bwd
    raise ValueError(f"unknown label method {method!r}")


def direction_labels(
    mid: np.ndarray, h: int, alpha: float, method: str = "deeplob"
) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, valid_mask). `alpha` is the relative-change threshold."""
    r = relative_change(mid, h, method)
    valid = ~np.isnan(r)
    y = np.full(len(r), STAT, dtype=np.int64)
    y[valid & (r > alpha)] = UP
    y[valid & (r < -alpha)] = DOWN
    return y, valid


def balanced_alpha(mid: np.ndarray, h: int, method: str = "deeplob", stat_share: float = 1 / 3) -> float:
    """Threshold that puts roughly `stat_share` of valid samples in the stationary class.

    Must be computed on the TRAINING split only and then reused on val/test.
    """
    r = relative_change(mid, h, method)
    r = np.abs(r[~np.isnan(r)])
    return float(np.quantile(r, stat_share))
