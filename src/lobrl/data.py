"""Data: loaders, labels, leakage-safe splits, normalisation, windowed dataset.

Conventions: a snapshot with L levels is a row of 4L numbers ordered per level as
[ask_price, ask_volume, bid_price, bid_volume]; labels are 0 = up, 1 = stationary, 2 = down.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "processed"

# ---------------------------------------------------------------- FI-2010
# (149, N) txt per file: rows 0-39 LOB, 40-143 hand-crafted features,
# 144-148 labels for k = 10, 20, 30, 50, 100 (1 = up, 2 = stat, 3 = down).
# Setup CF_7: train = days 1-7, tests = days 8, 9, 10.
FI_HORIZONS = (10, 20, 30, 50, 100)


def load_fi2010(horizon: int = 10, norm: str = "DecPre"):
    """Return {"train": (lob, y), "day8": ..., "day9": ..., "day10": ...}."""
    def load(name):
        cached = CACHE / f"{name}.npy"
        if not cached.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(cached, np.loadtxt(RAW / "fi2010" / f"{name}.txt", dtype=np.float32).T)
        d = np.load(cached)
        return d[:, :40], d[:, 144 + FI_HORIZONS.index(horizon)].astype(np.int64) - 1

    out = {"train": load(f"Train_Dst_NoAuction_{norm}_CF_7")}
    for i, k in enumerate((7, 8, 9)):
        out[f"day{8 + i}"] = load(f"Test_Dst_NoAuction_{norm}_CF_{k}")
    return out


# ---------------------------------------------------------------- FI-2010 full release, one file per day
# Day 1 = Train_CF_1, day d = Test_CF_{d-1} (built by scripts/download_data.py fi2010_full).
# Every file holds the 5 stocks one after another, always in the same order.
FI_DAYS = range(1, 11)


def fi2010_day(day: int, norm: str = "DecPre") -> np.ndarray:
    """(N, 149) array for one trading day, all 5 stocks."""
    name = "Train_Dst_NoAuction_{}_CF_1" if day == 1 else f"Test_Dst_NoAuction_{{}}_CF_{day - 1}"
    return np.load(CACHE / "fi2010_full" / f"{name.format(norm)}.npy", mmap_mode="r")


def stock_bounds(lob: np.ndarray, jump: float = 0.05) -> np.ndarray:
    """Row offsets [0, b1, .., b4, N] of the stock blocks: the stocks trade at different price
    levels, so a block change shows up as a >5% mid-price jump between consecutive rows."""
    mid = mid_price(lob)
    return np.r_[0, np.flatnonzero(np.abs(np.diff(mid)) / mid[:-1] > jump) + 1, len(mid)]


# ---------------------------------------------------------------- LOBSTER
# Prices are USD * 10_000; empty levels hold +-9999999999.
def load_lobster(ticker: str, levels: int = 10, date: str = "2012-06-21"):
    """Return (lob, messages) for one LOBSTER sample day, with crossed books and halts removed."""
    stem = RAW / "lobster" / f"{ticker}_{date}_34200000_57600000"
    lob = pd.read_csv(f"{stem}_orderbook_{levels}.csv", header=None).to_numpy(np.float64)
    msg = pd.read_csv(f"{stem}_message_{levels}.csv", header=None, usecols=range(6),
                      names=["time", "type", "order_id", "size", "price", "direction"])
    p = lob[:, 0::2]
    p[np.abs(p) >= 9_999_999_999] = np.nan
    lob[:, 0::2] = p / 10_000
    keep = np.isfinite(lob[:, 0]) & np.isfinite(lob[:, 2]) & (lob[:, 0] > lob[:, 2]) & (msg["type"].to_numpy() != 7)
    return lob[keep], msg[keep].reset_index(drop=True)


# ---------------------------------------------------------------- LOBench panel
# Pre-windowed (N, 100, 40), columns [BidP10..1, AskP1..10, BidV10..1, AskV1..10], y in {-1, 0, 1}.
_LOBENCH_ORDER = np.array([c for i in range(1, 11) for c in (9 + i, 29 + i, 10 - i, 30 - i)])


def load_lobench(asset: int):
    """Return dict with x (N, 100, 40) in package order, y, and the dataset's train/val/test indices."""
    z = np.load(RAW / "lobench_panel" / f"asset_{asset:03d}.npz")
    return {"x": z["x"][:, :, _LOBENCH_ORDER], "y": 1 - z["y"].astype(np.int64),
            "train_idx": z["natural_train_idx"], "val_idx": z["val_idx"], "test_idx": z["test_idx"]}


# ---------------------------------------------------------------- labels
def mid_price(lob: np.ndarray) -> np.ndarray:
    return (lob[:, 0] + lob[:, 2]) / 2


def direction_labels(mid: np.ndarray, h: int, alpha: float, method: str = "point"):
    """Return (labels, valid_mask).

    point  : r_t = (m_{t+h} - m_t) / m_t                                  (handbook)
    fi2010 : r_t = (mean m_{t+1..t+h} - m_t) / m_t                        (Ntakaris et al.)
    deeplob: r_t = (mean m_{t+1..t+h} - mean m_{t-h+1..t}) / mean m_{t-h+1..t}  (Zhang et al.)
    """
    m = np.asarray(mid, dtype=np.float64)
    s = pd.Series(m)
    future = s[::-1].rolling(h).mean()[::-1].shift(-1).to_numpy()  # mean of next h
    if method == "point":
        r = (s.shift(-h).to_numpy() - m) / m
    elif method == "fi2010":
        r = (future - m) / m
    elif method == "deeplob":
        past = s.rolling(h).mean().to_numpy()
        r = (future - past) / past
    else:
        raise ValueError(method)
    valid = ~np.isnan(r)
    y = np.ones(len(m), dtype=np.int64)
    y[valid & (r > alpha)] = 0
    y[valid & (r < -alpha)] = 2
    return y, valid


# ---------------------------------------------------------------- splits
def chronological_split(n: int, fractions=(0.7, 0.15, 0.15), purge: int = 0):
    """Consecutive blocks in time; drop `purge` (= window + horizon) samples after each boundary
    so overlapping windows/labels cannot leak across splits."""
    edges = np.round(np.cumsum((0.0, *fractions)) * n).astype(int)
    return [np.arange(edges[i] + (purge if i else 0), edges[i + 1]) for i in range(len(fractions))]


# ---------------------------------------------------------------- normalisation (fit on train only)
def zscore(train: np.ndarray, *others: np.ndarray, mode: str = "feature"):
    """mode="feature": per-column stats (FI-2010/DeepLOB default; can break level ordering).
    mode="global": one mean/std for all prices, one for all volumes (LOBench; keeps ordering)."""
    if mode == "feature":
        mu, sd = train.mean(0), train.std(0) + 1e-8
    elif mode == "global":
        mu, sd = np.empty(train.shape[1]), np.empty(train.shape[1])
        for cols in (np.r_[0:train.shape[1]:4, 2:train.shape[1]:4], np.r_[1:train.shape[1]:4, 3:train.shape[1]:4]):
            mu[cols], sd[cols] = train[:, cols].mean(), train[:, cols].std() + 1e-8
    else:
        raise ValueError(mode)
    return [(a - mu) / sd for a in (train, *others)]


# ---------------------------------------------------------------- windows
class LOBWindows(Dataset):
    """Item t -> (x[t-T+1 : t+1, :4*levels] as (1, T, 4L) tensor, y[t])."""

    def __init__(self, x, y, window=100, levels=10, valid=None):
        self.x = torch.as_tensor(np.ascontiguousarray(x[:, : 4 * levels]), dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.window = window
        ends = np.arange(window - 1, len(y))
        self.ends = ends if valid is None else ends[valid[ends]]

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        t = int(self.ends[i])
        return self.x[t - self.window + 1 : t + 1].unsqueeze(0), self.y[t]
