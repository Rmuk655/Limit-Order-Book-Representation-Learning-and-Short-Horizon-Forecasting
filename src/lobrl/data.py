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
    """Return {"train": (lob, y), "day8": ..., "day9": ..., "day10": ...} from the DeepLOB-repo files.
    Legacy: the training file is stock-major, so use get_fi2010 / fi2010_arrays for experiments."""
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


def minmax(train: np.ndarray, *others: np.ndarray):
    """Per-column min-max scaling with the training rows' min and max."""
    lo, hi = train.min(0), train.max(0)
    return [(a - lo) / (hi - lo + 1e-8) for a in (train, *others)]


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


# ---------------------------------------------------------------- FI-2010 leakage-safe pipeline (progress report §3.1.1)
# All 10 days stacked day by day (stocks in file order inside a day), DecPre prices/volumes and the
# released labels. Splits are by whole days; normalisation is fitted on the training days only; a window
# never crosses a (stock, day) segment, because the files put different stocks and days side by side.
FI_SPLIT = {"train": (1, 2, 3, 4, 5, 6, 7), "val": (8,), "day9": (9,), "day10": (10,)}
FI_NORMS = ("train", "train_global", "released", "released_minmax", "none")


def build_fi2010(path: Path = CACHE / "fi2010.npz") -> Path:
    """Write fi2010.npz: lob (N, 40) DecPre, y (N, 5) released labels for k = 10..100 events,
    stock and day (N,) ids. Needs `python scripts/download_data.py fi2010_full`."""
    parts = []
    for d in FI_DAYS:
        a, b = fi2010_day(d), stock_bounds(fi2010_day(d))
        assert len(b) == 6, f"day {d}: expected 5 stocks"
        parts += [(a[b[s]:b[s + 1]], s + 1, d) for s in range(5)]
    np.savez(path, lob=np.concatenate([p[:, :40] for p, _, _ in parts]),
             y=np.concatenate([p[:, 144:149] for p, _, _ in parts]).astype(np.int8) - 1,
             stock=np.concatenate([np.full(len(p), s, np.int8) for p, s, _ in parts]),
             day=np.concatenate([np.full(len(p), d, np.int8) for p, _, d in parts]))
    return path


def window_ends(segment: np.ndarray, history: int, horizon_rows: int = 0) -> np.ndarray:
    """True where a window of `history` rows ending at that row is usable: it stays inside one segment
    (e.g. FI-2010 stock-day), the row is not the first of its segment (the released label of a segment's
    first row is a placeholder, always stationary), and `horizon_rows` further rows exist in the same segment
    (what happens to released labels whose horizon runs past the segment end is unknown, see the audit)."""
    n, idx = len(segment), np.arange(len(segment))
    change = segment[1:] != segment[:-1]
    first = np.maximum.accumulate(np.where(np.r_[True, change], idx, 0))
    last = np.minimum.accumulate(np.where(np.r_[change, True], idx, n)[::-1])[::-1]
    return (idx - first >= max(history - 1, 1)) & (last - idx >= horizon_rows)


def fi2010_arrays(norm: str = "train", split: dict = FI_SPLIT, fit_stocks=None):
    """{split: (x (n, 40) float32, y (n, 5), stock, day)} with normalisation fitted on split["train"].

    train           : per-column z-score, mean/std of the training days, all stocks pooled (for days 1-8
                      this equals the released ZScore files exactly, see results/data_audit.md)
    train_global    : one mean/std for all prices and one for all volumes (keeps level ordering)
    released        : like "train", but each test day as released (day d uses days 1..d-1 statistics)
    released_minmax : per-column min-max of the training days, each test day from the released MinMax files
    none            : raw DecPre
    fit_stocks      : fit the statistics on these stocks' training rows only (stock-transfer runs)
    """
    path = CACHE / "fi2010.npz"
    z = np.load(path if path.exists() else build_fi2010(path))
    lob, day = z["lob"].astype(np.float64), z["day"]
    tr = np.isin(day, split["train"])
    if fit_stocks is not None:
        tr &= np.isin(z["stock"], fit_stocks)
    if norm not in FI_NORMS:
        raise ValueError(norm)
    if norm == "released_minmax":
        lob = minmax(lob[tr], lob)[1]
    elif norm != "none":
        lob = zscore(lob[tr], lob, mode="global" if norm == "train_global" else "feature")[1]
    if norm in ("released", "released_minmax"):  # rows of day d are stored in that day's file order
        for d in np.setdiff1d(np.unique(day), split["train"]):
            lob[day == d] = fi2010_day(d, "ZScore" if norm == "released" else "MinMax")[:, :40]
    return {name: (lob[m].astype(np.float32), z["y"][m], z["stock"][m], day[m])
            for name, days in split.items() for m in [np.isin(day, days)]}


def class_weights(ds: LOBWindows) -> torch.Tensor:
    """w_k = n / (3 n_k) over the windows of `ds` (progress report Eq. 5); call it on the training windows only."""
    y = ds.y[ds.ends].numpy()
    return torch.tensor(len(y) / (3 * np.bincount(y, minlength=3)), dtype=torch.float32)


def get_fi2010(horizon: int = 10, levels: int = 10, history: int = 100, norm: str = "train",
               batch_size: int = 64, split: dict = FI_SPLIT, label_shift: int = 0, train_stocks=None, **loader_kw):
    """Leakage-safe FI-2010 DataLoaders for every split (train shuffled, the rest in time order) and the
    class weights of the training windows. horizon is in events (1 row = 10 events).

    label_shift = s >= 0 attaches to the window ending at row t the released label stored at row t + s, i.e. the
    label of a *later* row; s = 0 is the released alignment and the only one for reproduction results. Negative
    shifts are not supported. Why s = 1 is of interest: the released label of row t is best explained by the move
    from row t-1 into the rows starting at t (results/data_audit.md section 4), so it overlaps the input window.
    Shifted-label results are a diagnostic, never a reproduction result, and s must not be chosen by score.
    Windows whose label (horizon plus shift) would leave their stock-day are dropped, so a shift cannot move a
    label across a stock or day boundary.

    train_stocks (e.g. (3,)) keeps only those stocks' windows in train and val and fits the normalisation on
    them; the test days keep all 5 stocks (stock-transfer experiment)."""
    from torch.utils.data import DataLoader

    if label_shift < 0:
        raise ValueError("label_shift must be >= 0")
    k = FI_HORIZONS.index(horizon)
    out = {}
    for name, (x, y, stock, day) in fi2010_arrays(norm, split, fit_stocks=train_stocks).items():
        yk = np.roll(y[:, k].astype(np.int64), -label_shift)  # rows that wrapped round are dropped by `valid`
        valid = window_ends(stock.astype(int) * 100 + day, history, horizon // 10 + label_shift)
        if train_stocks is not None and name in ("train", "val"):
            valid &= np.isin(stock, train_stocks)
        out[name] = DataLoader(LOBWindows(x, yk, history, levels, valid=valid), batch_size=batch_size,
                               shuffle=name == "train", **loader_kw)
    out["class_weights"] = class_weights(out["train"].dataset)
    return out
