"""LOBSTER sample-file loader (NASDAQ, https://lobsterdata.com).

orderbook_{L}.csv : one row per event, columns per level [ask_p, ask_v, bid_p, bid_v],
                    prices in USD * 10_000; empty levels use dummy prices
                    (+-9999999999 for ask/bid).
message_{L}.csv   : time (s after midnight), event type, order id, size, price, direction.
                    Event types: 1 submit, 2 partial cancel, 3 delete, 4 exec visible,
                    5 exec hidden, 6 cross trade, 7 trading halt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "lobster"
MESSAGE_COLS = ["time", "type", "order_id", "size", "price", "direction"]
DUMMY_PRICE = 9_999_999_999


def load_sample(ticker: str, n_levels: int = 10, raw_dir: str | Path = RAW_DIR, date: str = "2012-06-21"):
    """Return (lob, messages): lob is (N, 4*n_levels) float64 in USD / shares."""
    raw_dir = Path(raw_dir)
    stem = f"{ticker}_{date}_34200000_57600000"
    ob = pd.read_csv(raw_dir / f"{stem}_orderbook_{n_levels}.csv", header=None).to_numpy(np.float64)
    msg = pd.read_csv(raw_dir / f"{stem}_message_{n_levels}.csv", header=None, usecols=range(6))
    msg.columns = MESSAGE_COLS

    prices = ob[:, 0::2]
    prices[np.abs(prices) >= DUMMY_PRICE] = np.nan
    ob[:, 0::2] = prices / 10_000.0
    msg["price"] = msg["price"] / 10_000.0
    return ob, msg


def clean(lob: np.ndarray, msg: pd.DataFrame, drop_halts: bool = True):
    """Drop crossed/locked books, missing best quotes and trading-halt messages."""
    keep = np.isfinite(lob[:, 0]) & np.isfinite(lob[:, 2]) & (lob[:, 0] > lob[:, 2])
    if drop_halts:
        keep &= msg["type"].to_numpy() != 7
    return lob[keep], msg.loc[keep].reset_index(drop=True)


def resample_time(lob: np.ndarray, times: np.ndarray, every_s: float = 1.0):
    """Last book state in each `every_s`-second bucket (clock-time sampling).

    Event-time vs clock-time sampling is one of the representation choices studied.
    """
    bucket = np.floor(times / every_s).astype(np.int64)
    last = np.r_[np.flatnonzero(np.diff(bucket)), len(bucket) - 1]
    return lob[last], bucket[last] * every_s
