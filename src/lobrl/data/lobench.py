"""LOBench de-identified 50-stock SZSE panel (Zhong et al. 2025; HF: mythezone/LOBench-A-share-processed).

Each asset_XXX.npz is already windowed: x is (N, 100, 40) float32, "grouped-affine"
normalised, 3-second snapshots, with ready-made chronological indices
(natural_train_idx / val_idx / test_idx). The 50 assets are the natural testbed for
the cross-instrument transfer question (train on some assets, test on unseen ones).

Note: manifest says status "preview_not_for_release" -- treat as provisional.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "lobench_panel"


def _reorder_index(n_levels: int = 10) -> np.ndarray:
    """Map LOBench column order [BidP10..BidP1, AskP1..AskP10, BidV10..BidV1, AskV1..AskV10]
    to the package convention [ask_p, ask_v, bid_p, bid_v] per level."""
    idx = []
    for i in range(1, n_levels + 1):
        idx += [10 + (i - 1), 30 + (i - 1), 10 - i, 30 - i]
    return np.array(idx)


def load_asset(asset: int | str, raw_dir: str | Path = RAW_DIR) -> dict:
    """Return dict with x (N, 100, 40) in package order, y (0=up, 1=stat, 2=down) and split indices."""
    name = asset if isinstance(asset, str) else f"asset_{asset:03d}"
    z = np.load(Path(raw_dir) / f"{name}.npz")
    return {
        "x": z["x"][:, :, _reorder_index()],
        "y": (1 - z["y"].astype(np.int64)),  # LOBench: -1 down, 0 stat, 1 up
        "future_returns": z["future_returns"],
        "day": z["relative_day_id"],
        "seconds": z["seconds_since_midnight"],
        "train_idx": z["natural_train_idx"],
        "balanced_train_idx": z["balanced_train_idx"],
        "val_idx": z["val_idx"],
        "test_idx": z["test_idx"],
    }


def list_assets(raw_dir: str | Path = RAW_DIR) -> list[str]:
    return sorted(p.stem for p in Path(raw_dir).glob("asset_*.npz"))
