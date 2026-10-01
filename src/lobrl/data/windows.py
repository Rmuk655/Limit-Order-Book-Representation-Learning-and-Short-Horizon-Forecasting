"""PyTorch dataset that turns a snapshot stream into (window, label) pairs."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class LOBWindowDataset(Dataset):
    """Sample i is X[t-T+1 : t+1, :4*levels] with label y[t], for valid t >= T-1.

    Returned tensor shape is (1, T, 4*levels) -- the "image" layout DeepLOB expects;
    sequence models can squeeze the channel dim.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, window: int = 100, levels: int = 10,
                 valid: np.ndarray | None = None):
        self.x = torch.as_tensor(np.ascontiguousarray(x[:, : 4 * levels]), dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.window = window
        ends = np.arange(window - 1, len(y))
        if valid is not None:
            ends = ends[valid[ends]]
        self.ends = torch.as_tensor(ends)

    def __len__(self) -> int:
        return len(self.ends)

    def __getitem__(self, i: int):
        t = int(self.ends[i])
        return self.x[t - self.window + 1 : t + 1].unsqueeze(0), self.y[t]
