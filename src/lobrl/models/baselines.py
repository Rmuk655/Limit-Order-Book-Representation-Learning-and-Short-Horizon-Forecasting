"""Simple neural baselines. All take (B, 1, T, F) input like DeepLOB and expose encode()."""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Flattened window -> MLP (no inductive bias for time or levels)."""

    def __init__(self, window: int, n_features: int, hidden: int = 128, n_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Flatten(), nn.Linear(window * n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.fc = nn.Linear(hidden, n_classes)

    def encode(self, x):
        return self.body(x)

    def forward(self, x):
        return self.fc(self.encode(x))


class LSTMClassifier(nn.Module):
    """Snapshot sequence -> LSTM -> last hidden state."""

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 1, n_classes: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
        self.fc = nn.Linear(hidden, n_classes)

    def encode(self, x):
        out, _ = self.lstm(x.squeeze(1))
        return out[:, -1]

    def forward(self, x):
        return self.fc(self.encode(x))


def build_model(name: str, window: int, levels: int, **kw) -> nn.Module:
    from .deeplob import DeepLOB

    n_features = 4 * levels
    if name == "deeplob":
        return DeepLOB(levels=levels, **kw)
    if name == "mlp":
        return MLP(window, n_features, **kw)
    if name == "lstm":
        return LSTMClassifier(n_features, **kw)
    raise ValueError(f"unknown model {name!r}")
