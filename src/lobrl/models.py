"""Models. All take (B, 1, T, 4L) input and expose encode() -> learned representation."""
from __future__ import annotations

import torch
from torch import nn


def _conv(cin, cout, k, stride=(1, 1), act=None, padding=0):
    return [nn.Conv2d(cin, cout, k, stride=stride, padding=padding), act or nn.LeakyReLU(0.01), nn.BatchNorm2d(cout)]


class DeepLOB(nn.Module):
    """DeepLOB (Zhang, Zohren & Roberts 2019), port of the authors' PyTorch notebook.
    Works for any number of levels L: conv blocks reduce width 4L -> 2L -> L -> 1."""

    def __init__(self, levels=10, n_classes=3, hidden=64):
        super().__init__()
        tanh = nn.Tanh
        self.convs = nn.Sequential(
            *_conv(1, 32, (1, 2), (1, 2)), *_conv(32, 32, (4, 1)), *_conv(32, 32, (4, 1)),
            *_conv(32, 32, (1, 2), (1, 2), tanh()), *_conv(32, 32, (4, 1), act=tanh()), *_conv(32, 32, (4, 1), act=tanh()),
            *_conv(32, 32, (1, levels)), *_conv(32, 32, (4, 1)), *_conv(32, 32, (4, 1)),
        )
        self.inception = nn.ModuleList([
            nn.Sequential(*_conv(32, 64, (1, 1), padding="same"), *_conv(64, 64, (3, 1), padding="same")),
            nn.Sequential(*_conv(32, 64, (1, 1), padding="same"), *_conv(64, 64, (5, 1), padding="same")),
            nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)), *_conv(32, 64, (1, 1), padding="same")),
        ])
        self.lstm = nn.LSTM(192, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_classes)

    def encode(self, x):
        x = self.convs(x)
        x = torch.cat([branch(x) for branch in self.inception], 1).squeeze(-1).transpose(1, 2)  # (B, T', 192)
        return self.lstm(x)[0][:, -1]

    def forward(self, x):
        return self.fc(self.encode(x))


class MLP(nn.Module):
    def __init__(self, window, levels, hidden=128, n_classes=3):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(window * 4 * levels, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.fc = nn.Linear(hidden, n_classes)

    def encode(self, x):
        return self.body(x)

    def forward(self, x):
        return self.fc(self.encode(x))


class LSTMNet(nn.Module):
    def __init__(self, levels, hidden=64, n_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(4 * levels, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_classes)

    def encode(self, x):
        return self.lstm(x.squeeze(1))[0][:, -1]

    def forward(self, x):
        return self.fc(self.encode(x))


def build_model(name, window, levels, **kw):
    return {"deeplob": lambda: DeepLOB(levels, **kw), "mlp": lambda: MLP(window, levels, **kw),
            "lstm": lambda: LSTMNet(levels, **kw)}[name]()
