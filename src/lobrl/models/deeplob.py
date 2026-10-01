"""DeepLOB (Zhang, Zohren & Roberts 2019), PyTorch port of the authors' notebook.

Generalised to any number of levels L: the input width 4L is reduced
4L -> 2L -> L -> 1 by the three conv blocks, so level ablations reuse the same net.
`encode()` exposes the 64-d LSTM state as the learned representation.
"""
from __future__ import annotations

import torch
from torch import nn


def _conv(cin, cout, k, stride=(1, 1), act=None, padding=0):
    return [nn.Conv2d(cin, cout, k, stride=stride, padding=padding), act or nn.LeakyReLU(0.01), nn.BatchNorm2d(cout)]


class DeepLOB(nn.Module):
    def __init__(self, levels: int = 10, n_classes: int = 3, hidden: int = 64):
        super().__init__()
        self.conv1 = nn.Sequential(
            *_conv(1, 32, (1, 2), (1, 2)), *_conv(32, 32, (4, 1)), *_conv(32, 32, (4, 1))
        )
        self.conv2 = nn.Sequential(
            *_conv(32, 32, (1, 2), (1, 2), nn.Tanh()), *_conv(32, 32, (4, 1), act=nn.Tanh()),
            *_conv(32, 32, (4, 1), act=nn.Tanh()),
        )
        self.conv3 = nn.Sequential(
            *_conv(32, 32, (1, levels)), *_conv(32, 32, (4, 1)), *_conv(32, 32, (4, 1))
        )
        self.inp1 = nn.Sequential(*_conv(32, 64, (1, 1), padding="same"), *_conv(64, 64, (3, 1), padding="same"))
        self.inp2 = nn.Sequential(*_conv(32, 64, (1, 1), padding="same"), *_conv(64, 64, (5, 1), padding="same"))
        self.inp3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
                                  *_conv(32, 64, (1, 1), padding="same"))
        self.lstm = nn.LSTM(192, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, T, 4L) -> (B, hidden)."""
        x = self.conv3(self.conv2(self.conv1(x)))
        x = torch.cat([self.inp1(x), self.inp2(x), self.inp3(x)], dim=1)  # (B, 192, T', 1)
        x = x.squeeze(-1).transpose(1, 2)                                   # (B, T', 192)
        out, _ = self.lstm(x)
        return out[:, -1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encode(x))  # logits
