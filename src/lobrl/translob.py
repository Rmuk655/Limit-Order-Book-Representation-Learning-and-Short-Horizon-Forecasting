"""TransLOB (Wallbridge 2020, "Transformers for limit order books", arXiv:2003.00130), written from the paper.

Architecture (paper §3 and Table 2), input X in R^{T x 40} (T = 100 events, 10 levels x [ask_p, ask_v, bid_p, bid_v]):
  1. five dilated causal Conv1d layers over time, 14 channels, kernel 2, dilations 1, 2, 4, 8, 16, ReLU,
     each filter spanning all 40 input columns ("the full size of the channel filter")      -> (T, 14)
  2. LayerNorm over the 14 features
  3. concatenate a one-dimensional temporal encoding                                        -> (T, 15), d = 15
  4. two iterations of ONE transformer block (weights shared between iterations), each:
       Z   = LayerNorm(MultiHead(X) + X)       masked (causal) self-attention, C = 3 heads of size d/C = 5
       out = LayerNorm(MLP(Z) + Z)             MLP = Linear(15, 60) -> ReLU -> Linear(60, 15), per position
     no dropout inside the blocks
  5. flatten (T * 15) -> Linear(., 64) -> ReLU (with L2 regularisation) -> Dropout(0.1) -> Linear(64, 3)
     (softmax is folded into the cross-entropy loss)
Training (Table 2): Adam (0.9, 0.999), lr 1e-4, batch size 32; the paper trains for 150 epochs.

Details the paper does not pin down, and the choice made here:
  * temporal encoding: a fixed ramp linspace(-1, 1, T) (one scalar per position; the paper only says
    "one-dimensional temporal encoding").
  * attention scale: 1/sqrt(d) with d = 15, as written in the paper's attention formula (not 1/sqrt(d/C)).
  * L2 strength on the 64-unit layer: 0.01 * sum(W^2) added to the loss (the Keras default for "l2"; the paper
    gives no value). Exposed as TransLOB.regularization().
  * causal padding: zeros on the left of each convolution, so output step t only sees inputs <= t.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Conv1d):
    """Conv1d over time that pads only on the left, so the output at step t depends on inputs <= t."""

    def __init__(self, cin, cout, kernel, dilation):
        super().__init__(cin, cout, kernel, dilation=dilation)
        self.left = (kernel - 1) * dilation

    def forward(self, x):                                   # x: (B, C, T)
        return super().forward(F.pad(x, (self.left, 0)))


class MaskedMultiHeadAttention(nn.Module):
    """Paper §3: per head a = 1..C, Q_a = X W^Q_a, K_a = X W^K_a, V_a = X W^V_a with W in R^{d x d/C};
    head_a = softmax(Mask(Q_a K_a^T / sqrt(d))) V_a; MultiHead(X) = concat(head_a) W^O, W^O in R^{d x d}."""

    def __init__(self, d, heads):
        super().__init__()
        assert d % heads == 0
        self.heads, self.dh, self.scale = heads, d // heads, 1 / math.sqrt(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, return_weights=False):              # x: (B, N, d)
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)   # each (B, C, N, d/C)
        scores = q @ k.transpose(-2, -1) * self.scale
        future = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)               # key j > query i
        weights = scores.masked_fill(future, float("-inf")).softmax(-1)
        out = self.out((weights @ v).transpose(1, 2).reshape(b, n, d))
        return (out, weights) if return_weights else out


class TransformerBlock(nn.Module):
    """Post-norm block: Z = LN(MHA(X) + X); out = LN(MLP(Z) + Z), MLP inner size 4d. No dropout."""

    def __init__(self, d, heads):
        super().__init__()
        self.attn = MaskedMultiHeadAttention(d, heads)
        self.norm1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x):
        z = self.norm1(self.attn(x) + x)
        return self.norm2(self.mlp(z) + z)


class TransLOB(nn.Module):
    """(B, 1, T, 4L) -> 3 logits. Same input layout as lobrl.cnn.LOBCNN, so the whole CNN pipeline applies."""

    def __init__(self, levels=10, history=100, channels=14, dilations=(1, 2, 4, 8, 16), heads=3, iterations=2,
                 hidden=64, dropout=0.1, l2=0.01, n_classes=3):
        super().__init__()
        convs, cin = [], 4 * levels
        for dil in dilations:
            convs += [CausalConv1d(cin, channels, 2, dil), nn.ReLU()]
            cin = channels
        self.convs = nn.Sequential(*convs)
        self.norm = nn.LayerNorm(channels)
        self.register_buffer("position", torch.linspace(-1, 1, history).view(1, history, 1))
        d = channels + 1
        self.block = TransformerBlock(d, heads)              # one block, applied `iterations` times (shared weights)
        self.iterations = iterations
        self.hidden = nn.Linear(history * d, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_classes)
        self.l2 = l2

    def features(self, x):
        """(B, 1, T, 4L) -> transformer output (B, T, d)."""
        h = self.convs(x.squeeze(1).transpose(1, 2)).transpose(1, 2)            # (B, T, 14)
        h = self.norm(h)
        h = torch.cat([h, self.position.expand(len(h), -1, -1)], -1)            # (B, T, 15)
        for _ in range(self.iterations):
            h = self.block(h)
        return h

    def encode(self, x):
        return F.relu(self.hidden(self.features(x).flatten(1)))

    def forward(self, x):
        return self.fc(self.dropout(self.encode(x)))

    def regularization(self):
        """L2 penalty on the 64-unit layer's weights, added to the training loss."""
        return self.l2 * self.hidden.weight.pow(2).sum()
