"""Tuned TransLOB: the paper model (lobrl.translob) with configurable architecture and a large-batch training
recipe, run through the same data, model selection (day-8 macro-F1) and test evaluation as lobrl.cnn.run.

Every option defaults to the paper choice, so TunedConfig() builds the paper architecture; only the training
recipe differs (see TunedConfig). Architecture options:
  deltas      append first differences x_t - x_{t-1} of the 40 inputs (80 conv input columns)
  channels    conv features (paper 14); d_model = channels + 1 after the temporal encoding, unless `d_model`
              is set, in which case a Linear(channels + 1, d_model) projection follows
  heads, layers, shared      attention heads; transformer depth; one block reused `layers` times (paper) or
                             `layers` separate blocks
  norm_first  pre-norm blocks (x + MHA(LN(x))) instead of the paper's post-norm, plus a final LayerNorm
  dropout     dropout on attention weights and on the block residual branches (paper: none)
  pool        "flatten" (paper: T*d -> hidden), "last" (final time step only; it sees the whole window through
              the causal attention) or "lastmean" ([last step, time mean])
Training recipe (lobrl.translob_tuned.fit): AdamW with decoupled weight decay, linear warm-up then cosine decay
per step, gradient-norm clipping, optional label smoothing, class-weighted CE as in every other run.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from lobrl.cnn import _batches, _predict, scores
from lobrl.translob import CausalConv1d


@dataclass(frozen=True)
class TunedConfig:
    # data / selection (field names shared with lobrl.cnn.CNNConfig, which run() and summarize() read)
    horizon: int = 10
    levels: int = 10
    history: int = 100
    weighted_loss: bool = True
    seed: int = 0
    norm: str = "train"
    train_stock: int = 0
    model: str = "translob_tuned"
    tag: str = "base"            # experiment name; part of the run folder name
    # architecture (defaults = paper)
    deltas: bool = False
    channels: int = 14
    d_model: int = 0             # 0: channels + 1, no projection
    heads: int = 3
    layers: int = 2
    shared: bool = True
    norm_first: bool = False
    dropout: float = 0.0
    pool: str = "flatten"
    hidden: int = 64
    head_dropout: float = 0.1
    l2: float = 0.0              # paper-style L2 on the hidden layer; the recipe uses weight decay instead
    # training recipe
    lrs: tuple = (1e-3,)
    batch_size: int = 256
    epochs: int = 40
    patience: int = 10
    warmup_epochs: float = 1.0
    weight_decay: float = 0.01
    clip: float = 1.0
    label_smoothing: float = 0.0

    @property
    def pad_time(self):
        return False

    @property
    def name(self):
        return f"{self.tag}_h{self.horizon}_s{self.seed}"


class Block(nn.Module):
    """Causal transformer block, post-norm (paper) or pre-norm, with optional dropout."""

    def __init__(self, d, heads, dropout, norm_first):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)
        self.norm_first = norm_first

    def _sa(self, x, mask):
        return self.drop(self.attn(x, x, x, attn_mask=mask, need_weights=False)[0])

    def forward(self, x, mask):
        if self.norm_first:
            x = x + self._sa(self.norm1(x), mask)
            return x + self.drop(self.mlp(self.norm2(x)))
        x = self.norm1(x + self._sa(x, mask))
        return self.norm2(x + self.drop(self.mlp(x)))


class TunedTransLOB(nn.Module):
    """(B, 1, T, 4L) -> 3 logits; TunedTransLOB(**paper defaults) has the paper's layer structure."""

    def __init__(self, cfg: TunedConfig, n_classes=3):
        super().__init__()
        self.cfg = cfg
        convs, cin = [], 4 * cfg.levels * (2 if cfg.deltas else 1)
        for dil in (1, 2, 4, 8, 16):
            convs += [CausalConv1d(cin, cfg.channels, 2, dil), nn.ReLU()]
            cin = cfg.channels
        self.convs = nn.Sequential(*convs)
        self.norm = nn.LayerNorm(cfg.channels)
        self.register_buffer("position", torch.linspace(-1, 1, cfg.history).view(1, cfg.history, 1))
        d = cfg.d_model or cfg.channels + 1
        self.proj = nn.Linear(cfg.channels + 1, d) if cfg.d_model else nn.Identity()
        n_blocks = 1 if cfg.shared else cfg.layers
        self.blocks = nn.ModuleList(Block(d, cfg.heads, cfg.dropout, cfg.norm_first) for _ in range(n_blocks))
        self.final_norm = nn.LayerNorm(d) if cfg.norm_first else nn.Identity()
        self.register_buffer("mask", torch.ones(cfg.history, cfg.history, dtype=torch.bool).triu(1))
        pooled = {"flatten": cfg.history * d, "last": d, "lastmean": 2 * d}[cfg.pool]
        self.hidden = nn.Linear(pooled, cfg.hidden)
        self.dropout = nn.Dropout(cfg.head_dropout)
        self.fc = nn.Linear(cfg.hidden, n_classes)

    def features(self, x):
        """(B, 1, T, 4L) -> transformer output (B, T, d)."""
        x = x.squeeze(1)                                                         # (B, T, 4L)
        if self.cfg.deltas:
            x = torch.cat([x, torch.diff(x, dim=1, prepend=x[:, :1])], -1)
        h = self.norm(self.convs(x.transpose(1, 2)).transpose(1, 2))
        h = self.proj(torch.cat([h, self.position.expand(len(h), -1, -1)], -1))
        for i in range(self.cfg.layers):
            h = self.blocks[0 if self.cfg.shared else i](h, self.mask)
        return self.final_norm(h)

    def encode(self, x):
        h = self.features(x)
        pooled = {"flatten": lambda: h.flatten(1), "last": lambda: h[:, -1],
                  "lastmean": lambda: torch.cat([h[:, -1], h.mean(1)], 1)}[self.cfg.pool]()
        return F.relu(self.hidden(pooled))

    def forward(self, x):
        return self.fc(self.dropout(self.encode(x)))

    def regularization(self):
        return self.cfg.l2 * self.hidden.weight.pow(2).sum()


def build(cfg):
    return TunedTransLOB(cfg)


def fit(cfg, lr, sets, weights, device):
    """Same contract as lobrl.cnn._fit (best state on day-8 macro-F1, early stopping), with the tuned recipe."""
    torch.manual_seed(cfg.seed)
    model = build(cfg).to(device)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    steps_per_epoch = math.ceil(len(sets["train"][2]) / cfg.batch_size)
    total, warm = cfg.epochs * steps_per_epoch, max(1, int(cfg.warmup_epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    gen = torch.Generator().manual_seed(cfg.seed)
    y_val = sets["val"][1][sets["val"][2]].cpu().numpy()
    best, bad, history = None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        start, total_loss, n = time.perf_counter(), 0.0, 0
        model.train()
        for x, y in _batches(sets["train"], cfg.batch_size, gen):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, weight=weights, label_smoothing=cfg.label_smoothing)
            reported = loss.item()
            (loss + model.regularization()).backward()
            if cfg.clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            sched.step()
            total_loss, n = total_loss + reported * len(y), n + len(y)
        val = scores(y_val, _predict(model, sets["val"]))
        history.append(dict(epoch=epoch, train_loss=total_loss / n, val_macro_f1=val["macro_f1"],
                            val_accuracy=val["accuracy"], seconds=time.perf_counter() - start))
        print(f"  lr={lr:g} epoch {epoch:02d}: loss {total_loss / n:.4f}  val F1 {val['macro_f1']:.4f}  "
              f"acc {val['accuracy']:.4f}  ({history[-1]['seconds']:.0f}s)", flush=True)
        if not math.isfinite(total_loss):
            break
        if best is None or val["macro_f1"] > best["val"]["macro_f1"]:
            best, bad = dict(lr=lr, epoch=epoch, val=val,
                             state={k: v.detach().clone() for k, v in model.state_dict().items()}), 0
        elif (bad := bad + 1) >= cfg.patience:
            break
    return {**best, "history": history}
