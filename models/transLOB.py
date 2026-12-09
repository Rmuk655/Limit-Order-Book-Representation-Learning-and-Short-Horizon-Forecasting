#!/usr/bin/env python3
"""
Tuned TransLOB on FI-2010: transLOB.py with a modified architecture and training recipe. Everything else
(data, splits, normalisation, class weights, checkpoint selection on day-8 macro-F1, evaluation, the
--experiment sweeps, Integrated Gradients, CSV tables) is copied unchanged from transLOB.py, so results are
directly comparable with transLOB.py, cnn.py, deepLOB.py, mlp.py and ofi.py.

The configuration was chosen by short screening runs (CNN/scripts/tune_translob.py: 8 epochs, seed 0,
h = 10 and 50, ranked on validation day 8 only; see CNN/results/tables/translob_tuning.md).

What differs from transLOB.py
-----------------------------
* Model (TunedTransLOB):
  - inputs: the 40 LOB columns plus their first differences x_t - x_(t-1) (80 conv input columns)
  - wider: 32 conv features (paper 14), Linear(33, 64) projection -> d = 64, 4 heads (paper d = 15, 3 heads)
  - pre-norm blocks (x + MHA(LN(x)), x + MLP(LN(x))) and a final LayerNorm (paper: post-norm)
  - head: [last time step, time mean] of the transformer output -> Linear(128, 64) -> ReLU -> Dropout(0.1)
    -> Linear(64, 3), instead of flattening all T x d values (paper: Linear(T * 15, 64), 96k weights)
  - unchanged: five dilated causal convs (kernel 2, dilations 1-16, ReLU) -> LayerNorm -> linspace(-1, 1, T)
    temporal encoding; causal multi-head attention; one block applied twice with shared weights
  - 74,275 parameters at 10 levels, T = 100 (paper 101,940)
* Training (_fit): AdamW, lr 1e-3, weight decay 0.01 on weight matrices (no L2 penalty on the head),
  batch 256, 1-epoch linear warm-up then per-step cosine decay over --epochs, gradient-norm clipping at 1.
  Defaults: 30 epochs, early stopping after 8 epochs without a better day-8 macro-F1.
* Run folders are named translob_tuned_..., default output folder translob_tuned_results.

* Attention maps (--experiment attention, TransLOB only): the self-attention probabilities of the trained
  default-setting models on the Integrated-Gradients windows -> translob_tuned_results/attention/<setting>/
  (attention_maps.npz, attention_lags.csv, attention_summary.csv, attention_maps_test.png).

Usage (run from the repository root)
-----
    python transLOB.py                                        # default: h=10, 10 levels, T=100, weighted CE
    python transLOB.py --experiment horizon                   # 5 horizons x 3 seeds
    python transLOB.py --experiment horizon imbalance normalisation
    python transLOB.py --experiment ig                        # Integrated Gradients on the default setting
    python transLOB.py --experiment attention                 # attention maps on the default setting
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path("IndividualBenchmarkDatasetsComplete")
CACHE = Path(".lob_cache") / "fi2010.npz"
OUT = Path("translob_tuned_results")


# ================================================================ data (lobrl.data, local files)
# (149, N) txt per stock-day: rows 0-39 LOB, 40-143 hand-crafted features,
# 144-148 labels for k = 10, 20, 30, 50, 100 events (1 = up, 2 = stat, 3 = down).
FI_HORIZONS = (10, 20, 30, 50, 100)
FI_DAYS = range(1, 11)
FI_STOCKS = (1, 2, 3, 4, 5)
FI_SPLIT = {"train": (1, 2, 3, 4, 5, 6, 7), "val": (8,), "day9": (9,), "day10": (10,)}
FI_NORMS = ("train", "train_global", "released", "released_minmax", "none")


def _day_file(release, stock, day):
    """Day 1 = Training/Day 0 (Train_CF_1); day d >= 2 = Testing/Day d-2 (Test_CF_{d-1})."""
    folder = ("Training", "Day 0") if day == 1 else ("Testing", f"Day {day - 2}")
    return DATA_DIR / release / folder[0] / folder[1] / f"stock{stock}.txt"


def _read_rows(path, rows):
    wanted, last, found = set(rows), max(rows), {}
    with path.open("r", encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i in wanted:
                found[i] = np.array(line.split(), dtype=np.float64)
            if i == last:
                break
    if len(found) != len(wanted):
        raise ValueError(f"missing rows in {path}")
    return np.stack([found[r] for r in rows], axis=1)


def build_fi2010(path: Path = CACHE) -> Path:
    """Write fi2010.npz: lob (N, 40) DecPre, y (N, 5) released labels for k = 10..100 events, stock and day
    (N,) ids; day by day, stocks 1-5 inside a day (the order of lobrl's data/processed/fi2010.npz)."""
    parts = []
    for d in FI_DAYS:
        for s in FI_STOCKS:
            a = _read_rows(_day_file("DecPre", s, d), list(range(40)) + list(range(144, 149)))
            if not np.isin(a[:, 40:], (1, 2, 3)).all() or not (a[:, 0] > a[:, 2]).all():
                raise ValueError(f"unexpected labels or crossed book in stock {s} day {d}")
            parts.append((a, s, d))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, lob=np.concatenate([p[:, :40] for p, _, _ in parts]),
             y=np.concatenate([p[:, 40:45] for p, _, _ in parts]).astype(np.int8) - 1,
             stock=np.concatenate([np.full(len(p), s, np.int8) for p, s, _ in parts]),
             day=np.concatenate([np.full(len(p), d, np.int8) for p, _, d in parts]))
    return path


@lru_cache(maxsize=None)
def fi2010_day(day: int, norm: str = "ZScore") -> np.ndarray:
    """(N, 40) released LOB columns of one day, stocks 1-5 one after another (the day file's order)."""
    return np.concatenate([_read_rows(_day_file(norm, s, day), list(range(40))) for s in FI_STOCKS])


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


def window_ends(segment: np.ndarray, history: int, horizon_rows: int = 0) -> np.ndarray:
    """True where a window of `history` rows ending at that row is usable: it stays inside one segment
    (FI-2010 stock-day), the row is not the first of its segment (the released label of a segment's
    first row is a placeholder, always stationary), and `horizon_rows` further rows exist in the same segment."""
    n, idx = len(segment), np.arange(len(segment))
    change = segment[1:] != segment[:-1]
    first = np.maximum.accumulate(np.where(np.r_[True, change], idx, 0))
    last = np.minimum.accumulate(np.where(np.r_[change, True], idx, n)[::-1])[::-1]
    return (idx - first >= max(history - 1, 1)) & (last - idx >= horizon_rows)


def fi2010_arrays(norm: str = "train", split: dict = FI_SPLIT, fit_stocks=None):
    """{split: (x (n, 40) float32, y (n, 5), stock, day)} with normalisation fitted on split["train"].

    train           : per-column z-score, mean/std of the training days, all stocks pooled
    train_global    : one mean/std for all prices and one for all volumes (keeps level ordering)
    released        : like "train", but each test day as released (day d uses days 1..d-1 statistics)
    released_minmax : per-column min-max of the training days, each test day from the released MinMax files
    none            : raw DecPre
    fit_stocks      : fit the statistics on these stocks' training rows only (stock-transfer runs)
    """
    z = np.load(CACHE if CACHE.exists() else build_fi2010(CACHE))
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
            lob[day == d] = fi2010_day(int(d), "ZScore" if norm == "released" else "MinMax")[:, :40]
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
    label_shift = s >= 0 attaches the released label of row t + s (diagnostic only; 0 = released alignment).
    train_stocks keeps only those stocks' windows in train and val and fits the normalisation on them;
    the test days keep all 5 stocks (stock-transfer experiment)."""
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


# ================================================================ features / metrics (lobrl.features, lobrl.metrics)
def last_move(lob: np.ndarray, segment: np.ndarray | None = None) -> np.ndarray:
    """No-learning baseline: class of the last mid-price change m_t - m_{t-1} (0 = up, 1 = stationary, 2 = down).
    Uses rows t-1 and t only; stationary on the first row of every segment (no previous row)."""
    d = np.r_[0.0, np.diff((lob[:, 0] + lob[:, 2]) / 2)]
    if segment is not None:
        d[np.r_[True, segment[1:] != segment[:-1]]] = 0
    return np.where(d > 0, 0, np.where(d < 0, 2, 1))


def classification_scores(y, p) -> dict:
    """Accuracy, macro precision/recall/F1, MCC, per-class recall (up, stationary, down) and the confusion matrix."""
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], average="macro", zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    return {"accuracy": accuracy_score(y, p), "macro_precision": prec, "macro_recall": rec, "macro_f1": f1,
            "mcc": matthews_corrcoef(y, p), "recall_per_class": (cm.diagonal() / np.maximum(cm.sum(1), 1)).tolist(),
            "confusion": cm.tolist()}


# ================================================================ model (tuned; see the header)
# Kept from the paper model: the temporal encoding is a fixed ramp linspace(-1, 1, T) (one scalar per position),
# and every convolution pads zeros on the left only, so output step t only sees inputs <= t. Attention is
# torch's nn.MultiheadAttention (scale 1/sqrt(d_model / heads) = 1/4); regularisation is AdamW weight decay on
# the weight matrices (no extra L2 term in the loss).
class CausalConv1d(nn.Conv1d):
    """Conv1d over time that pads only on the left, so the output at step t depends on inputs <= t."""

    def __init__(self, cin, cout, kernel, dilation):
        super().__init__(cin, cout, kernel, dilation=dilation)
        self.left = (kernel - 1) * dilation

    def forward(self, x):                                   # x: (B, C, T)
        return super().forward(F.pad(x, (self.left, 0)))


class Block(nn.Module):
    """Pre-norm causal transformer block: x + MHA(LN(x)), then x + MLP(LN(x)), MLP inner size 4d. No dropout."""

    def __init__(self, d, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))

    def forward(self, x, mask, return_attention=False):
        """return_attention=True also returns the attention probabilities (B, heads, T, T) of this pass
        (same output; used only by the attention-map analysis)."""
        h = self.norm1(x)
        a, w = self.attn(h, h, h, attn_mask=mask, need_weights=return_attention, average_attn_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return (x, w) if return_attention else x


class TunedTransLOB(nn.Module):
    """(B, 1, T, 4L) -> 3 logits. Same input layout as the CNN, so the whole pipeline applies."""

    def __init__(self, levels=10, history=100, channels=32, d_model=64, heads=4, dilations=(1, 2, 4, 8, 16),
                 iterations=2, hidden=64, dropout=0.1, n_classes=3):
        super().__init__()
        convs, cin = [], 2 * 4 * levels                       # LOB columns and their first differences
        for dil in dilations:
            convs += [CausalConv1d(cin, channels, 2, dil), nn.ReLU()]
            cin = channels
        self.convs = nn.Sequential(*convs)
        self.norm = nn.LayerNorm(channels)
        self.register_buffer("position", torch.linspace(-1, 1, history).view(1, history, 1))
        self.proj = nn.Linear(channels + 1, d_model)
        self.block = Block(d_model, heads)                    # one block, applied `iterations` times (shared weights)
        self.iterations = iterations
        self.final_norm = nn.LayerNorm(d_model)
        self.register_buffer("mask", torch.ones(history, history, dtype=torch.bool).triu(1))   # key j > query i
        self.hidden = nn.Linear(2 * d_model, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def features(self, x, return_attention=False):
        """(B, 1, T, 4L) -> transformer output (B, T, d_model); with return_attention=True also the list of
        attention probabilities (B, heads, T, T), one per pass of the shared block."""
        x = x.squeeze(1)                                                          # (B, T, 4L)
        x = torch.cat([x, torch.diff(x, dim=1, prepend=x[:, :1])], -1)           # (B, T, 8L)
        h = self.norm(self.convs(x.transpose(1, 2)).transpose(1, 2))             # (B, T, channels)
        h = self.proj(torch.cat([h, self.position.expand(len(h), -1, -1)], -1))  # (B, T, d_model)
        maps = []
        for _ in range(self.iterations):
            if return_attention:
                h, w = self.block(h, self.mask, return_attention=True)
                maps.append(w)
            else:
                h = self.block(h, self.mask)
        h = self.final_norm(h)
        return (h, maps) if return_attention else h

    def encode(self, x):
        h = self.features(x)
        return F.relu(self.hidden(torch.cat([h[:, -1], h.mean(1)], 1)))

    def forward(self, x):
        return self.fc(self.dropout(self.encode(x)))


# ================================================================ experiment (lobrl.cnn, unchanged)
# The shared pipeline records pad_time (a CNN option; TransLOB ignores it) and stores the model's test
# scores under the key "cnn" in metrics.json, exactly as lobrl.cnn.run did for TransLOB runs.
MIN_UNPADDED_HISTORY = 19
@dataclass(frozen=True)
class CNNConfig:
    """lobrl.cnn.CNNConfig with the tuned TransLOB defaults: batch 256, lr 1e-3, 30 epochs, patience 8."""
    horizon: int = 10            # events: 10, 20, 30, 50, 100
    levels: int = 10             # LOB depth 1..10
    history: int = 100           # window length T
    weighted_loss: bool = True   # class-weighted CE (progress report Eq. 5) or plain CE
    seed: int = 0
    lrs: tuple = (1e-3,)         # several values -> best on validation macro-F1
    batch_size: int = 256
    epochs: int = 30
    patience: int = 8            # early stopping on validation macro-F1
    channels: int = 32           # record only: TunedTransLOB's conv width (build_model uses the model default)
    norm: str = "train"          # FI_NORMS
    train_stock: int = 0         # 1..5: train/validate on that stock only (test on all 5); 0 = all stocks
    model: str = "translob_tuned"
    warmup_epochs: float = 1.0   # linear warm-up, then cosine decay to 0 at `epochs`
    weight_decay: float = 0.01   # AdamW, weight matrices only
    clip: float = 1.0            # gradient-norm clipping
    holdout_stock: int = 0       # 1..5: train/validate on the other four stocks (leave-one-stock-out)

    @property
    def pad_time(self):
        return self.history < MIN_UNPADDED_HISTORY

    @property
    def name(self):
        return ((f"{self.model}_" if self.model != "cnn" else "")
                + f"h{self.horizon}_L{self.levels}_T{self.history}_{'wce' if self.weighted_loss else 'ce'}"
                + (f"_{self.norm}" if self.norm != "train" else "")
                + (f"_tr{self.train_stock}" if self.train_stock else "")
                + (f"_ho{self.holdout_stock}" if self.holdout_stock else "") + f"_s{self.seed}")

    @property
    def train_stocks(self):
        """Stocks used for training, validation and the normalisation statistics (None = all five)."""
        if self.train_stock:
            return (self.train_stock,)
        if self.holdout_stock:
            return tuple(s for s in FI_STOCKS if s != self.holdout_stock)
        return None


def build_model(cfg):
    return TunedTransLOB(cfg.levels, cfg.history)


def _on_device(ds, device):
    """Windows of a shared LOBWindows dataset, gathered on the device (same windows and labels as its __getitem__)."""
    return (ds.x.to(device), ds.y.to(device), torch.as_tensor(ds.ends, device=device),
            torch.arange(-ds.window + 1, 1, device=device))


def _batches(data, batch_size, generator=None):
    x, y, ends, offsets = data
    order = torch.arange(len(ends)) if generator is None else torch.randperm(len(ends), generator=generator)
    for i in range(0, len(order), batch_size):
        t = ends[order[i:i + batch_size].to(ends.device)]
        yield x[t[:, None] + offsets].unsqueeze(1), y[t]


@torch.no_grad()
def _predict(model, data, batch_size=1024):
    model.eval()
    return torch.cat([model(x).float().cpu() for x, _ in _batches(data, batch_size)]).numpy()


def scores(y, logits):
    """classification_scores plus macro one-vs-rest ROC-AUC and directional AUC (actual up/down only,
    score P(up) - P(down)); the AUCs are NaN when a class is missing."""
    prob = torch.softmax(torch.as_tensor(logits), 1).numpy()
    out = classification_scores(y, prob.argmax(1))
    full, d = len(np.unique(y)) == 3, y != 1
    out["roc_auc_ovr"] = roc_auc_score(y, prob, multi_class="ovr", labels=[0, 1, 2]) if full else float("nan")
    out["directional_auc"] = roc_auc_score(y[d] == 0, prob[d, 0] - prob[d, 2]) if full else float("nan")
    return out


def _fit(cfg, lr, sets, weights, device):
    """Best state on day-8 macro-F1 with early stopping (as transLOB.py), trained with AdamW, warm-up + cosine
    decay per step and gradient clipping."""
    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(device)
    params = list(model.parameters())
    opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim >= 2], "weight_decay": cfg.weight_decay},
                             {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}], lr=lr)
    steps_per_epoch = math.ceil(len(sets["train"][2]) / cfg.batch_size)
    total, warm = cfg.epochs * steps_per_epoch, max(1, int(cfg.warmup_epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    gen = torch.Generator().manual_seed(cfg.seed)
    y_val = sets["val"][1][sets["val"][2]].cpu().numpy()
    best, bad, history = None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        start, model_loss, n = time.perf_counter(), 0.0, 0
        model.train()
        for x, y in _batches(sets["train"], cfg.batch_size, gen):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg.clip)
            opt.step()
            sched.step()
            model_loss, n = model_loss + loss.item() * len(y), n + len(y)
        val = scores(y_val, _predict(model, sets["val"]))
        history.append(dict(epoch=epoch, train_loss=model_loss / n, val_macro_f1=val["macro_f1"],
                            val_accuracy=val["accuracy"], seconds=time.perf_counter() - start))
        print(f"  lr={lr:g} epoch {epoch:02d}: loss {model_loss / n:.4f}  val F1 {val['macro_f1']:.4f}  "
              f"acc {val['accuracy']:.4f}  ({history[-1]['seconds']:.0f}s)", flush=True)
        if best is None or val["macro_f1"] > best["val"]["macro_f1"]:
            best, bad = dict(lr=lr, epoch=epoch, val=val, state={k: v.detach().clone() for k, v in model.state_dict().items()}), 0
        elif (bad := bad + 1) >= cfg.patience:
            break
    return {**best, "history": history}


@torch.no_grad()
def latency_ms(model, cfg, device, runs=200):
    """Median wall time of one forward pass on a single window (batch 1), in milliseconds."""
    model.eval()
    x = torch.randn(1, 1, cfg.history, 4 * cfg.levels, device=device)
    times = []
    for i in range(runs + 20):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= 20:
            times.append(time.perf_counter() - start)
    return 1e3 * float(np.median(times))


def _short(s):
    return {k: s[k] for k in ("accuracy", "macro_f1", "mcc")}


def run(cfg=CNNConfig(), out=OUT, device=None):
    """Train (one model per learning rate, best kept on day-8 macro-F1), then evaluate days 9 and 10 once.
    Writes out/<cfg.name>/metrics.json, best.pt and predictions.npz; an existing metrics.json is returned
    without retraining."""
    path = out / cfg.name
    if (path / "metrics.json").exists():
        return json.loads((path / "metrics.json").read_text())
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"{cfg.name} on {device}", flush=True)
    data = get_fi2010(cfg.horizon, cfg.levels, cfg.history, norm=cfg.norm, batch_size=cfg.batch_size,
                      train_stocks=cfg.train_stocks)
    sets = {k: _on_device(data[k].dataset, device) for k in ("train", "val", "day9", "day10")}
    weights = data["class_weights"].to(device) if cfg.weighted_loss else None
    fits = [_fit(cfg, lr, sets, weights, device) for lr in cfg.lrs]
    best = max(fits, key=lambda f: f["val"]["macro_f1"])
    model = build_model(cfg).to(device)
    model.load_state_dict(best["state"])

    train_ds = data["train"].dataset
    majority = int(np.bincount(train_ds.y[train_ds.ends].numpy(), minlength=3).argmax())
    raw = fi2010_arrays("none")  # same rows as the loader's splits; raw prices for the last-move baseline
    test, saved = {}, {}
    for day in ("day9", "day10"):
        ends = data[day].dataset.ends
        y = data[day].dataset.y[ends].numpy()
        logits = _predict(model, sets[day])
        lob, _, stock, d = raw[day]
        move = last_move(lob, stock.astype(int) * 100 + d)[ends]
        stock = stock[ends]
        test[day] = dict(
            windows=len(y), cnn=scores(y, logits), last_move=classification_scores(y, move),
            majority=classification_scores(y, np.full_like(y, majority)),
            per_stock={int(s): dict(cnn=_short(scores(y[m], logits[m])), last_move=_short(classification_scores(y[m], move[m])))
                       for s in np.unique(stock) for m in [stock == s]})
        saved.update({f"y_{day}": y, f"logits_{day}": logits, f"stock_{day}": stock})
        print(f"  {day}: Tuned TransLOB F1 {test[day]['cnn']['macro_f1']:.4f}  MCC {test[day]['cnn']['mcc']:.4f}  | "
              f"last-move F1 {test[day]['last_move']['macro_f1']:.4f}", flush=True)

    path.mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], path / "best.pt")
    np.savez(path / "predictions.npz", **saved)
    result = dict(config={**asdict(cfg), "pad_time": cfg.pad_time}, lr=best["lr"], best_epoch=best["epoch"],
                  val=best["val"], val_by_lr={f["lr"]: f["val"]["macro_f1"] for f in fits}, history=best["history"],
                  test=test, parameters=sum(p.numel() for p in model.parameters()),
                  latency_ms=latency_ms(model, cfg, device), device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu")
    (path / "metrics.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def load_checkpoint(run_dir, device="cpu"):
    """(model in eval mode, CNNConfig) from a run folder's best.pt + metrics.json, e.g. for Integrated Gradients."""
    run_dir = Path(run_dir)
    c = json.loads((run_dir / "metrics.json").read_text())["config"]
    c.pop("pad_time", None)
    cfg = CNNConfig(**{**c, "lrs": tuple(c["lrs"])})
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    return model.eval(), cfg


def summarize(out=OUT):
    """One row per run (test days averaged), then mean and std over seeds per condition -> out/summary.csv."""
    rows = []
    for f in sorted(out.glob("*/metrics.json")):
        r = json.loads(f.read_text())
        c, t = r["config"], r["test"]
        row = {k: c.get(k, d) for k, d in (("model", "cnn"), ("horizon", None), ("levels", None), ("history", None),
                                           ("weighted_loss", None), ("norm", "train"), ("train_stock", 0), ("holdout_stock", 0), ("seed", None))}
        for m in ("accuracy", "macro_f1", "mcc", "roc_auc_ovr", "directional_auc"):
            row[m] = np.mean([t[d]["cnn"][m] for d in t])
        for m in ("macro_f1", "mcc"):
            row[f"last_move_{m}"] = np.mean([t[d]["last_move"][m] for d in t])
        rows.append({**row, "parameters": r["parameters"], "latency_ms": r["latency_ms"], "best_epoch": r["best_epoch"]})
    if not rows:
        raise FileNotFoundError(f"No tuned TransLOB runs under {out}")
    runs = pd.DataFrame(rows)
    keys = [k for k in ("model", "horizon", "levels", "history", "weighted_loss", "norm", "train_stock",
                    "holdout_stock")
            if k in runs]
    summary = runs.drop(columns="seed").groupby(keys).agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "seeds", runs.groupby(keys).size())
    summary = summary.reset_index()
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    return summary


# ================================================================ added: sweeps and CSV tables (evaluation only)
DEPTHS = (1, 2, 3, 5, 10)
HISTORIES = (10, 20, 50, 100)
EXPERIMENTS = ("default", "depth", "history", "horizon", "imbalance", "normalisation", "transfer", "loso", "ig",
               "attention")
POST_HOC = ("ig", "attention")   # run after the sweeps, on the base-setting models of every seed
MODEL_NAME = "TransLOB (tuned)"
RESULT_COLUMNS = ["Horizon h", "Accuracy (%)", "Macro F1-score (%)", "MCC", "Macro Precision (%)",
                  "Macro Recall (%)", "ROC-AUC (macro OvR)", "Directional ROC-AUC"]
METRICS = RESULT_COLUMNS[1:]


def experiment_configs(name, base, seeds):
    if name == "default":
        settings = [base]
    elif name == "depth":
        settings = [replace(base, levels=v) for v in DEPTHS]
    elif name == "history":
        settings = [replace(base, history=v) for v in HISTORIES]
    elif name == "horizon":
        settings = [replace(base, horizon=v) for v in FI_HORIZONS]
    elif name == "imbalance":
        settings = [replace(base, weighted_loss=w) for w in (True, False)]
    elif name == "normalisation":
        settings = [base] + [replace(base, norm=n) for n in FI_NORMS if n != base.norm]
    elif name == "transfer":
        settings = [replace(base, train_stock=k) for k in FI_STOCKS]
    elif name == "loso":  # leave one stock out: train on the other four, test on all five
        settings = [replace(base, holdout_stock=k) for k in FI_STOCKS]
    else:
        raise ValueError(name)
    return [replace(c, seed=s) for c in settings for s in seeds]


def load_predictions(cfg, out):
    """Test-day predictions of a finished run (recomputed from best.pt for runs made before this file)."""
    path = out / cfg.name / "predictions.npz"
    if not path.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_checkpoint(out / cfg.name, device)
        data = get_fi2010(cfg.horizon, cfg.levels, cfg.history, norm=cfg.norm, batch_size=cfg.batch_size,
                          train_stocks=cfg.train_stocks)
        raw = fi2010_arrays("none")
        saved = {}
        for day in ("day9", "day10"):
            ds = data[day].dataset
            saved.update({f"y_{day}": ds.y[ds.ends].numpy(), f"stock_{day}": raw[day][2][ds.ends],
                          f"logits_{day}": _predict(model, _on_device(ds, device))})
        np.savez(path, **saved)
    return np.load(path)


def score_row(y, logits):
    s = scores(y, logits)
    return {"Accuracy (%)": 100 * s["accuracy"], "Macro F1-score (%)": 100 * s["macro_f1"], "MCC": s["mcc"],
            "Macro Precision (%)": 100 * s["macro_precision"], "Macro Recall (%)": 100 * s["macro_recall"],
            "ROC-AUC (macro OvR)": s["roc_auc_ovr"], "Directional ROC-AUC": s["directional_auc"]}


def run_rows(experiment, cfg, result, out):
    p = load_predictions(cfg, out)
    y = {d: p[f"y_{d}"] for d in ("day9", "day10")}
    logits = {d: p[f"logits_{d}"] for d in ("day9", "day10")}
    stock = {d: p[f"stock_{d}"] for d in ("day9", "day10")}
    common = {"Experiment": experiment, "Model": MODEL_NAME, "Train stocks": "+".join(map(str, cfg.train_stocks)) if cfg.train_stocks else "pooled",
              "Held-out stock": cfg.holdout_stock or "",
              "Levels N": cfg.levels, "History T": cfg.history, "Horizon h": cfg.horizon,
              "Loss": "Weighted CE" if cfg.weighted_loss else "Standard CE", "Normalisation": cfg.norm,
              "Seed": cfg.seed, "LR": result["lr"], "Best epoch": result["best_epoch"],
              "Val macro F1 (%)": 100 * result["val"]["macro_f1"], "Params": result["parameters"],
              "Latency (ms)": result["latency_ms"]}
    all_y, all_l, all_s = (np.concatenate([v["day9"], v["day10"]]) for v in (y, logits, stock))
    groups = [("overall", "all", "9-10", all_y, all_l)]
    groups += [("day", "all", d[3:], y[d], logits[d]) for d in ("day9", "day10")]
    groups += [("stock", str(s), "9-10", all_y[all_s == s], all_l[all_s == s]) for s in FI_STOCKS]
    return [{**common, "Breakdown": b, "Test stocks": ts, "Test days": td, "Test samples": len(yy), **score_row(yy, ll)}
            for b, ts, td, yy, ll in groups]


def setting_label(row):
    return {"default": "default", "depth": f"N = {row['Levels N']}", "history": f"T = {row['History T']}",
            "horizon": f"h = {row['Horizon h']}", "imbalance": row["Loss"], "normalisation": row["Normalisation"],
            "transfer": f"train on stock {row['Train stocks']}",
            "loso": f"hold out stock {row['Held-out stock']}"}[row["Experiment"]]


def results_table(results):
    """Reported columns only, mean +/- std over seeds; all stocks together, then each test stock."""
    rows = results[results["Breakdown"].isin(("overall", "stock"))]
    keys = ["Experiment", "Train stocks", "Held-out stock", "Levels N", "History T", "Horizon h", "Loss",
            "Normalisation", "Test stocks"]
    grouped = rows.groupby(keys, sort=False)[METRICS]
    mean, std, count = grouped.mean().reset_index(), grouped.std().reset_index(), grouped.size().values
    table = pd.DataFrame({"Experiment": mean["Experiment"], "Setting": mean.apply(setting_label, axis=1),
                          "Test stock": mean["Test stocks"], "Horizon h": mean["Horizon h"]})
    for metric in METRICS:
        digits = 3 if metric in ("MCC", "ROC-AUC (macro OvR)", "Directional ROC-AUC") else 2
        table[metric] = [f"{m:.{digits}f} ± {s:.{digits}f}" if n > 1 else f"{m:.{digits}f}"
                         for m, s, n in zip(mean[metric], std[metric].fillna(0), count)]
    return table


# ================================================================ experiment 8: Integrated Gradients
# Same method as the team's CNN analysis (CNN/scripts/integrated_gradients_cnn.py), for every model:
#   attribution(x) = (x - x0) * mean over alpha of d logit_c(x0 + alpha (x - x0)) / dx   (Sundararajan et al. 2017)
#   baseline x0 = 0 = the training-mean book (inputs are z-scored on the training days); c = the predicted class;
#   32-point midpoint rule; 8000 random windows per split drawn with numpy default_rng(horizon) in the order
#   val, day9, day10, so every model and seed is explained on the same windows. Completeness check: the
#   attributions of a window should add up to logit_c(x) - logit_c(x0); the median relative error is reported.
# Shares: mean |attribution| over windows, summed over a group of inputs, as a share of the total (test =
# days 9 and 10 averaged). Groups: each level (its 4 columns), each lag (0 = newest snapshot), each field
# (ask/bid price/volume) and level x lag-block cells (the lag blocks of the team's heatmap).
IG_SPLITS = ("val", "day9", "day10")
IG_WINDOWS, IG_STEPS, IG_BATCH = 8000, 32, 500
HEAT_LAGS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 14), (15, 19), (20, 29), (30, 49), (50, 99))
IG_FIELDS = ("ask price", "ask volume", "bid price", "bid volume")


def ig_indices(lengths, horizon, windows=IG_WINDOWS):
    """Sorted random window indices per split (the team's sampling, so the same windows for every model)."""
    rng = np.random.default_rng(horizon)
    return {s: np.sort(rng.choice(lengths[s], min(windows, lengths[s]), replace=False)) for s in IG_SPLITS}


def integrated_gradients(forward, x, steps=IG_STEPS):
    """forward maps (B, T, F) windows to logits. Returns attributions (B, T, F) and the completeness gap."""
    with torch.no_grad():
        target = forward(x).argmax(1)
    base = torch.zeros_like(x)
    grads = torch.zeros_like(x)
    for k in range(steps):
        a = (k + 0.5) / steps
        xi = (base + a * (x - base)).requires_grad_(True)
        out = forward(xi).gather(1, target[:, None]).sum()
        grads += torch.autograd.grad(out, xi)[0]
    attr = (x - base) * grads / steps
    with torch.no_grad():
        gap = forward(x).gather(1, target[:, None])[:, 0] - forward(base).gather(1, target[:, None])[:, 0]
    return attr, gap


def ig_map(forward, X, ends, history, batch=IG_BATCH):
    """Mean |attribution| (T, F) over the windows ending at `ends` (X and ends on the model's device),
    and the median relative completeness error."""
    offsets = torch.arange(-history + 1, 1, device=X.device)
    total = torch.zeros(history, X.shape[1], device=X.device, dtype=torch.float64)
    sums, gaps = [], []
    for i in range(0, len(ends), batch):
        x = X[ends[i:i + batch, None] + offsets]
        attr, gap = integrated_gradients(forward, x)
        total += attr.abs().sum(0).double()
        sums.append(attr.sum((1, 2)).detach().cpu())
        gaps.append(gap.cpu())
    s, g = torch.cat(sums), torch.cat(gaps)
    rel_err = float(((s - g).abs() / g.abs().clamp_min(1e-6)).median())
    return (total / len(ends)).cpu().numpy(), rel_err


def ig_tables(maps, history):
    """{(seed, split): (T, 4N) mean |attribution|} -> long tables of shares for split val and test."""
    out = {"levels": [], "lags": [], "fields": [], "cells": []}
    for seed in sorted({s for s, _ in maps}):
        test = (maps[(seed, "day9")] + maps[(seed, "day10")]) / 2
        for split, m in (("val", maps[(seed, "val")]), ("test", test)):
            per = (m / m.sum()).reshape(history, -1, 4)            # (T, levels, 4 fields)
            n_levels = per.shape[1]
            out["levels"] += [dict(split=split, seed=seed, level=lv + 1, share=per[:, lv].sum())
                              for lv in range(n_levels)]
            out["fields"] += [dict(split=split, seed=seed, field=f, share=per[:, :, i].sum())
                              for i, f in enumerate(IG_FIELDS)]
            by_lag = per.sum((1, 2))[::-1]                          # index 0 = lag 0, the newest snapshot
            out["lags"] += [dict(split=split, seed=seed, lag=lag, share=v) for lag, v in enumerate(by_lag)]
            for lv in range(n_levels):
                for a, b in HEAT_LAGS:
                    if a < history:
                        b = min(b, history - 1)
                        out["cells"].append(dict(split=split, seed=seed, level=lv + 1, lags=f"{a}-{b}",
                                                 share=per[history - 1 - b:history - a, lv].sum()))
    return {name: pd.DataFrame(rows) for name, rows in out.items()}


def write_ig(maps, checks, folder, history, model_name):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "ig_maps.npz", **{f"s{seed}_{split}": m for (seed, split), m in maps.items()})
    tables = ig_tables(maps, history)
    for name, table in tables.items():
        table.to_csv(folder / f"ig_{name}.csv", index=False, float_format="%.6f")
    checks = pd.DataFrame(checks)
    checks.to_csv(folder / "ig_check.csv", index=False, float_format="%.4f")

    def test_mean(table, key):
        return table[table["split"] == "test"].groupby(key)["share"].mean()

    levels, fields = test_mean(tables["levels"], "level"), test_mean(tables["fields"], "field")
    cumulative = test_mean(tables["lags"], "lag").cumsum()
    print(f"\nIntegrated Gradients - {model_name} (test days 9-10, mean over {checks['seed'].nunique()} seeds)")
    print("  share per level (%):  " + "  ".join(f"L{k} {100 * v:.1f}" for k, v in levels.items()))
    print("  share per field (%):  " + "  ".join(f"{k} {100 * v:.1f}" for k, v in fields.reindex(IG_FIELDS).items()))
    print("  share of the last t snapshots (%):  " + "  ".join(
        f"t={t} {100 * cumulative.iloc[t - 1]:.1f}" for t in (1, 2, 5, 10, 20, 50, history) if t <= history))
    print(f"  completeness error (median relative): {checks['completeness_median_rel_err'].median():.3f}")
    plot_ig(tables["cells"], levels, folder, model_name)
    print(f"  saved to {folder.resolve()}")


# Chart colours: one-hue sequential blue ramp (light = near zero) for the heatmap, one series colour for the bars.
SEQ_BLUE = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
            "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
SURFACE, INK, INK2, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def plot_ig(cells, levels, folder, model_name):
    """ig_heatmap_test.png: share per snapshot for each level x lag block, and the share per level."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        return
    test = cells[cells["split"] == "test"].groupby(["level", "lags"], sort=False)["share"].mean()
    lag_names = list(dict.fromkeys(cells["lags"]))
    width = {n: int(n.split("-")[1]) - int(n.split("-")[0]) + 1 for n in lag_names}
    n_levels = int(cells["level"].max())
    grid = 100 * np.array([[test[(lv, n)] / width[n] for n in lag_names] for lv in range(1, n_levels + 1)])

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [2.2, 1]},
                             layout="constrained", facecolor=SURFACE)
    ax = axes[0]
    im = ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE), vmin=0, aspect="auto")
    ax.set_xticks(range(len(lag_names)), [n.split("-")[0] if width[n] == 1 else n for n in lag_names], rotation=45)
    ax.set_yticks(range(n_levels), [str(k) for k in range(1, n_levels + 1)])
    ax.set_xlabel("Lag (snapshots before the prediction; 0 = newest)")
    ax.set_ylabel("LOB level (1 = best quote)")
    ax.set_title("Share of |attribution| per snapshot (%)", loc="left", color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)

    ax = axes[1]
    ax.set_facecolor(SURFACE)
    ax.bar(levels.index, 100 * levels.values, width=0.6, color=SERIES, zorder=2)
    ax.set_xticks(levels.index)
    ax.set_xlabel("LOB level")
    ax.set_ylabel("Share of |attribution| (%)")
    ax.set_title("Share per level", loc="left", color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    axes[0].set_facecolor(SURFACE)
    fig.suptitle(f"Integrated Gradients - {model_name}, test days 9-10 (mean over seeds)",
                 x=0.0, ha="left", fontweight="bold", color=INK)
    fig.savefig(folder / "ig_heatmap_test.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def write_matrices(results, out, name):
    """Macro-F1 matrices (mean over seeds): transfer = train stock x test stock; loso = held-out stock x test stock."""
    for experiment in ("transfer", "loso"):
        rows = results[(results["Experiment"] == experiment) & (results["Breakdown"] == "stock")]
        if len(rows):
            key = "Train stocks" if experiment == "transfer" else "Held-out stock"
            matrix = rows.pivot_table(index=key, columns="Test stocks", values="Macro F1-score (%)", aggfunc="mean")
            matrix.to_csv(out / f"{experiment}_macro_f1_{name}.csv")
            print(f"\n{experiment} macro F1 (%), mean over seeds - rows: {key.lower()}, columns: test stock")
            print(matrix.round(2).to_string())


def run_ig(base, seeds, out, model_name):
    """Experiment 8 for the base setting: train (or reuse) each seed's model, then Integrated Gradients."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in seeds:
        run(replace(base, seed=seed), out)
    data = get_fi2010(base.horizon, base.levels, base.history, norm=base.norm, batch_size=base.batch_size,
                      train_stocks=base.train_stocks)
    sets = {s: data[s].dataset for s in IG_SPLITS}
    idx = ig_indices({s: len(ds) for s, ds in sets.items()}, base.horizon)
    maps, checks = {}, []
    for seed in seeds:
        cfg = replace(base, seed=seed)
        model, _ = load_checkpoint(out / cfg.name, device)
        for split, ds in sets.items():
            start = time.perf_counter()
            X, ends = ds.x.to(device), torch.as_tensor(ds.ends[idx[split]], device=device)
            maps[(seed, split)], err = ig_map(lambda x: model(x.unsqueeze(1)), X, ends, cfg.history)
            checks.append(dict(seed=seed, split=split, completeness_median_rel_err=err))
            print(f"  IG seed {seed} {split}: completeness error {err:.3f} ({time.perf_counter() - start:.0f}s)",
                  flush=True)
    write_ig(maps, checks, out / "ig" / base.name[:-3], base.history, model_name)


# ================================================================ attention maps (TransLOB only)
# The attention probabilities of the causal self-attention, read from the trained default-setting models of every
# seed on the same windows as Integrated Gradients (8000 per split, default_rng(horizon)). One map per pass of the
# shared block (iteration 1, 2): mean over windows of the (heads, T, T) probabilities, rows = query step,
# columns = key step (causal, so keys are never in the future). Summaries per head:
#   last-query profile  attention of the newest step (t) to each lag t - j (the prediction is read from the last
#                       step and the time mean of the transformer output)
#   look-back           expected lag sum_j w_ij (i - j): of the last query, and averaged over all queries
#   entropy             -sum_j w_ij log w_ij / log(i + 1), averaged over queries i >= 1 (1 = uniform over the past)
#   self share          mean w_ii (attention to the step itself)
ATTN_BATCH = 500
HEAD_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")   # validated categorical order
MUTED, PANEL = "#8a8984", "#f3f2ee"


@torch.no_grad()
def attention_map(model, X, ends, history, batch=ATTN_BATCH):
    """Mean attention probabilities over the windows ending at `ends`: one (heads, T, T) array per block pass."""
    offsets = torch.arange(-history + 1, 1, device=X.device)
    totals = None
    for i in range(0, len(ends), batch):
        x = X[ends[i:i + batch, None] + offsets].unsqueeze(1)
        _, maps = model.features(x, return_attention=True)
        sums = [w.double().sum(0) for w in maps]
        totals = sums if totals is None else [t + s for t, s in zip(totals, sums)]
    return [(t / len(ends)).cpu().numpy() for t in totals]


def attention_summary(m):
    """(heads, T, T) mean attention -> per-head look-back (last query, all queries), entropy and self share."""
    heads, T, _ = m.shape
    lag = np.arange(T)[:, None] - np.arange(T)[None, :]                      # i - j (>= 0 where allowed)
    lookback_all = (m * np.clip(lag, 0, None)).sum(2)                         # (heads, T)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(m > 0, m * np.log(m), 0.0)).sum(2) / np.log(np.arange(T) + 1)[None, :]
    return [dict(head=h + 1, lookback_last=lookback_all[h, -1], lookback_all=lookback_all[h, 1:].mean(),
                 entropy=np.nanmean(ent[h, 1:]), self_share=np.diag(m[h]).mean()) for h in range(heads)]


def write_attention(maps, folder, history):
    """maps: {(seed, split, iteration): (heads, T, T)} -> npz, CSV tables, printed summary and the figure."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "attention_maps.npz", **{f"s{s}_{sp}_it{it}": m for (s, sp, it), m in maps.items()})
    seeds = sorted({s for s, _, _ in maps})
    iterations = sorted({it for _, _, it in maps})
    lags, summary, test = [], [], {}
    for seed in seeds:
        for it in iterations:
            t = (maps[(seed, "day9", it)] + maps[(seed, "day10", it)]) / 2
            test[(seed, it)] = t
            for split, m in (("val", maps[(seed, "val", it)]), ("test", t)):
                last = m[:, -1, ::-1]                                           # (heads, lag 0 .. T-1)
                lags += [dict(split=split, seed=seed, iteration=it, head=h + 1, lag=k, weight=last[h, k])
                         for h in range(m.shape[0]) for k in range(history)]
                summary += [dict(split=split, seed=seed, iteration=it, **r) for r in attention_summary(m)]
    lags, summary = pd.DataFrame(lags), pd.DataFrame(summary)
    lags.to_csv(folder / "attention_lags.csv", index=False, float_format="%.6f")
    summary.to_csv(folder / "attention_summary.csv", index=False, float_format="%.4f")

    print(f"\nAttention maps - {MODEL_NAME} (test days 9-10, mean over {len(seeds)} seeds)")
    s = summary[summary["split"] == "test"].groupby(["iteration", "head"])[
        ["lookback_last", "lookback_all", "entropy", "self_share"]].mean()
    print(s.round(3).to_string())
    last = lags[lags["split"] == "test"].groupby(["iteration", "lag"])["weight"].mean()
    for it in iterations:
        w = last.loc[it]
        print(f"  pass {it}, newest step (mean over heads): lags 0-4 {100 * w.loc[0:4].sum() / w.sum():.1f}%, "
              f"5-19 {100 * w.loc[5:19].sum() / w.sum():.1f}%, 20+ {100 * w.loc[20:].sum() / w.sum():.1f}%")
    mean_maps = {it: np.mean([test[(s_, it)] for s_ in seeds], axis=0) for it in iterations}
    plot_attention(mean_maps, folder, history, len(seeds))
    print(f"  saved to {folder.resolve()}")


def plot_attention(mean_maps, folder, history, n_seeds):
    """attention_maps_test.png: per block pass, the head-averaged attention map and the newest step's attention
    to each lag, per head."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    except ImportError:
        return
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2})
    iterations = sorted(mean_maps)
    fig, axes = plt.subplots(len(iterations), 2, figsize=(12, 4.6 * len(iterations)), layout="constrained",
                             facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.25]})
    axes = np.atleast_2d(axes)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    cmap.set_bad(PANEL)
    lag = np.arange(history)
    for row, it in enumerate(iterations):
        m = mean_maps[it]
        ax = axes[row, 0]
        avg = m.mean(0).copy()
        avg[np.triu_indices(history, 1)] = np.nan                         # future keys: masked
        im = ax.imshow(avg, cmap=cmap, norm=PowerNorm(0.4, vmin=0, vmax=np.nanmax(avg)), aspect="equal")
        ax.set_xlabel("Key step (0 = oldest, T-1 = newest)")
        ax.set_ylabel("Query step")
        ax.set_title(f"Pass {it}: attention map (mean over heads)", loc="left", color=INK, fontweight="bold")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        bar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0)

        ax = axes[row, 1]
        ax.set_facecolor(SURFACE)
        for h in range(m.shape[0]):
            ax.plot(lag, 100 * m[h, -1, ::-1], color=HEAD_COLOURS[h % len(HEAD_COLOURS)], linewidth=2,
                    label=f"head {h + 1}", zorder=3)
        ax.axhline(100 / history, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        ax.annotate("uniform over the window", (history - 1, 100 / history), xytext=(0, 4),
                    textcoords="offset points", ha="right", fontsize=8, color=INK2)
        ax.set_xscale("symlog", linthresh=1)
        ticks = [t for t in (0, 1, 2, 5, 10, 20, 50, 99) if t < history]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Lag of the key from the newest step (0 = the newest step itself)")
        ax.set_ylabel("Attention of the newest step (%)")
        ax.set_title(f"Pass {it}: where the newest step looks", loc="left", color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.legend(frameon=False, labelcolor=INK2, loc="upper right")
    fig.suptitle(f"Attention - {MODEL_NAME}, test days 9-10 (mean over {n_seeds} seed{'s' if n_seeds > 1 else ''})",
                 x=0.0, ha="left", fontweight="bold", color=INK)
    fig.savefig(folder / "attention_maps_test.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def run_attention(base, seeds, out):
    """Attention maps for the base setting: train (or reuse) each seed's model, then read its attention on the
    Integrated-Gradients windows -> out/attention/<setting>/."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in seeds:
        run(replace(base, seed=seed), out)
    data = get_fi2010(base.horizon, base.levels, base.history, norm=base.norm, batch_size=base.batch_size,
                      train_stocks=base.train_stocks)
    sets = {s: data[s].dataset for s in IG_SPLITS}
    idx = ig_indices({s: len(ds) for s, ds in sets.items()}, base.horizon)
    maps = {}
    for seed in seeds:
        model, _ = load_checkpoint(out / replace(base, seed=seed).name, device)
        for split, ds in sets.items():
            X, ends = ds.x.to(device), torch.as_tensor(ds.ends[idx[split]], device=device)
            for it, m in enumerate(attention_map(model, X, ends, base.history), 1):
                maps[(seed, split, it)] = m
    write_attention(maps, out / "attention" / base.name[:-3], base.history)


def main():
    ap = argparse.ArgumentParser(description="Tuned TransLOB on FI-2010.")
    ap.add_argument("--experiment", nargs="+", default=["default"], choices=(*EXPERIMENTS, "all"))
    ap.add_argument("--horizon", type=int, default=10, choices=FI_HORIZONS, help="events (notebook 1, 2, 3, 5, 10)")
    ap.add_argument("--levels", type=int, default=10)
    ap.add_argument("--history", type=int, default=100)
    ap.add_argument("--unweighted", action="store_true", help="plain cross-entropy instead of class-weighted")
    ap.add_argument("--norm", default="train", choices=FI_NORMS)
    ap.add_argument("--lr", type=float, nargs="+", default=[1e-3])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--output-dir", type=Path, default=OUT)
    a = ap.parse_args()

    base = CNNConfig(a.horizon, a.levels, a.history, not a.unweighted, lrs=tuple(a.lr), epochs=a.epochs,
                     patience=a.patience, norm=a.norm)
    experiments = EXPERIMENTS if "all" in a.experiment else a.experiment
    rows = []
    for experiment in experiments:
        if experiment in POST_HOC:
            continue  # IG (experiment 8) and the attention maps run after the sweeps, on the base-setting models
        print(f"\n=== {experiment} ===", flush=True)
        configs = experiment_configs(experiment, base, a.seeds)
        for i, cfg in enumerate(configs, 1):
            print(f"[{i}/{len(configs)}]", end=" ")
            result = run(cfg, a.output_dir)
            rows += run_rows(experiment, cfg, result, a.output_dir)

    if rows:
        label = "-".join(e for e in experiments if e not in POST_HOC) if "all" not in a.experiment else "all"
        name = f"{label}_base-{base.name[:-3]}"
        results = pd.DataFrame(rows)
        results.to_csv(a.output_dir / f"metrics_{name}.csv", index=False)
        table = results_table(results)
        table.to_csv(a.output_dir / f"results_{name}.csv", index=False, encoding="utf-8-sig")
        summarize(a.output_dir)
        write_matrices(results, a.output_dir, name)
        with pd.option_context("display.width", 250, "display.max_columns", 20):
            print(f"\nRESULTS (test days 9-10; mean ± std over {len(a.seeds)} seeds)")
            print(table.to_string(index=False))
    if "ig" in experiments:
        print("\n=== ig (experiment 8) ===", flush=True)
        run_ig(base, a.seeds, a.output_dir, MODEL_NAME)
    if "attention" in experiments:
        print("\n=== attention maps ===", flush=True)
        run_attention(base, a.seeds, a.output_dir)
    print(f"\nSaved to {a.output_dir.resolve()}")


if __name__ == "__main__":
    main()