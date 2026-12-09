#!/usr/bin/env python3
"""
DeepLOB on FI-2010 (Zhang, Zohren & Roberts 2019; the reference baseline of the report): standalone version
of the team's DeepLOB code (CNN/src/lobrl/models.py DeepLOB trained by CNN/scripts/train.py, together with
lobrl.data and lobrl.metrics), reading the local IndividualBenchmarkDatasetsComplete files. No package
install and no other project file is needed.

Unchanged from the team code (copied, not rewritten)
-----------------------------------------------------
* Model (lobrl.models.DeepLOB, port of the authors' PyTorch notebook): conv blocks reducing the width
  4L -> 2L -> L -> 1 (LeakyReLU / Tanh, BatchNorm), inception module (3 branches, 192 channels),
  LSTM(192 -> 64) and Linear(64, 3) on the last LSTM output. The time convolutions are not padded, so the
  history must be at least 19 snapshots.
* Data pipeline (lobrl.data.get_fi2010): ONE model on all five stocks; train days 1-7, validation day 8,
  test days 9 and 10; the 40 raw DecPre LOB columns; per-column z-score fitted on the training days
  (all stocks pooled). A window never leaves its stock-day, the first row of each stock-day is never a
  window end (its released label is a placeholder), and the label horizon (h / 10 rows) must stay inside
  the stock-day. Class weights w_k = n / (3 n_k) over the training windows (Eq. 5).
* Training loop (scripts/train.py): torch.manual_seed(seed); shuffled DataLoader over the training windows;
  nn.CrossEntropyLoss (class-weighted unless --unweighted); Adam; after every epoch the day-8 macro-F1 of
  the argmax predictions; best.pt saved whenever it improves; stop after `patience` epochs without
  improvement; best.pt reloaded and evaluated on days 9 and 10 separately.
* Hyperparameters: the defaults are the values of CNN/configs/fi2010_deeplob.yaml (read by
  scripts/train.py): horizon 10, levels 10, window 100, norm train, label_shift 0, class-weighted loss,
  batch 64, lr 1e-4, up to 50 epochs, patience 8, seed 0, no max_train_samples. The yaml lists window 10 as
  an ablation value, but DeepLOB's unpadded time convolutions need T >= 19, so scripts/train.py could not
  run it either; this script stops with a clear error instead.

What differs: input and output only
-----------------------------------
* Data come from IndividualBenchmarkDatasetsComplete (one file per stock and day) instead of
  data/processed/fi2010.npz. The rows, their order (day by day, stocks 1-5 inside a day) and the labels
  are the same; row counts per stock-day match CNN/results/data_audit.md. A cache is written to
  .lob_cache/fi2010.npz on the first run.
* Run folders are named deeplob_h{h}_L{L}_T{T}_{wce|ce}_{norm}[_shift{s}][_tr{k}]_s{seed} (no time stamp) so
  finished runs are skipped and several seeds can be kept.
* Extra outputs from the same predictions (evaluation only; the argmax predictions and the model selection
  are unchanged): ROC-AUC OvR and directional AUC from the softmax probabilities, per-stock scores,
  <run>/predictions.npz, and CSV files like mlp.py / ofi.py: metrics_*.csv (every seed; days
  9-10 together, each day, each stock) and results_*.csv (mean +/- std over seeds of horizon, accuracy,
  macro F1, MCC, macro precision, macro recall, ROC-AUC OvR and directional AUC; one block per test stock).
* --experiment runs the report's one-factor sweeps (history 20 / 50 / 100: DeepLOB needs T >= 19), and
  --experiment transfer uses get_fi2010(train_stocks=...) to train and validate on one stock.

Usage (run from the repository root)
-----
    python deepLOB.py                                   # default: h=10, 10 levels, T=100, weighted CE
    python deepLOB.py --experiment horizon imbalance normalisation
    python deepLOB.py --experiment all
    python deepLOB.py --levels 5 --history 50 --horizon 20 --epochs 10 --patience 3
"""
from __future__ import annotations

import argparse
import json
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
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path("IndividualBenchmarkDatasetsComplete")
CACHE = Path(".lob_cache") / "fi2010.npz"
OUT = Path("deeplob_results")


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


# ================================================================ metrics (lobrl.metrics)
def classification_scores(y, p) -> dict:
    """Accuracy, macro precision/recall/F1, MCC, per-class recall (up, stationary, down) and the confusion matrix."""
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], average="macro", zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    return {"accuracy": accuracy_score(y, p), "macro_precision": prec, "macro_recall": rec, "macro_f1": f1,
            "mcc": matthews_corrcoef(y, p), "recall_per_class": (cm.diagonal() / np.maximum(cm.sum(1), 1)).tolist(),
            "confusion": cm.tolist()}


# ================================================================ model (lobrl.models, unchanged)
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


# ================================================================ training (scripts/train.py, unchanged loop)
MIN_HISTORY = 19  # six unpadded (4, 1) time convolutions shorten the window by 18 rows


@dataclass(frozen=True)
class DeepLOBConfig:
    """The keys of CNN/configs/fi2010_deeplob.yaml used by scripts/train.py, with the yaml's values as defaults."""
    horizon: int = 10            # events: 10, 20, 30, 50, 100
    levels: int = 10             # LOB depth 1..10
    window: int = 100            # history T
    class_weighted_loss: bool = True
    seed: int = 0
    lr: float = 1e-4
    batch_size: int = 64
    epochs: int = 50
    patience: int = 8
    norm: str = "train"          # FI_NORMS
    label_shift: int = 0         # diagnostic only; 0 = released labels
    max_train_samples: int = 0   # quick runs: most recent training windows only (0 = all)
    train_stock: int = 0         # 1..5: train/validate on that stock only (test on all 5); 0 = all stocks
    holdout_stock: int = 0       # 1..5: train/validate on the other four stocks (leave-one-stock-out)

    @property
    def name(self):
        return (f"deeplob_h{self.horizon}_L{self.levels}_T{self.window}_{'wce' if self.class_weighted_loss else 'ce'}"
                f"_{self.norm}" + (f"_shift{self.label_shift}" if self.label_shift else "")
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


@torch.no_grad()
def predict(model, loader, device):
    """Labels and logits in loader order."""
    model.eval()
    ys, logits = zip(*[(y, model(x.to(device)).float().cpu()) for x, y in loader])
    return torch.cat(ys).numpy(), torch.cat(logits).numpy()


def evaluate(model, loader, device):
    """scripts/train.py evaluate(): classification scores of the argmax predictions."""
    y, logits = predict(model, loader, device)
    return classification_scores(y, logits.argmax(1))


def scores(y, logits):
    """classification_scores plus macro one-vs-rest ROC-AUC and directional AUC (actual up/down only,
    score P(up) - P(down)), as in lobrl.cnn.scores; the AUCs are NaN when a class is missing."""
    prob = torch.softmax(torch.as_tensor(logits), 1).numpy()
    out = classification_scores(y, prob.argmax(1))
    full, d = len(np.unique(y)) == 3, y != 1
    out["roc_auc_ovr"] = roc_auc_score(y, prob, multi_class="ovr", labels=[0, 1, 2]) if full else float("nan")
    out["directional_auc"] = roc_auc_score(y[d] == 0, prob[d, 0] - prob[d, 2]) if full else float("nan")
    return out


@torch.no_grad()
def latency_ms(model, cfg, device, runs=200):
    """Median wall time of one forward pass on a single window (batch 1), in milliseconds (as for the CNN)."""
    model.eval()
    x = torch.randn(1, 1, cfg.window, 4 * cfg.levels, device=device)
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


def run(cfg=DeepLOBConfig(), out=OUT):
    """scripts/train.py main() for one configuration; an existing metrics.json is returned without retraining."""
    if cfg.window < MIN_HISTORY:
        raise ValueError(f"DeepLOB needs a history of at least {MIN_HISTORY} snapshots (got {cfg.window})")
    path = out / cfg.name
    if (path / "metrics.json").exists():
        return json.loads((path / "metrics.json").read_text())

    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T, L, h = cfg.window, cfg.levels, cfg.horizon
    print(f"{cfg.name} on {device}", flush=True)

    data = get_fi2010(h, L, T, cfg.norm, cfg.batch_size, label_shift=cfg.label_shift,
                      train_stocks=cfg.train_stocks, pin_memory=device == "cuda")
    if cfg.max_train_samples:  # quick laptop runs: most recent training windows only
        n = cfg.max_train_samples
        data["train"].dataset.ends, data["val"].dataset.ends = data["train"].dataset.ends[-n:], data["val"].dataset.ends[: n // 4]
        data["class_weights"] = class_weights(data["train"].dataset)
    train_loader, val_loader = data["train"], data["val"]

    model = DeepLOB(L).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=data["class_weights"].to(device) if cfg.class_weighted_loss else None)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    path.mkdir(parents=True, exist_ok=True)
    best, bad, history = -1.0, 0, []
    for epoch in range(cfg.epochs):
        start = time.perf_counter()
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "loss": loss.item(), "val_macro_f1": val["macro_f1"],
                        "seconds": time.perf_counter() - start})
        print(history[-1], flush=True)
        if val["macro_f1"] > best:
            best, bad = val["macro_f1"], 0
            torch.save(model.state_dict(), path / "best.pt")
        elif (bad := bad + 1) >= cfg.patience:
            break

    model.load_state_dict(torch.load(path / "best.pt", map_location=device, weights_only=True))
    best_epoch = max(history, key=lambda r: r["val_macro_f1"])["epoch"]
    raw = fi2010_arrays("none")  # same rows as the loader's splits; stock ids for the per-stock scores
    results = {"config": {**asdict(cfg), "model": "deeplob", "out_dir": str(out)}, "history": history,
               "best_epoch": best_epoch, "val_macro_f1": best, "test": {}}
    saved = {}
    for day in ("day9", "day10"):
        y, logits = predict(model, data[day], device)
        stock = raw[day][2][data[day].dataset.ends]
        results["test"][day] = {
            **scores(y, logits),
            "per_stock": {int(s): {k: v for k, v in scores(y[m], logits[m]).items()
                                   if k in ("accuracy", "macro_f1", "mcc")}
                          for s in np.unique(stock) for m in [stock == s]}}
        saved.update({f"y_{day}": y, f"logits_{day}": logits, f"stock_{day}": stock})
        print(day, {k: round(v, 4) for k, v in results["test"][day].items() if isinstance(v, float)}, flush=True)
    results["parameters"] = sum(p.numel() for p in model.parameters())
    results["latency_ms"] = latency_ms(model, cfg, torch.device(device))
    np.savez(path / "predictions.npz", **saved)
    (path / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    return results


# ================================================================ added: sweeps and CSV tables (evaluation only)
DEPTHS = (1, 2, 3, 5, 10)
HISTORIES = (20, 50, 100)      # T = 10 is impossible for DeepLOB (needs T >= 19)
EXPERIMENTS = ("default", "depth", "history", "horizon", "imbalance", "normalisation", "transfer", "loso", "ig")
RESULT_COLUMNS = ["Horizon h", "Accuracy (%)", "Macro F1-score (%)", "MCC", "Macro Precision (%)",
                  "Macro Recall (%)", "ROC-AUC (macro OvR)", "Directional ROC-AUC"]
METRICS = RESULT_COLUMNS[1:]


def experiment_configs(name, base, seeds):
    if name == "default":
        settings = [base]
    elif name == "depth":
        settings = [replace(base, levels=v) for v in DEPTHS]
    elif name == "history":
        settings = [replace(base, window=v) for v in HISTORIES]
    elif name == "horizon":
        settings = [replace(base, horizon=v) for v in FI_HORIZONS]
    elif name == "imbalance":
        settings = [replace(base, class_weighted_loss=w) for w in (True, False)]
    elif name == "normalisation":
        settings = [base] + [replace(base, norm=n) for n in FI_NORMS if n != base.norm]
    elif name == "transfer":
        settings = [replace(base, train_stock=k) for k in FI_STOCKS]
    elif name == "loso":  # leave one stock out: train on the other four, test on all five
        settings = [replace(base, holdout_stock=k) for k in FI_STOCKS]
    else:
        raise ValueError(name)
    return [replace(c, seed=s) for c in settings for s in seeds]


def score_row(y, logits):
    s = scores(y, logits)
    return {"Accuracy (%)": 100 * s["accuracy"], "Macro F1-score (%)": 100 * s["macro_f1"], "MCC": s["mcc"],
            "Macro Precision (%)": 100 * s["macro_precision"], "Macro Recall (%)": 100 * s["macro_recall"],
            "ROC-AUC (macro OvR)": s["roc_auc_ovr"], "Directional ROC-AUC": s["directional_auc"]}


def run_rows(experiment, cfg, result, out):
    p = np.load(out / cfg.name / "predictions.npz")
    y = {d: p[f"y_{d}"] for d in ("day9", "day10")}
    logits = {d: p[f"logits_{d}"] for d in ("day9", "day10")}
    stock = {d: p[f"stock_{d}"] for d in ("day9", "day10")}
    common = {"Experiment": experiment, "Model": "DeepLOB", "Train stocks": "+".join(map(str, cfg.train_stocks)) if cfg.train_stocks else "pooled",
              "Held-out stock": cfg.holdout_stock or "",
              "Levels N": cfg.levels, "History T": cfg.window, "Horizon h": cfg.horizon,
              "Loss": "Weighted CE" if cfg.class_weighted_loss else "Standard CE", "Normalisation": cfg.norm,
              "Seed": cfg.seed, "LR": cfg.lr, "Best epoch": result["best_epoch"],
              "Val macro F1 (%)": 100 * result["val_macro_f1"], "Params": result["parameters"],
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


def run_ig(base, seeds, out):
    """Experiment 8 for the base setting: train (or reuse) each seed's model, then Integrated Gradients."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in seeds:
        run(replace(base, seed=seed), out)
    data = get_fi2010(base.horizon, base.levels, base.window, base.norm, base.batch_size,
                      label_shift=base.label_shift, train_stocks=base.train_stocks)
    sets = {s: data[s].dataset for s in IG_SPLITS}
    idx = ig_indices({s: len(ds) for s, ds in sets.items()}, base.horizon)
    maps, checks = {}, []
    for seed in seeds:
        cfg = replace(base, seed=seed)
        model = DeepLOB(cfg.levels).to(device)
        model.load_state_dict(torch.load(out / cfg.name / "best.pt", map_location=device, weights_only=True))
        model.eval()
        for split, ds in sets.items():
            start = time.perf_counter()
            X, ends = ds.x.to(device), torch.as_tensor(ds.ends[idx[split]], device=device)
            # cuDNN computes LSTM gradients only in training mode; the plain kernels give the same
            # gradients with the model in eval mode (BatchNorm uses its running statistics).
            with torch.backends.cudnn.flags(enabled=False):
                maps[(seed, split)], err = ig_map(lambda x: model(x.unsqueeze(1)), X, ends, cfg.window)
            checks.append(dict(seed=seed, split=split, completeness_median_rel_err=err))
            print(f"  IG seed {seed} {split}: completeness error {err:.3f} ({time.perf_counter() - start:.0f}s)",
                  flush=True)
    write_ig(maps, checks, out / "ig" / base.name[:-3], base.window, "DeepLOB")


def main():
    ap = argparse.ArgumentParser(description="DeepLOB on FI-2010.")
    ap.add_argument("--experiment", nargs="+", default=["default"], choices=(*EXPERIMENTS, "all"))
    ap.add_argument("--horizon", type=int, default=10, choices=FI_HORIZONS, help="events (notebook 1, 2, 3, 5, 10)")
    ap.add_argument("--levels", type=int, default=10)
    ap.add_argument("--history", type=int, default=100, help="window T (>= 19)")
    ap.add_argument("--unweighted", action="store_true", help="plain cross-entropy instead of class-weighted")
    ap.add_argument("--norm", default="train", choices=FI_NORMS)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--label-shift", type=int, default=0, help="diagnostic only")
    ap.add_argument("--max-train-samples", type=int, default=0, help="quick runs only (0 = all windows)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--output-dir", type=Path, default=OUT)
    a = ap.parse_args()

    base = DeepLOBConfig(a.horizon, a.levels, a.history, not a.unweighted, lr=a.lr, batch_size=a.batch_size,
                         epochs=a.epochs, patience=a.patience, norm=a.norm, label_shift=a.label_shift,
                         max_train_samples=a.max_train_samples)
    experiments = EXPERIMENTS if "all" in a.experiment else a.experiment
    rows = []
    for experiment in experiments:
        if experiment == "ig":
            continue  # experiment 8 runs after the sweeps, on the base-setting models
        print(f"\n=== {experiment} ===", flush=True)
        configs = experiment_configs(experiment, base, a.seeds)
        for i, cfg in enumerate(configs, 1):
            print(f"[{i}/{len(configs)}]", end=" ")
            result = run(cfg, a.output_dir)
            rows += run_rows(experiment, cfg, result, a.output_dir)

    if rows:
        label = "-".join(e for e in experiments if e != "ig") if "all" not in a.experiment else "all"
        name = f"{label}_base-{base.name[:-3]}"
        results = pd.DataFrame(rows)
        results.to_csv(a.output_dir / f"metrics_{name}.csv", index=False)
        table = results_table(results)
        table.to_csv(a.output_dir / f"results_{name}.csv", index=False, encoding="utf-8-sig")
        write_matrices(results, a.output_dir, name)
        with pd.option_context("display.width", 250, "display.max_columns", 20):
            print(f"\nRESULTS (test days 9-10; mean ± std over {len(a.seeds)} seeds)")
            print(table.to_string(index=False))
    if "ig" in experiments:
        print("\n=== ig (experiment 8) ===", flush=True)
        run_ig(base, a.seeds, a.output_dir)
    print(f"\nSaved to {a.output_dir.resolve()}")


if __name__ == "__main__":
    main()
