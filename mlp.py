#!/usr/bin/env python3
"""
MLP baseline for FI-2010 (mid-term report, Section 3.1.2 item 2): script
version of mlp_strat_all_stocks_no_graphs.ipynb.

Protocol: ONE model is trained on all five stocks and then scored on each
stock's test data separately, as in the FI-2010 and DeepLOB papers.
--experiment transfer instead trains on one stock and tests on all five.

Model (--arch improved, the default)
------------------------------------
Still a plain MLP, the "no spatial / temporal structure" ablation of the
report: the window is flattened and passed through fully connected layers
only. Flattened window (L x 4N) -> Linear 256 -> BatchNorm -> ReLU ->
Dropout 0.2 -> Linear 128 -> BatchNorm -> ReLU -> Dropout 0.2 -> Linear 3.
AdamW (lr 1e-4, weight decay 1e-4), batch 256, up to 50 epochs with early
stopping on day-8 macro-F1 (patience 8; the CNN / DeepLOB rule), best
weights restored. About 1.06M parameters at N = 10, L = 100.

How it was chosen: nine candidates at the default setting (seed 0), ranked
by day-8 macro-F1 only (test days not used):
    notebook MLP (10 epochs, no early stopping)          46.81
    + early stopping                                      48.09
    + BatchNorm                                           50.97
    + dropout 0.2                                         50.94
    256-128, dropout 0.2, weight decay 1e-4               50.76
    same, lr 1e-4                                         53.36  <- chosen
    512-256, dropout 0.3                                  53.04
    256-128, dropout 0.5, weight decay 1e-3               52.94
    256-128-64, dropout 0.2                               52.43

--arch notebook reproduces the original notebook MLP exactly (128-64, ReLU,
no BatchNorm or dropout, Adam lr 1e-3, batch 256, a fixed 10 epochs); every
setting can also be changed with --hidden, --batch-norm, --dropout,
--weight-decay, --lr, --batch-size, --epochs and --patience.

Kept from the notebook: CrossEntropyLoss (optionally class-weighted),
shuffled mini-batches, softmax probabilities and the same evaluation metrics
and class order (Up, Stationary, Down).

Changed to follow the report
----------------------------
* Data: IndividualBenchmarkDatasetsComplete. Train days 1-7 (the released
  Training/Day 6 file, cut into its seven days), validation day 8, test days
  9-10. Every window lies inside one stock-day, so no window mixes two stocks
  or spans an overnight gap (the notebook slid windows across day borders).
  The team's window rules apply (as in cnn.py / deepLOB.py / transLOB.py):
  the first row of a stock-day is never a window end and the label horizon
  (h / 10 rows) must stay inside the stock-day.
* One model on all five stocks instead of one model per stock.
* Inputs: the 4N order-book columns of Eq. (3) for levels 1..N, as for the
  CNN, DeepLOB and TransLOB (--levels N, default 10). Level m uses FI-2010
  rows 4(m-1) .. 4m-1 = [ask price, ask volume, bid price, bid volume], so
  N = 2 uses rows 0-7 and N = 10 rows 0-39. (The notebook's other feature
  sets, e.g. its default rows 0, 1, 2, 3, 40, 50, are no longer offered.)
* Horizons are given in events, h in {10, 20, 30, 50, 100}. The notebooks
  call these horizons 1, 2, 3, 5, 10 (label rows 144-148).
* Class weights w_k = (n / (3 n_k)) ** alpha with alpha = 1 (Eq. 5). The
  notebook used alpha = 0.5; --weight-alpha 0.5 reproduces it.
* Seeds 0, 1, 2 by default (as for the CNN, DeepLOB and TransLOB), reported
  as mean +/- std. Day 8 is used for early stopping.

Normalisation (--normalisation)
-------------------------------
train-only  (default) DecPre data standardised with the day 1-7 statistics
            of all five stocks on every day (report Section 3.1.1; the CNN /
            DeepLOB / TransLOB default "train"). Days 1-8 equal the released
            data; only the test days 9-10 differ.
released    The released FI-2010 Z-score files (what the notebook used). The
            statistics are pooled over all five stocks from an expanding
            window: days 1-7 for days 1-8, days 1-8 for day 9, days 1-9 for
            day 10.

Outputs (in --output-dir)
-------------------------
metrics_*.csv   every seed, every breakdown (all stocks, each test day, each
                test stock) and every metric, plus params and timings.
results_*.csv   mean +/- std over seeds, reported columns only, one block per
                test stock (all five together, then stocks 1-5).
confusion/      one confusion matrix per run and seed (all test stocks).

Usage (run from the "AI in Finance" folder)
-----
    python mlp.py                                         # default setting
    python mlp.py --experiment depth history horizon
    python mlp.py --experiment all
    python mlp.py --levels 5 --horizon 100 --arch notebook --weight-alpha 0.5
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from ofi import (
    LABEL_ROWS,
    STOCKS,
    TEST_DAYS,
    TRAIN_DAYS,
    VAL_DAY,
    day_path,
    evaluate,
    load_day,
    save_confusion_matrix,
)


# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------

ROOT = Path("IndividualBenchmarkDatasetsComplete")
OUTPUT_DIR = Path("mlp_results")
ALL_DAYS = (*TRAIN_DAYS, VAL_DAY, *TEST_DAYS)

SEEDS = (0, 1, 2)           # same seeds as cnn.py / deepLOB.py / transLOB.py
WEIGHT_ALPHA = 1.0

BOOK_ROWS = tuple(range(40))  # FI-2010 rows 0-39: [ask p, ask v, bid p, bid v] x 10 levels
NORMALISATIONS = ("released", "train-only")

# One-factor-at-a-time sweeps around the default (report Section 3.1.3).
DEPTHS = (1, 2, 3, 5, 10)
HISTORIES = (10, 20, 50, 100)
HORIZONS = (10, 20, 30, 50, 100)
EXPERIMENTS = (
    "default", "depth", "history", "horizon",
    "imbalance", "normalisation", "transfer", "loso", "ig",
)

RESULT_COLUMNS = [
    "Horizon h", "Accuracy (%)", "Macro F1-score (%)", "MCC",
    "Macro Precision (%)", "Macro Recall (%)",
    "ROC-AUC (macro OvR)", "Directional ROC-AUC",
]
METRICS = RESULT_COLUMNS[1:]


@dataclass(frozen=True)
class Arch:
    """Network and training settings (the same for every setting of a sweep)."""
    hidden: tuple = (128, 64)     # hidden-layer sizes
    batch_norm: bool = False      # BatchNorm1d after every hidden Linear layer
    dropout: float = 0.0          # dropout after every hidden ReLU
    weight_decay: float = 0.0     # AdamW decoupled weight decay (0 = Adam)
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 50              # maximum number of epochs
    patience: int = 8             # early stopping on day-8 macro-F1 (0 = off: keep the last epoch)

    def tag(self):
        return (
            f"mlp{'-'.join(map(str, self.hidden))}{'_bn' if self.batch_norm else ''}"
            f"_do{self.dropout:g}_wd{self.weight_decay:g}_lr{self.lr:g}_b{self.batch_size}"
            f"_e{self.epochs}p{self.patience}"
        )


ARCHS = {
    # The notebook MLP exactly: 128-64, no normalisation layers or dropout,
    # Adam 1e-3, batch 256, a fixed 10 epochs, no validation-based selection.
    "notebook": Arch(hidden=(128, 64), epochs=10, patience=0),
    # Improved MLP: best day-8 macro-F1 of nine candidates (see the module docstring).
    "improved": Arch(hidden=(256, 128), batch_norm=True, dropout=0.2, weight_decay=1e-4, lr=1e-4),
}
DEFAULT_ARCH = ARCHS["improved"]


@dataclass(frozen=True)
class Setting:
    depth: int = 10               # N, LOB levels 1..N (--levels)
    history: int = 100            # L, snapshots per window
    horizon: int = 10             # h, label horizon in events
    weighted: bool = True         # class-weighted CE (Eq. 5) or plain CE
    normalisation: str = "train-only"

    def validate(self):
        if not 1 <= self.depth <= 10:
            raise ValueError("levels must be in 1..10")
        if self.history < 1:
            raise ValueError("history must be >= 1")
        if self.horizon not in LABEL_ROWS:
            raise ValueError(f"horizon must be one of {tuple(LABEL_ROWS)}")
        if self.normalisation not in NORMALISATIONS:
            raise ValueError(f"normalisation must be one of {NORMALISATIONS}")

    @property
    def feature_rows(self):
        """FI-2010 rows of levels 1..N: 4(m-1) .. 4m-1 for level m (N = 2 -> rows 0-7)."""
        return BOOK_ROWS[:4 * self.depth]

    @property
    def loss(self):
        return "Weighted CE" if self.weighted else "Standard CE"

    def tag(self):
        return (
            f"N{self.depth}_L{self.history}_h{self.horizon}_"
            f"{'wce' if self.weighted else 'ce'}_{self.normalisation}"
        )


# ---------------------------------------------------------------------
# 2. DATA: ONE ARRAY PER STOCK-DAY
# ---------------------------------------------------------------------

def read_rows(path, rows):
    """Read FI-2010 rows (zero-based) from one file -> (observations, len(rows))."""
    wanted, last, found = set(rows), max(rows), {}
    with path.open("r", encoding="utf-8") as file:
        for index, line in enumerate(file):
            if index in wanted:
                found[index] = np.array(line.split(), dtype=np.float32)
            if index == last:
                break
    if len(found) != len(wanted):
        raise ValueError(f"Missing feature rows in {path}")
    return np.stack([found[row] for row in rows], axis=1)


@lru_cache(maxsize=None)
def released_days(stock):
    """Released Z-score book rows 0-39 {day: array} for days 1-8 (train, val) and 9-10 (test)."""
    zscore = ROOT / "ZScore"
    train = read_rows(zscore / "Training" / "Day 6" / f"stock{stock}.txt", BOOK_ROWS)
    lengths = [len(load_day(ROOT / "DecPre", stock, d)[0]) for d in TRAIN_DAYS]
    if sum(lengths) != len(train):
        raise ValueError(f"Stock {stock}: Training/Day 6 does not match days 1-7")
    days = dict(zip(TRAIN_DAYS, np.split(train, np.cumsum(lengths)[:-1])))
    for day in (VAL_DAY, *TEST_DAYS):
        days[day] = read_rows(day_path(zscore, stock, day), BOOK_ROWS)
        if len(days[day]) != len(load_day(ROOT / "DecPre", stock, day)[0]):
            raise ValueError(f"Stock {stock} day {day}: length mismatch")
    return days


@lru_cache(maxsize=None)
def decpre_days(stock):
    return {d: read_rows(day_path(ROOT / "DecPre", stock, d), BOOK_ROWS) for d in ALL_DAYS}


@lru_cache(maxsize=None)
def train_only_stats(fit_stocks=STOCKS):
    """Per-column mean and std of rows 0-39 over days 1-7 of the training stocks (DecPre). With all five
    stocks this equals the released training statistics; transfer / leave-one-stock-out runs fit on their
    training stocks only, like the CNN loader (lobrl.data.fi2010_arrays fit_stocks)."""
    stacked = np.concatenate(
        [decpre_days(s)[d] for s in fit_stocks for d in TRAIN_DAYS]
    ).astype(np.float64)
    std = stacked.std(axis=0)
    return stacked.mean(axis=0), np.where(std > 0, std, 1.0)


def stock_days(stock, setting, fit_stocks=STOCKS):
    """{day: normalised (n, 4N) array} for one stock: book columns of levels 1..N."""
    n = 4 * setting.depth
    if setting.normalisation == "released":   # fixed released statistics (all five stocks, expanding window)
        return {d: x[:, :n] for d, x in released_days(stock).items()}
    mean, std = train_only_stats(tuple(fit_stocks))
    return {
        d: ((x[:, :n] - mean[:n]) / std[:n]).astype(np.float32)
        for d, x in decpre_days(stock).items()
    }


def make_windows(setting, stocks, days, device, fit_stocks=STOCKS):
    """
    Day-bounded windows for the given stocks and days (normalised with the
    training statistics of `fit_stocks`).

    Returns the concatenated features X (on device), the index of the last
    snapshot of every window, its label (the label at that last snapshot, as
    in the notebook) and (stock, day) tags for the per-stock breakdown.
    """
    label_column = sorted(LABEL_ROWS).index(setting.horizon)
    Xs, ends, ys, tags, offset = [], [], [], [], 0
    for stock in stocks:
        data = stock_days(stock, setting, fit_stocks)
        for day in days:
            x = data[day]
            n = len(x)
            if n < setting.history:
                raise ValueError(f"Stock {stock} day {day}: fewer than L snapshots")
            Xs.append(x)
            # Team window rules (lobrl.data.window_ends): never the day's first
            # row, and the label horizon (h / 10 rows) stays inside the day.
            first, stop = max(setting.history - 1, 1), n - setting.horizon // 10
            ends.append(np.arange(offset + first, offset + stop))
            ys.append(load_day(ROOT / "DecPre", stock, day)[1][first:stop, label_column])
            tags.append(np.tile((stock, day), (stop - first, 1)))
            offset += n
    return (
        torch.tensor(np.concatenate(Xs), device=device),
        torch.tensor(np.concatenate(ends), device=device),
        torch.tensor(np.concatenate(ys), device=device),
        np.concatenate(tags),
    )


def gather_windows(X, ends, history):
    """(B, L * features): each window flattened oldest snapshot first, as in
    the notebook's window.reshape(-1)."""
    offsets = torch.arange(-history + 1, 1, device=ends.device)
    return X[ends[:, None] + offsets].reshape(len(ends), -1)


# ---------------------------------------------------------------------
# 3. MLP MODEL
# ---------------------------------------------------------------------

class MLP(nn.Module):
    """
    Flattened window -> [Linear -> BatchNorm1d? -> ReLU -> Dropout?] per hidden
    layer -> Linear -> 3 logits. Still a plain MLP (no convolution or
    recurrence), so it stays the "no structure" ablation of the report. With
    batch_norm=False and dropout=0 it is exactly the notebook MLP.
    """

    def __init__(self, input_dim, hidden_sizes=(128, 64), n_classes=3,
                 batch_norm=False, dropout=0.0):
        super().__init__()
        layers = []
        prev = input_dim

        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
            prev = h

        layers.append(nn.Linear(prev, n_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------
# 4. TRAINING AND PREDICTION
# ---------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(y, alpha):
    """w_k = (n / (3 n_k)) ** alpha from the training labels."""
    counts = torch.bincount(y, minlength=3).float()
    if (counts == 0).any():
        raise ValueError("Cannot compute class weights: a training class is missing")
    return (counts.sum() / (3 * counts)) ** alpha


def train_model(setting, arch, train, val, seed, alpha, device):
    """
    Train on `train` = (X, ends, y); after every epoch score day 8 (`val`,
    labels as a numpy array) and keep the weights with the best macro-F1.
    Stop after `arch.patience` epochs without improvement (the CNN / DeepLOB
    rule); patience 0 trains all epochs and keeps the last one (notebook).
    Returns the model with the kept weights and a training summary.
    """
    X, ends, y = train
    X_val, e_val, y_val = val
    # Same seed -> same initial weights and batch order for every setting.
    set_seed(seed)
    model = MLP(setting.history * X.shape[1], arch.hidden,
                batch_norm=arch.batch_norm, dropout=arch.dropout).to(device)
    weights = class_weights(y, alpha) if setting.weighted else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    # AdamW with weight_decay = 0 is the same update as Adam.
    optimizer = torch.optim.AdamW(model.parameters(), lr=arch.lr, weight_decay=arch.weight_decay)
    generator = torch.Generator().manual_seed(seed)

    best, bad, history = None, 0, []
    for epoch in range(1, arch.epochs + 1):
        model.train()
        order = torch.randperm(len(ends), generator=generator).to(device)
        for start in range(0, len(order), arch.batch_size):
            batch = order[start:start + arch.batch_size]
            loss = criterion(model(gather_windows(X, ends[batch], setting.history)), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_probabilities, _ = predict(model, X_val, e_val, setting.history)
        val_f1 = f1_score(y_val, val_probabilities.argmax(1), labels=[0, 1, 2],
                          average="macro", zero_division=0)
        history.append(val_f1)
        if arch.patience == 0:          # notebook behaviour: keep the last epoch
            best = (epoch, val_f1, None)
        elif best is None or val_f1 > best[1]:
            best, bad = (epoch, val_f1, {k: v.detach().clone() for k, v in model.state_dict().items()}), 0
        else:
            bad += 1
            if bad >= arch.patience:
                break

    if best[2] is not None:
        model.load_state_dict(best[2])
    return model, {"best_epoch": best[0], "val_f1": best[1], "epochs_run": len(history)}


@torch.no_grad()
def predict(model, X, ends, history, chunk=8192):
    """Softmax probabilities and inference time in microseconds per sample."""
    model.eval()
    if X.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    probabilities = torch.cat([
        torch.softmax(model(gather_windows(X, ends[i:i + chunk], history)), dim=1)
        for i in range(0, len(ends), chunk)
    ])
    if X.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return probabilities.cpu().numpy(), 1e6 * elapsed / len(ends)


# ---------------------------------------------------------------------
# 5. ONE RUN (ALL SEEDS)
# ---------------------------------------------------------------------

def run_one(setting, train_stocks, test_stocks, seeds, alpha, device, output_dir,
            arch=DEFAULT_ARCH):
    """Train on train_stocks (days 1-7, early stopping on day 8), score test_stocks (days 9-10)."""
    setting.validate()
    train_stocks = tuple(train_stocks)
    train_name = "pooled" if len(train_stocks) == len(STOCKS) else "+".join(map(str, train_stocks))
    test_name = "all" if len(test_stocks) == len(STOCKS) else "+".join(map(str, test_stocks))
    held_out = [s for s in STOCKS if s not in train_stocks]

    # Normalisation statistics from the training stocks' days 1-7 only.
    X_train, e_train, y_train, _ = make_windows(setting, train_stocks, TRAIN_DAYS, device, train_stocks)
    X_val, e_val, y_val, _ = make_windows(setting, train_stocks, (VAL_DAY,), device, train_stocks)
    X_test, e_test, y_test, tags = make_windows(setting, test_stocks, TEST_DAYS, device, train_stocks)
    y_val, y_test = y_val.cpu().numpy(), y_test.cpu().numpy()

    everything = np.ones(len(y_test), dtype=bool)
    groups = [("overall", test_name, "9-10", everything)]
    groups += [("day", test_name, str(day), tags[:, 1] == day) for day in TEST_DAYS]
    if len(test_stocks) > 1:
        groups += [("stock", str(s), "9-10", tags[:, 0] == s) for s in test_stocks]

    rows = []
    for seed in seeds:
        start = time.perf_counter()
        model, fit = train_model(setting, arch, (X_train, e_train, y_train),
                                 (X_val, e_val, y_val), seed, alpha, device)
        train_seconds = time.perf_counter() - start
        val_f1 = fit["val_f1"]
        probabilities, inference_us = predict(model, X_test, e_test, setting.history)

        common = {
            "Model": "MLP",
            "Train stocks": train_name,
            "Held-out stock": held_out[0] if len(held_out) == 1 else "",
            "Levels N": setting.depth,
            "Input dim": setting.history * len(setting.feature_rows),
            "History L": setting.history,
            "Horizon h": setting.horizon,
            "Loss": setting.loss,
            "Weight alpha": alpha if setting.weighted else np.nan,
            "Normalisation": setting.normalisation,
            "Seed": seed,
            "Architecture": arch.tag(),
            "Best epoch": fit["best_epoch"],
            "Epochs run": fit["epochs_run"],
            "Val macro F1 (%)": 100 * val_f1,
            "Train samples": len(y_train),
            "Params": model.num_parameters(),
            "Train time (s)": train_seconds,
            "Inference (us/sample)": inference_us,
        }
        run_tag = f"train-{train_name}_test-{test_name}_{setting.tag()}_{arch.tag()}_seed{seed}"
        (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), output_dir / "checkpoints" / f"{run_tag}.pt")  # for experiment 8
        for breakdown, stock_name, day_name, mask in groups:
            metrics, cm = evaluate(y_test[mask], probabilities[mask])
            rows.append({
                **common, "Breakdown": breakdown, "Test stocks": stock_name,
                "Test days": day_name, "Test samples": int(mask.sum()), **metrics,
            })
            if breakdown == "overall":
                save_confusion_matrix(cm, output_dir / "confusion" / f"{run_tag}_confusion.csv")

        overall = rows[-len(groups)]
        print(
            f"  train {train_name:>6} | {setting.tag():<36} | seed {seed} | "
            f"best epoch {fit['best_epoch']:2d}/{fit['epochs_run']:2d} | "
            f"val F1={100 * val_f1:5.2f} | test acc={overall['Accuracy (%)']:5.2f} "
            f"F1={overall['Macro F1-score (%)']:5.2f} MCC={overall['MCC']:.3f} "
            f"({train_seconds:.0f}s)"
        )

    del X_train, X_val, X_test
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------
# 6. EXPERIMENTS AND SUMMARY
# ---------------------------------------------------------------------

def experiment_settings(name, base):
    if name == "default":
        return [base]
    if name == "depth":
        return [replace(base, depth=n) for n in DEPTHS]
    if name == "history":
        return [replace(base, history=L) for L in HISTORIES]
    if name == "horizon":
        return [replace(base, horizon=h) for h in HORIZONS]
    if name == "imbalance":
        return [replace(base, weighted=w) for w in (True, False)]
    if name == "normalisation":
        others = [n for n in NORMALISATIONS if n != base.normalisation]
        return [base] + [replace(base, normalisation=n) for n in others]
    raise ValueError(f"Unknown experiment {name!r}")


def setting_label(row):
    """What the experiment varied, for the results table."""
    return {
        "default": "default",
        "depth": f"N = {row['Levels N']}",
        "history": f"L = {row['History L']}",
        "horizon": f"h = {row['Horizon h']}",
        "imbalance": row["Loss"],
        "normalisation": f"{row['Normalisation']} z-score",
        "transfer": f"train on stock {row['Train stocks']}",
        "loso": f"hold out stock {row['Held-out stock']}",
    }[row["Experiment"]]


GROUP_KEYS = [
    "Experiment", "Train stocks", "Held-out stock", "Levels N", "History L", "Horizon h",
    "Loss", "Normalisation", "Breakdown", "Test stocks", "Test days",
]


def summarise(results):
    """Mean and std over seeds for every run and breakdown."""
    grouped = results.groupby(GROUP_KEYS, sort=False)
    mean = grouped[METRICS].mean().reset_index()
    std = grouped[METRICS].std().reset_index()
    mean["Seeds"] = grouped.size().values
    return mean, std


def results_table(mean, std):
    """Reported columns only, mean +/- std over seeds, one block per test stock."""
    keep = mean["Breakdown"].isin(("overall", "stock")).values
    mean, std = mean[keep].reset_index(drop=True), std[keep].reset_index(drop=True)
    table = pd.DataFrame({
        "Experiment": mean["Experiment"],
        "Setting": mean.apply(setting_label, axis=1),
        "Test stock": mean["Test stocks"],
        "Horizon h": mean["Horizon h"],
    })
    for metric in METRICS:
        digits = 3 if metric in ("MCC", "ROC-AUC (macro OvR)", "Directional ROC-AUC") else 2
        table[metric] = [
            f"{m:.{digits}f} ± {s:.{digits}f}" if n > 1 else f"{m:.{digits}f}"
            for m, s, n in zip(mean[metric], std[metric].fillna(0), mean["Seeds"])
        ]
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


def run_ig(base, arch, seeds, alpha, device, output_dir):
    """Experiment 8 for the base setting (all five stocks): train each seed's model unless its checkpoint
    exists, then Integrated Gradients on the same sampled windows as the other models."""
    for seed in seeds:
        tag = f"train-pooled_test-all_{base.tag()}_{arch.tag()}_seed{seed}"
        if not (output_dir / "checkpoints" / f"{tag}.pt").exists():
            run_one(base, STOCKS, STOCKS, (seed,), alpha, device, output_dir, arch)
    data = {split: make_windows(base, STOCKS, (day,), device)
            for split, day in (("val", VAL_DAY), ("day9", TEST_DAYS[0]), ("day10", TEST_DAYS[1]))}
    idx = ig_indices({s: len(d[1]) for s, d in data.items()}, base.horizon)
    maps, checks = {}, []
    for seed in seeds:
        tag = f"train-pooled_test-all_{base.tag()}_{arch.tag()}_seed{seed}"
        model = MLP(base.history * 4 * base.depth, arch.hidden,
                    batch_norm=arch.batch_norm, dropout=arch.dropout).to(device)
        model.load_state_dict(torch.load(output_dir / "checkpoints" / f"{tag}.pt",
                                         map_location=device, weights_only=True))
        model.eval()
        for split, (X, ends, _, _) in data.items():
            start = time.perf_counter()
            maps[(seed, split)], err = ig_map(lambda x: model(x.reshape(len(x), -1)),
                                              X, ends[torch.as_tensor(idx[split], device=device)], base.history)
            checks.append(dict(seed=seed, split=split, completeness_median_rel_err=err))
            print(f"  IG seed {seed} {split}: completeness error {err:.3f} ({time.perf_counter() - start:.0f}s)")
    write_ig(maps, checks, output_dir / "ig" / f"{base.tag()}_{arch.tag()}", base.history, "MLP")


def run_experiments(args):
    output_dir = args.output_dir
    (output_dir / "confusion").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    base = Setting(
        depth=args.depth, history=args.history, horizon=args.horizon,
        weighted=not args.unweighted, normalisation=args.normalisation,
    )
    base.validate()
    arch = arch_from_args(args)
    print(f"Architecture: {arch}")
    experiments = EXPERIMENTS if "all" in args.experiment else args.experiment

    cache, all_rows = {}, []
    for experiment in experiments:
        if experiment == "ig":
            continue  # experiment 8 runs after the sweeps, on the base-setting models
        print(f"\n=== {experiment} ===")
        if experiment == "transfer":      # train on one stock, test on all five
            runs = [(base, (s,), STOCKS) for s in STOCKS]
        elif experiment == "loso":        # leave one stock out: train on the other four, test on all five
            runs = [(base, tuple(t for t in STOCKS if t != s), STOCKS) for s in STOCKS]
        else:
            runs = [(s, STOCKS, STOCKS) for s in experiment_settings(experiment, base)]
        for setting, train, test in runs:
            key = (setting, train, test)
            if key not in cache:
                cache[key] = run_one(setting, train, test, args.seeds,
                                     args.weight_alpha, device, output_dir, arch)
            else:
                print(f"  (reused) {setting.tag()}")
            all_rows += [{"Experiment": experiment, **row} for row in cache[key]]

    if all_rows:
        label = "all" if "all" in args.experiment else "-".join(e for e in experiments if e != "ig")
        run_name = f"{label}_base-{base.tag()}_{arch.tag()}"
        results = pd.DataFrame(all_rows)
        metrics_path = output_dir / f"metrics_{run_name}.csv"
        results.to_csv(metrics_path, index=False)

        mean, std = summarise(results)
        table = results_table(mean, std)
        results_path = output_dir / f"results_{run_name}.csv"
        table.to_csv(results_path, index=False, encoding="utf-8-sig")  # "±" in Excel
        write_matrices(results, output_dir, run_name)

        with pd.option_context("display.width", 250, "display.max_columns", 20):
            print(f"\nRESULTS (test days 9-10; mean ± std over {len(args.seeds)} seeds)")
            print(table.to_string(index=False))
        print(f"\nSaved: {metrics_path.resolve()}\n       {results_path.resolve()}")
    if "ig" in experiments:
        print("\n=== ig (experiment 8) ===")
        run_ig(base, arch, args.seeds, args.weight_alpha, device, output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="MLP baseline on FI-2010.")
    parser.add_argument("--experiment", nargs="+", default=["default"],
                        choices=(*EXPERIMENTS, "all"))
    parser.add_argument("--levels", "--depth", dest="depth", type=int, default=10,
                        help="LOB levels N: book columns 0 .. 4N-1 (N = 2 -> columns 0-7).")
    parser.add_argument("--history", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=10,
                        help="Events: 10, 20, 30, 50, 100 (notebook 1, 2, 3, 5, 10).")
    parser.add_argument("--normalisation", choices=NORMALISATIONS, default="train-only")
    parser.add_argument("--unweighted", action="store_true",
                        help="Plain cross-entropy instead of class-weighted (Eq. 5).")
    parser.add_argument("--weight-alpha", type=float, default=WEIGHT_ALPHA)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    # Network and training. --arch picks a preset; the flags below override it.
    parser.add_argument("--arch", choices=tuple(ARCHS), default="improved",
                        help="improved (default) or notebook (the original MLP).")
    parser.add_argument("--hidden", type=int, nargs="+", help="hidden-layer sizes")
    # --batch-norm / --no-batch-norm (two flags rather than BooleanOptionalAction, so Python 3.8 works)
    parser.add_argument("--batch-norm", dest="batch_norm", action="store_const", const=True, default=None)
    parser.add_argument("--no-batch-norm", dest="batch_norm", action="store_const", const=False)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int, help="maximum epochs")
    parser.add_argument("--patience", type=int, help="early-stopping patience (0 = off)")
    return parser.parse_args()


def arch_from_args(args):
    arch = ARCHS[args.arch]
    overrides = {
        "hidden": tuple(args.hidden) if args.hidden else None,
        "batch_norm": args.batch_norm, "dropout": args.dropout,
        "weight_decay": args.weight_decay, "lr": args.lr,
        "batch_size": args.batch_size, "epochs": args.epochs, "patience": args.patience,
    }
    return replace(arch, **{k: v for k, v in overrides.items() if v is not None})


if __name__ == "__main__":
    run_experiments(parse_args())
