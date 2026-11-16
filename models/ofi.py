#!/usr/bin/env python3
"""
OFI + logistic regression: the non-deep baseline of the FI-2010 LOB study
(mid-term report, Section 3.1.2 item 1; research question 1).

Pipeline
--------
1. Data: IndividualBenchmarkDatasetsComplete/DecPre. Each file holds one stock
   on one FI-2010 day: day 1 = Training/Day 0, day d >= 2 = Testing/Day {d-2}.
   DecPre is raw prices and volumes up to one constant scale that is the same
   in every file, so the price comparisons and volume changes OFI needs are
   exact. (The released Z-score files use different statistics in each fold,
   so they are not used for OFI.) Labels are identical in all three releases.
2. Split (report Section 3.1.1): train days 1-7, validation day 8, test days
   9-10. Every feature window lies inside a single trading day, and the team's
   window rules apply (as in cnn.py / deepLOB.py / transLOB.py): the first
   row of a stock-day is never a window end and the label horizon (h / 10
   rows) must stay inside the stock-day.
   Protocol: ONE model is fitted on all five stocks and scored on each
   stock's test data separately (as in the FI-2010 and DeepLOB papers).
   --experiment transfer instead fits on one stock and tests on all five.
3. Features (--ofi, default "cks"). A sample at snapshot t with history L
   sees the same snapshots X_(t-L+1 : t) as the neural models. For each level
   1..N, a per-snapshot series is summed (OFI) or averaged (OBI) over the
   last w steps, for every w in OFI_WINDOWS below L - 1 plus w = L - 1.

     cks      Cont, Kukanov & Stoikov (2014) order-flow imbalance, one series
              per level as in Xu, Gould & Howison (2019). The increment e_n
              compares snapshot n with snapshot n-1. Bid part: q^b_n if the
              bid rose, -q^b_(n-1) if it fell, q^b_n - q^b_(n-1) if unchanged.
              The ask part mirrors it and enters with the opposite sign.
              Window sums are divided by the average depth over the window
              (Cont, Cucuringu & Zhang 2023) unless --raw-ofi.
     obi      order-book (queue) imbalance (q^b - q^a) / (q^b + q^a) per
              level, averaged over each window. A state, not a flow, and
              scale-free already.
     cks+obi  both feature blocks.
4. Model: training-only z-score (StandardScaler fitted on days 1-7) followed by
   multinomial logistic regression with class weights
   w_k = (n / (3 n_k)) ** alpha; alpha = 1 is Eq. (5) of the report. The
   inverse regularisation strength C is chosen by macro-F1 on day 8.
5. Metrics: the same columns as the MLP/CNN notebooks, for days 9-10 together,
   for each test day and for each test stock, plus parameter count and
   inference time per sample (metrics_*.csv). results_*.csv keeps only the
   reported columns (horizon, accuracy, macro F1, MCC, macro precision,
   macro recall, ROC-AUC OvR, directional AUC), one block per test stock.

Logistic regression with lbfgs is deterministic, so each setting is one run
(the standard deviation over seeds is zero by construction).

Usage
-----
    python ofi.py                              # default setting
    python ofi.py --experiment all             # every sweep
    python ofi.py --experiment ofi-type --depth 1
    python ofi.py --experiment depth history --ofi cks+obi
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------

DATA_DIR = Path("IndividualBenchmarkDatasetsComplete/DecPre")
OUTPUT_DIR = Path("ofi_results")

STOCKS = (1, 2, 3, 4, 5)
TRAIN_DAYS = (1, 2, 3, 4, 5, 6, 7)
VAL_DAY = 8
TEST_DAYS = (9, 10)

N_LEVELS = 10
CLASS_NAMES = ("Up", "Stationary", "Down")  # FI-2010 labels 1, 2, 3 -> 0, 1, 2

# Horizon in events -> label row. The MLP/CNN notebooks call these horizons
# 1, 2, 3, 5, 10, so their "horizon 10" is h = 100 here.
LABEL_ROWS = {10: 144, 20: 145, 30: 146, 50: 147, 100: 148}

# Sub-windows, in steps. The full window (L - 1) is always added.
OFI_WINDOWS = (1, 2, 5, 10, 20, 50)

# Feature families: CKS order-flow imbalance, order-book imbalance, or both.
OFI_TYPES = ("cks", "obi", "cks+obi")

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
WEIGHT_ALPHA = 1.0

# One-factor-at-a-time sweeps around the default (report Section 3.1.3).
DEPTHS = (1, 2, 3, 5, 10)
HISTORIES = (10, 20, 50, 100)
HORIZONS = (10, 20, 30, 50, 100)
EXPERIMENTS = (
    "default", "ofi-type", "depth", "history", "horizon",
    "imbalance", "normalisation", "transfer", "loso", "ig",
)

# Columns kept in results_*.csv (after the identifying columns).
RESULT_COLUMNS = [
    "Horizon h", "Accuracy (%)", "Macro F1-score (%)", "MCC",
    "Macro Precision (%)", "Macro Recall (%)",
    "ROC-AUC (macro OvR)", "Directional ROC-AUC",
]


@dataclass(frozen=True)
class Setting:
    depth: int = 10          # N, LOB levels used
    history: int = 100       # L, snapshots in the window
    horizon: int = 10        # h, label horizon in events
    weighted: bool = True    # class-weighted CE (Eq. 5) or plain CE
    depth_scaled: bool = True
    ofi: str = "cks"         # feature family, see OFI_TYPES

    def validate(self):
        if not 1 <= self.depth <= N_LEVELS:
            raise ValueError(f"depth must be in 1..{N_LEVELS}")
        if self.history < 2:
            raise ValueError("history must be >= 2 (OFI needs two snapshots)")
        if self.horizon not in LABEL_ROWS:
            raise ValueError(f"horizon must be one of {tuple(LABEL_ROWS)}")
        if self.ofi not in OFI_TYPES:
            raise ValueError(f"ofi must be one of {tuple(OFI_TYPES)}")

    @property
    def windows(self):
        full = self.history - 1
        return tuple(sorted({w for w in OFI_WINDOWS if w < full} | {full}))

    @property
    def uses_cks(self):
        return self.ofi in ("cks", "cks+obi")

    @property
    def uses_obi(self):
        return self.ofi in ("obi", "cks+obi")

    @property
    def loss(self):
        return "Weighted CE" if self.weighted else "Standard CE"

    @property
    def scaling(self):
        if not self.uses_cks:
            return "scale-free"
        return "depth-scaled" if self.depth_scaled else "raw"

    def feature_index(self):
        """(block, level, window) of every column the classifier sees."""
        blocks = (["cks"] if self.uses_cks else []) + (["obi"] if self.uses_obi else [])
        return [
            (block, m, w)
            for block in blocks
            for w in self.windows
            for m in range(1, self.depth + 1)
        ]

    def tag(self):
        return (
            f"{self.ofi}_N{self.depth}_L{self.history}_h{self.horizon}_"
            f"{'wce' if self.weighted else 'ce'}_{self.scaling}"
        )


# ---------------------------------------------------------------------
# 2. DATA LOADING (one stock, one day per file)
# ---------------------------------------------------------------------

def day_path(data_dir, stock, day):
    parts = ("Training", "Day 0") if day == 1 else ("Testing", f"Day {day - 2}")
    return data_dir.joinpath(*parts, f"stock{stock}.txt")


@lru_cache(maxsize=None)
def load_day(data_dir, stock, day):
    """
    Return (book, labels) for one stock-day.

    book:   (n, 40) in FI-2010 order [ask p, ask v, bid p, bid v] x 10 levels.
    labels: (n, 5) class indices in {0, 1, 2}, one column per LABEL_ROWS entry.
    """
    path = day_path(data_dir, stock, day)
    if not path.is_file():
        raise FileNotFoundError(path)

    wanted = set(range(4 * N_LEVELS)) | set(LABEL_ROWS.values())
    rows = {}
    with path.open("r", encoding="utf-8") as file:
        for index, line in enumerate(file):
            if index in wanted:
                rows[index] = np.array(line.split(), dtype=np.float64)

    if len(rows) != len(wanted):
        raise ValueError(f"Missing feature or label rows in {path}")

    book = np.stack([rows[i] for i in range(4 * N_LEVELS)], axis=1)
    raw_labels = np.stack(
        [rows[LABEL_ROWS[h]] for h in sorted(LABEL_ROWS)], axis=1
    )

    if not np.isin(raw_labels, (1.0, 2.0, 3.0)).all():
        raise ValueError(f"Unexpected class labels in {path}")
    if not (book[:, 0] > book[:, 2]).all():
        raise ValueError(f"Best ask <= best bid in {path}: wrong row layout?")
    if (book[:, 1::2] <= 0).any():
        raise ValueError(f"Non-positive volumes in {path}: use DecPre data")

    return book, raw_labels.astype(np.int64) - 1


# ---------------------------------------------------------------------
# 3. OFI FEATURES
# ---------------------------------------------------------------------

def book_levels(book, depth):
    """Ask price, ask volume, bid price, bid volume for levels 1..depth."""
    return tuple(book[:, k:4 * depth:4] for k in range(4))


def cks_increments(book, depth):
    """
    Per-level CKS order-flow increments e_n (n >= 1); e_0 = 0. Shape (n, depth).
    Cont, Kukanov & Stoikov (2014), applied level by level.
    """
    ask_p, ask_v, bid_p, bid_v = book_levels(book, depth)
    bid_up, bid_down = bid_p[1:] > bid_p[:-1], bid_p[1:] < bid_p[:-1]
    ask_up, ask_down = ask_p[1:] > ask_p[:-1], ask_p[1:] < ask_p[:-1]

    bid_flow = np.where(
        bid_up, bid_v[1:],
        np.where(bid_down, -bid_v[:-1], bid_v[1:] - bid_v[:-1]),
    )
    ask_flow = np.where(
        ask_down, ask_v[1:],
        np.where(ask_up, -ask_v[:-1], ask_v[1:] - ask_v[:-1]),
    )

    e = np.zeros_like(ask_p)
    e[1:] = bid_flow - ask_flow
    return e


def window_sums(series, t, windows, mean=False):
    """Sum (or mean) of series[t-w+1 .. t] for each w, stacked by window."""
    prefix = np.vstack([np.zeros((1, series.shape[1])), np.cumsum(series, axis=0)])
    return np.concatenate(
        [(prefix[t + 1] - prefix[t + 1 - w]) / (w if mean else 1) for w in windows],
        axis=1,
    )


def window_depth(book, depth, t, history):
    """Average one-side depth over levels 1..N and snapshots t-L+1..t."""
    _, ask_v, _, bid_v = book_levels(book, depth)
    snapshot_depth = (ask_v + bid_v).mean(axis=1, keepdims=True) / 2
    return window_sums(snapshot_depth, t, (history,), mean=True)


def ofi_features(book, setting):
    """
    Features for every usable window end t of one stock-day.

    Window rules of the team's loader (lobrl.data.window_ends), so every model
    is scored on the same samples: the window t-L+1..t lies inside the day,
    t is never the day's first row (its released label is a placeholder), and
    the label horizon (h / 10 rows) stays inside the day: t <= n - 1 - h / 10.

    Returns X (one row per t, columns in setting.feature_index() order) and
    the snapshot indices t, so the label of row i is labels[t[i]] (the last
    snapshot of the window, as in the neural notebooks).
    """
    depth, history = setting.depth, setting.history
    t = np.arange(max(history - 1, 1), len(book) - setting.horizon // 10)
    blocks = []

    if setting.uses_cks:
        X = window_sums(cks_increments(book, depth), t, setting.windows)
        if setting.scaling == "depth-scaled":
            X = X / window_depth(book, depth, t, history)
        blocks.append(X)

    if setting.uses_obi:
        _, ask_v, _, bid_v = book_levels(book, depth)
        imbalance = (bid_v - ask_v) / (bid_v + ask_v)
        blocks.append(window_sums(imbalance, t, setting.windows, mean=True))

    return np.concatenate(blocks, axis=1), t


def build_dataset(data_dir, stocks, days, setting):
    """Stack day-bounded samples. tags[:, 0] = stock, tags[:, 1] = day."""
    label_column = sorted(LABEL_ROWS).index(setting.horizon)
    Xs, ys, tags = [], [], []

    for stock in stocks:
        for day in days:
            book, labels = load_day(data_dir, stock, day)
            X, t = ofi_features(book, setting)
            Xs.append(X)
            ys.append(labels[t, label_column])
            tags.append(np.tile((stock, day), (len(t), 1)))

    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(tags)


# ---------------------------------------------------------------------
# 4. MODEL AND HYPERPARAMETER SELECTION
# ---------------------------------------------------------------------

def class_weights(y, alpha):
    """w_k = (n / (3 n_k)) ** alpha, from training labels only."""
    counts = np.bincount(y, minlength=3)
    if (counts == 0).any():
        raise ValueError("Cannot compute class weights: a class is missing")
    return {k: (len(y) / (3 * counts[k])) ** alpha for k in range(3)}


def make_model(C, weights):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight=weights, max_iter=2000),
    )


def fit_and_select(X_train, y_train, X_val, y_val, setting, alpha):
    """Fit one model per C on days 1-7; keep the best macro-F1 on day 8."""
    weights = class_weights(y_train, alpha) if setting.weighted else None
    best = None

    for C in C_GRID:
        model = make_model(C, weights)
        model.fit(X_train, y_train)
        val_f1 = f1_score(
            y_val, model.predict(X_val),
            labels=[0, 1, 2], average="macro", zero_division=0,
        )
        if best is None or val_f1 > best[0]:
            best = (val_f1, C, model)

    return best


def count_parameters(model):
    classifier = model[-1]
    return classifier.coef_.size + classifier.intercept_.size


def time_inference(model, X, repeats=3):
    """Best-of-`repeats` predict_proba time, in microseconds per sample."""
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(X)
        best = min(best, time.perf_counter() - start)
    return 1e6 * best / len(X)


# ---------------------------------------------------------------------
# 5. EVALUATION: SAME METRICS AND CLASS ORDER AS THE NOTEBOOKS
# ---------------------------------------------------------------------

def evaluate(y_true, probabilities):
    y_pred = probabilities.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    up_total, down_total = cm[0].sum(), cm[2].sum()
    active = y_true != 1

    metrics = {
        "Accuracy (%)": 100 * accuracy_score(y_true, y_pred),
        "Macro Precision (%)": 100 * precision_score(
            y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
        ),
        "Macro Recall (%)": 100 * recall_score(
            y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
        ),
        "Macro F1-score (%)": 100 * f1_score(
            y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
        ),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ROC-AUC (macro OvR)": np.nan,
        "Directional ROC-AUC": np.nan,
        "Up predicted Up (%)": (
            100 * cm[0, 0] / up_total if up_total else np.nan
        ),
        "Down predicted Down (%)": (
            100 * cm[2, 2] / down_total if down_total else np.nan
        ),
        "Up or Stationary / actual Up (%)": (
            100 * (cm[0, 0] + cm[0, 1]) / up_total if up_total else np.nan
        ),
        "Down or Stationary / actual Down (%)": (
            100 * (cm[2, 2] + cm[2, 1]) / down_total if down_total else np.nan
        ),
    }

    if len(np.unique(y_true)) == 3:
        metrics["ROC-AUC (macro OvR)"] = roc_auc_score(
            y_true, probabilities, labels=[0, 1, 2],
            multi_class="ovr", average="macro",
        )
    if active.any() and len(np.unique(y_true[active])) == 2:
        metrics["Directional ROC-AUC"] = roc_auc_score(
            (y_true[active] == 0).astype(int),
            probabilities[active, 0] - probabilities[active, 2],
        )

    return metrics, cm


def save_confusion_matrix(cm, path):
    pd.DataFrame(
        cm,
        index=[f"Actual {name}" for name in CLASS_NAMES],
        columns=[f"Predicted {name}" for name in CLASS_NAMES],
    ).to_csv(path)


def coefficient_table(model, setting):
    """Standardised LR coefficients (per one training-set std of the feature)."""
    table = pd.DataFrame(
        setting.feature_index(), columns=["Block", "Level", "Window"]
    )
    for name, row in zip(CLASS_NAMES, model[-1].coef_):
        table[name] = row
    table["Up - Down"] = table["Up"] - table["Down"]
    return table


# ---------------------------------------------------------------------
# 6. ONE TRAINING RUN
# ---------------------------------------------------------------------

def run_one(data_dir, setting, train_stocks, test_stocks, alpha, output_dir,
            save_coefficients=False):
    """Fit on train_stocks (days 1-7, C from day 8), test on test_stocks."""
    setting.validate()
    train_name = (
        "pooled" if len(train_stocks) == len(STOCKS) else
        "+".join(map(str, train_stocks))
    )
    test_name = (
        "all" if len(test_stocks) == len(STOCKS) else
        "+".join(map(str, test_stocks))
    )

    feature_start = time.perf_counter()
    X_train, y_train, _ = build_dataset(data_dir, train_stocks, TRAIN_DAYS, setting)
    X_val, y_val, _ = build_dataset(data_dir, train_stocks, (VAL_DAY,), setting)
    X_test, y_test, tags = build_dataset(data_dir, test_stocks, TEST_DAYS, setting)
    n_all = len(X_train) + len(X_val) + len(X_test)
    feature_us = 1e6 * (time.perf_counter() - feature_start) / n_all

    val_f1, C, model = fit_and_select(
        X_train, y_train, X_val, y_val, setting, alpha
    )
    probabilities = model.predict_proba(X_test)
    inference_us = time_inference(model, X_test)

    common = {
        "Model": "OFI + LR",
        "OFI type": setting.ofi,
        "Train stocks": train_name,
        "Held-out stock": next(iter(set(STOCKS) - set(train_stocks))) if len(train_stocks) == len(STOCKS) - 1 else "",
        "Depth N": setting.depth,
        "History L": setting.history,
        "Horizon h": setting.horizon,
        "Loss": setting.loss,
        "Weight alpha": alpha if setting.weighted else np.nan,
        "OFI scaling": setting.scaling,
        "Features": len(setting.feature_index()),
        "C": C,
        "Val macro F1 (%)": 100 * val_f1,
        "Train samples": len(X_train),
        "Params": count_parameters(model),
        "Inference (us/sample)": inference_us,
        "Features (us/sample)": feature_us,
    }

    # Evaluation groups: all test data, each test day, each test stock.
    everything = np.ones(len(y_test), dtype=bool)
    groups = [("overall", test_name, "9-10", everything)]
    groups += [
        ("day", test_name, str(day), tags[:, 1] == day) for day in TEST_DAYS
    ]
    if len(test_stocks) > 1:
        groups += [
            ("stock", str(stock), "9-10", tags[:, 0] == stock)
            for stock in test_stocks
        ]

    rows = []
    run_tag = f"train-{train_name}_test-{test_name}_{setting.tag()}"
    for breakdown, stock_name, day_name, mask in groups:
        metrics, cm = evaluate(y_test[mask], probabilities[mask])
        rows.append({
            **common,
            "Breakdown": breakdown,
            "Test stocks": stock_name,
            "Test days": day_name,
            "Test samples": int(mask.sum()),
            **metrics,
        })
        if breakdown == "overall":
            save_confusion_matrix(
                cm, output_dir / "confusion" / f"{run_tag}_confusion.csv"
            )

    if save_coefficients:
        coefficient_table(model, setting).to_csv(
            output_dir / "coefficients" / f"{run_tag}_coefficients.csv",
            index=False,
        )

    headline = rows[0]
    print(
        f"  train {train_name:>6} | {setting.tag():<42} | C={C:<6g} "
        f"val F1={100 * val_f1:5.2f} | test acc={headline['Accuracy (%)']:5.2f} "
        f"F1={headline['Macro F1-score (%)']:5.2f} MCC={headline['MCC']:.3f}"
    )
    return rows, model


# ---------------------------------------------------------------------
# 7. EXPERIMENTS
# ---------------------------------------------------------------------

def experiment_settings(name, base):
    if name == "default":
        return [base]
    if name == "ofi-type":
        return [replace(base, ofi=kind) for kind in OFI_TYPES]
    if name == "depth":
        return [replace(base, depth=n) for n in DEPTHS]
    if name == "history":
        return [replace(base, history=L) for L in HISTORIES]
    if name == "horizon":
        return [replace(base, horizon=h) for h in HORIZONS]
    if name == "imbalance":
        return [replace(base, weighted=w) for w in (True, False)]
    if name == "normalisation":
        # Depth scaling only touches the CKS block; OBI alone is scale-free.
        if not base.uses_cks:
            return [base]
        return [replace(base, depth_scaled=s) for s in (True, False)]
    raise ValueError(f"Unknown experiment {name!r}")


def run_experiments(args):
    data_dir = args.data_dir
    output_dir = args.output_dir
    for sub in ("confusion", "coefficients"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    base = Setting(
        depth=args.depth,
        history=args.history,
        horizon=args.horizon,
        weighted=not args.unweighted,
        depth_scaled=not args.raw_ofi,
        ofi=args.ofi,
    )
    base.validate()

    experiments = EXPERIMENTS if "all" in args.experiment else args.experiment

    cache, models = {}, {}  # the default setting is shared by several sweeps
    all_rows = []

    for experiment in experiments:
        if experiment == "ig":
            continue  # experiment 8 runs after the sweeps, on the base-setting model
        print(f"\n=== {experiment} ===")

        if experiment == "transfer":
            # Train on one stock, test on all five (DeepLOB-style pairwise).
            runs = [(base, (s,), STOCKS) for s in STOCKS]
        elif experiment == "loso":
            # Leave one stock out: train on the other four, test on all five.
            runs = [(base, tuple(t for t in STOCKS if t != s), STOCKS) for s in STOCKS]
        else:
            # One model on all five stocks, scored on each stock separately.
            runs = [
                (setting, STOCKS, STOCKS)
                for setting in experiment_settings(experiment, base)
            ]

        for setting, train, test in runs:
            key = (setting, train, test)
            if key not in cache:
                cache[key], models[key] = run_one(
                    data_dir, setting, train, test, args.weight_alpha,
                    output_dir,
                    # Coefficients for the base setting and its OFI variants.
                    save_coefficients=(replace(setting, ofi=base.ofi) == base),
                )
            else:
                print(f"  (reused) train {train} | {setting.tag()}")
            all_rows += [{"Experiment": experiment, **row} for row in cache[key]]

    if all_rows:
        report_runs(all_rows, args, experiments, base, output_dir)
    if "ig" in experiments:
        print("\n=== ig (experiment 8) ===")
        key = (base, STOCKS, STOCKS)
        model = models[key] if key in models else run_one(
            data_dir, base, STOCKS, STOCKS, args.weight_alpha, output_dir)[1]
        run_ig(base, model, data_dir, output_dir)


def report_runs(all_rows, args, experiments, base, output_dir):
    # One file per invocation, so a partial run never overwrites a sweep.
    label = "all" if "all" in args.experiment else "-".join(e for e in experiments if e != "ig")
    results = pd.DataFrame(all_rows)
    metrics_path = output_dir / f"metrics_pooled_{label}_base-{base.tag()}.csv"
    results.to_csv(metrics_path, index=False)
    results_path = output_dir / f"results_{label}_base-{base.tag()}.csv"
    results_table(results).to_csv(results_path, index=False)
    write_matrices(results, output_dir, f"{label}_base-{base.tag()}")

    headline = results[results["Breakdown"] == "overall"]
    columns = [
        "Experiment", "OFI type", "Train stocks", "Test stocks",
        "Depth N", "History L", "Horizon h", "Loss", "OFI scaling",
        "Features", "C", "Val macro F1 (%)", "Accuracy (%)",
        "Macro F1-score (%)", "MCC", "Params", "Inference (us/sample)",
    ]
    print("\nHEADLINE RESULTS (test days 9-10)")
    print(headline[columns].to_string(
        index=False, float_format=lambda value: f"{value:.4g}"
    ))
    print(f"\nSaved: {metrics_path.resolve()}\n       {results_path.resolve()}")


def setting_label(row):
    """What the experiment varied, for the results table."""
    return {
        "default": "default",
        "ofi-type": row["OFI type"],
        "depth": f"N = {row['Depth N']}",
        "history": f"L = {row['History L']}",
        "horizon": f"h = {row['Horizon h']}",
        "imbalance": row["Loss"],
        "normalisation": row["OFI scaling"],
        "transfer": f"train on stock {row['Train stocks']}",
        "loso": f"hold out stock {row['Held-out stock']}",
    }[row["Experiment"]]


def results_table(results):
    """Reported columns only: all five stocks together, then each test stock."""
    table = results[results["Breakdown"].isin(("overall", "stock"))].copy()
    table["Setting"] = table.apply(setting_label, axis=1)
    table = table.rename(columns={"Test stocks": "Test stock"})
    return table[["Experiment", "OFI type", "Setting", "Test stock", *RESULT_COLUMNS]].round(4)


def write_matrices(results, out, name):
    """Macro-F1 matrices: transfer = train stock x test stock; loso = held-out stock x test stock."""
    for experiment in ("transfer", "loso"):
        rows = results[(results["Experiment"] == experiment) & (results["Breakdown"] == "stock")]
        if len(rows):
            key = "Train stocks" if experiment == "transfer" else "Held-out stock"
            matrix = rows.pivot_table(index=key, columns="Test stocks", values="Macro F1-score (%)", aggfunc="mean")
            matrix.to_csv(out / f"{experiment}_macro_f1_{name}.csv")
            print(f"\n{experiment} macro F1 (%) - rows: {key.lower()}, columns: test stock")
            print(matrix.round(2).to_string())


# ---------------------------------------------------------------------
# 8. EXPERIMENT 8: INTEGRATED GRADIENTS
# ---------------------------------------------------------------------
# Same definition as for the neural models (cnn.py, deepLOB.py, transLOB.py, mlp.py): attribution of the
# predicted class's logit, baseline = the training-mean input (0 after the StandardScaler), shares of the mean
# |attribution| over 8000 windows per split drawn with default_rng(horizon) in the order val, day9, day10
# (the same windows as the other models). For logistic regression the logit is linear in the scaled
# features z, so Integrated Gradients is exact: attribution_j = z_j * w_cj (completeness error 0).
# Every OFI feature belongs to one level and one window (the last w steps), so the shares answer
# "which levels" and "how far back" like the level / lag shares of the neural models.
IG_SPLITS = ("val", "day9", "day10")
IG_WINDOWS = 8000
SURFACE, INK, INK2, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def ig_indices(lengths, horizon, windows=IG_WINDOWS):
    rng = np.random.default_rng(horizon)
    return {s: np.sort(rng.choice(lengths[s], min(windows, lengths[s]), replace=False)) for s in IG_SPLITS}


def run_ig(setting, model, data_dir, output_dir):
    """Exact Integrated Gradients of the fitted OFI + LR model (all five stocks) -> output_dir/ig/<tag>/."""
    scaler, classifier = model[0], model[-1]
    days = {"val": (VAL_DAY,), "day9": (TEST_DAYS[0],), "day10": (TEST_DAYS[1],)}
    features = {split: build_dataset(data_dir, STOCKS, d, setting)[0] for split, d in days.items()}
    idx = ig_indices({s: len(X) for s, X in features.items()}, setting.horizon)
    maps, checks = {}, []
    for split, X in features.items():
        z = scaler.transform(X[idx[split]])
        logits = z @ classifier.coef_.T + classifier.intercept_
        target = logits.argmax(1)
        attribution = z * classifier.coef_[target]
        gap = logits[np.arange(len(z)), target] - classifier.intercept_[target]   # logit(x) - logit(baseline)
        error = np.median(np.abs(attribution.sum(1) - gap) / np.maximum(np.abs(gap), 1e-6))
        maps[split] = np.abs(attribution).mean(0)
        checks.append(dict(split=split, windows=len(z), completeness_median_rel_err=error))

    index = pd.DataFrame(setting.feature_index(), columns=["Block", "Level", "Window"])
    shares = []
    for split, m in (("val", maps["val"]), ("test", (maps["day9"] + maps["day10"]) / 2)):
        shares.append(index.assign(split=split, share=m / m.sum()))
    shares = pd.concat(shares, ignore_index=True)

    folder = output_dir / "ig" / setting.tag()
    folder.mkdir(parents=True, exist_ok=True)
    shares.to_csv(folder / "ig_features.csv", index=False, float_format="%.6f")
    tables = {}
    for name, key in (("levels", "Level"), ("windows", "Window"), ("blocks", "Block")):
        tables[name] = shares.groupby(["split", key], as_index=False)["share"].sum()
        tables[name].to_csv(folder / f"ig_{name}.csv", index=False, float_format="%.6f")
    pd.DataFrame(checks).to_csv(folder / "ig_check.csv", index=False, float_format="%.6f")

    def test_share(name, key):
        t = tables[name]
        return t[t["split"] == "test"].set_index(key)["share"]

    levels, windows, blocks = test_share("levels", "Level"), test_share("windows", "Window"), test_share("blocks", "Block")
    print(f"\nIntegrated Gradients - OFI + LR ({setting.tag()}, test days 9-10)")
    print("  share per level (%):   " + "  ".join(f"L{k} {100 * v:.1f}" for k, v in levels.items()))
    print("  share per window (%):  " + "  ".join(f"last {k} {100 * v:.1f}" for k, v in windows.items()))
    if len(blocks) > 1:
        print("  share per block (%):   " + "  ".join(f"{k} {100 * v:.1f}" for k, v in blocks.items()))
    print(f"  completeness error (median relative): {max(c['completeness_median_rel_err'] for c in checks):.1e}")
    plot_ig(levels, windows, folder, setting.tag())
    print(f"  saved to {folder.resolve()}")


def plot_ig(levels, windows, folder, tag):
    """ig_shares_test.png: share of |attribution| per level and per OFI window (one series each)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", facecolor=SURFACE)
    for ax, series, xlabel, title in (
        (axes[0], levels, "LOB level (1 = best quote)", "Share per level"),
        (axes[1], windows, "OFI window (last w steps)", "Share per window"),
    ):
        ax.set_facecolor(SURFACE)
        ax.bar(range(len(series)), 100 * series.values, width=0.6, color=SERIES, zorder=2)
        ax.set_xticks(range(len(series)), [str(k) for k in series.index])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Share of |attribution| (%)")
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    fig.suptitle(f"Integrated Gradients - OFI + LR ({tag}), test days 9-10", x=0.0, ha="left",
                 fontweight="bold", color=INK)
    fig.savefig(folder / "ig_shares_test.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="OFI + logistic regression baseline on FI-2010."
    )
    parser.add_argument(
        "--experiment", nargs="+", default=["default"],
        choices=(*EXPERIMENTS, "all"),
    )
    parser.add_argument("--ofi", choices=OFI_TYPES, default="cks",
                        help="Feature family of the default setting.")
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--history", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--unweighted", action="store_true",
                        help="Plain cross-entropy instead of class-weighted (Eq. 5).")
    parser.add_argument("--raw-ofi", action="store_true",
                        help="Default setting without depth scaling of CKS.")
    parser.add_argument("--weight-alpha", type=float, default=WEIGHT_ALPHA)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args())
