"""Common per-stock FI-2010 protocol for the CNN training notebook.

The temporal CNN architecture remains in lobrl.cnn. This protocol consumes
already split files; it never infers stock boundaries or interprets CF numbers.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lobrl.cnn import TemporalLOB_CNN, seed_everything
from lobrl.data import FI_HORIZONS, ROOT


@dataclass(frozen=True)
class BenchmarkConfig:
    data_dir: Path = ROOT / "IndividualBenchmarkDatasets/ZScore"
    train_day: int = 6
    test_days: tuple = (7, 8)
    stocks: tuple = (1, 2, 3, 4, 5)
    feature_rows: tuple = tuple(range(144))
    horizon: int = 10
    lookback: int = 100
    common_lookback: int | None = None  # align target endpoints across history ablations
    epochs: int = 10
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    weight_alpha: float = 0.5
    channels: int = 64
    dropout: float = 0.1
    seed: int = 42
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir: Path = ROOT / "cnn_results_all_stocks"

    def __post_init__(self):
        if not self.test_days or self.train_day in self.test_days:
            raise ValueError("Training and testing days must be disjoint")
        if len(set(self.test_days)) != len(self.test_days):
            raise ValueError("Testing days must be unique")
        if any(not isinstance(d, int) or d < 0 for d in (self.train_day, *self.test_days)):
            raise ValueError("Day folder indices must be nonnegative integers")
        if not self.stocks or len(set(self.stocks)) != len(self.stocks) or any(s not in range(1, 6) for s in self.stocks):
            raise ValueError("Choose unique stock IDs in 1..5")
        if (not self.feature_rows or len(set(self.feature_rows)) != len(self.feature_rows)
                or any(not isinstance(r, int) or r not in range(144) for r in self.feature_rows)):
            raise ValueError("Choose unique zero-based feature rows in 0..143")
        if self.horizon not in FI_HORIZONS:
            raise ValueError(f"Horizon must be one of {FI_HORIZONS}")
        if any(not isinstance(v, int) or v < 1 for v in (self.lookback, self.epochs, self.batch_size, self.channels)):
            raise ValueError("Lookback, epochs, batch size and channels must be positive integers")
        if self.common_lookback is not None and (
                not isinstance(self.common_lookback, int) or self.common_lookback < self.lookback):
            raise ValueError("common_lookback must be an integer >= lookback")
        if (not np.isfinite([self.learning_rate, self.weight_decay, self.weight_alpha, self.dropout]).all()
                or self.learning_rate <= 0 or self.weight_decay < 0 or self.weight_alpha < 0
                or not 0 <= self.dropout < 1 or self.num_workers < 0):
            raise ValueError("Invalid optimizer, weighting, dropout or worker configuration")


def stock_path(cfg, split, day, stock):
    return Path(cfg.data_dir) / split / f"Day {day}" / f"stock{stock}.txt"


def check_input_files(cfg):
    paths = [stock_path(cfg, split, day, stock) for stock in cfg.stocks
             for split, days in (("Training", (cfg.train_day,)), ("Testing", cfg.test_days))
             for day in days]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing per-stock input files under {Path(cfg.data_dir).resolve()}.\n"
            "For the repository's published dataset and default settings, run from the repository root:\n"
            "  python scripts/prepare_cnn_data.py\n"
            "For custom settings, pass --data-dir, --train-day, --test-days and --stocks to that script, "
            "or set CFG.data_dir to your existing per-stock dataset.\n"
            + "\n".join(missing))
    return paths


def load_stock_day(cfg, split, day, stock):
    """Accept [149, observations] or its transpose; labels 1/2/3 -> 0/1/2."""
    path = stock_path(cfg, split, day, stock)
    raw = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if raw.shape[0] != 149:
        if raw.shape[1] != 149:
            raise ValueError(f"{path}: expected one dimension of 149, got {raw.shape}")
        raw = raw.T
    labels = raw[144 + FI_HORIZONS.index(cfg.horizon)]
    features = raw[list(cfg.feature_rows)].T
    if not np.isfinite(features).all() or not np.isin(labels, (1, 2, 3)).all():
        raise ValueError(f"{path}: non-finite selected features or invalid labels")
    features = np.ascontiguousarray(features, dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError(f"{path}: selected features overflow float32")
    return features, labels.astype(np.int64) - 1


class StockWindows(Dataset):
    """Window each day separately; target is the released label at its endpoint.

    No horizon shift or extra tail trimming: the file already supplies the label
    for that horizon. A shared common_lookback aligns training/test target
    endpoints across history ablations without lengthening the model input.
    """
    def __init__(self, features, labels, lookback, common_lookback=None):
        self.target_start = (lookback if common_lookback is None else common_lookback) - 1
        if self.target_start < lookback - 1:
            raise ValueError("common_lookback must be >= lookback")
        if len(features) <= self.target_start:
            raise ValueError(f"Only {len(features)} observations for required history={self.target_start + 1}")
        self.x = torch.from_numpy(features)
        self.y = torch.from_numpy(labels)
        self.lookback = lookback

    @property
    def targets(self):
        return self.y[self.target_start:].numpy()

    def __len__(self):
        return len(self.y) - self.target_start

    def __getitem__(self, index):
        end = self.target_start + index + 1
        return self.x[end - self.lookback:end], self.y[end - 1]


def prepare_stock(cfg, stock):
    train = StockWindows(*load_stock_day(cfg, "Training", cfg.train_day, stock), cfg.lookback, cfg.common_lookback)
    tests = [StockWindows(*load_stock_day(cfg, "Testing", d, stock), cfg.lookback, cfg.common_lookback) for d in cfg.test_days]
    # Preserve supplied normalization; no statistics are fitted on test files.
    return train, tests


def make_loss(loss_name, targets, cfg):
    if loss_name == "Standard CE":
        return nn.CrossEntropyLoss()
    if loss_name != "Weighted CE":
        raise ValueError(f"Unknown loss: {loss_name}")
    counts = np.bincount(targets, minlength=3)
    weights = np.zeros(3, dtype=np.float64)
    present = counts > 0
    # Absent training classes receive zero weight; observed targets stay finite.
    weights[present] = (len(targets) / (3 * counts[present])) ** cfg.weight_alpha
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))


def train_model(cfg, train, loss_name):
    # Reset seed and instantiate fresh weights for each independent loss run.
    seed_everything(cfg.seed)
    model = TemporalLOB_CNN(len(cfg.feature_rows), cfg.channels, cfg.dropout).to(cfg.device)
    criterion = make_loss(loss_name, train.targets, cfg).to(cfg.device)
    loader = DataLoader(train, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers,
                        generator=torch.Generator().manual_seed(cfg.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    for _ in range(cfg.epochs):
        model.train()
        for features, targets in loader:
            features, targets = features.to(cfg.device), targets.to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    return model


RESULT_COLUMNS = [
    "Stock", "Loss", "Accuracy (%)", "Macro Precision (%)", "Macro Recall (%)",
    "Macro F1-score (%)", "MCC", "ROC-AUC (macro OvR)", "Directional ROC-AUC",
    "Up predicted Up (%)", "Down predicted Down (%)",
    "Up or Stationary / actual Up (%)", "Down or Stationary / actual Down (%)",
]


def evaluation_metrics(targets, probabilities):
    predicted = probabilities.argmax(axis=1)
    cm = confusion_matrix(targets, predicted, labels=[0, 1, 2])
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predicted, labels=[0, 1, 2], average="macro", zero_division=0)
    # Macro OvR is undefined if any class lacks positive or negative samples.
    aucs = []
    for c in range(3):
        binary = targets == c
        aucs.append(roc_auc_score(binary, probabilities[:, c]) if np.unique(binary).size == 2 else np.nan)
    directional = targets != 1
    binary = targets[directional] == 0
    direction_auc = (roc_auc_score(binary, probabilities[directional, 0] - probabilities[directional, 2])
                     if np.unique(binary).size == 2 else np.nan)

    def percentage(value, total):
        return 100 * value / total if total else np.nan

    values = [100 * accuracy_score(targets, predicted), 100 * precision, 100 * recall,
              100 * f1, matthews_corrcoef(targets, predicted), float(np.mean(aucs)), direction_auc,
              percentage(cm[0, 0], cm[0].sum()), percentage(cm[2, 2], cm[2].sum()),
              percentage(cm[0, :2].sum(), cm[0].sum()), percentage(cm[2, 1:].sum(), cm[2].sum())]
    return dict(zip(RESULT_COLUMNS[2:], values)), cm


@torch.no_grad()
def evaluate_model(model, tests, cfg):
    model.eval()
    targets, probabilities = [], []
    for dataset in tests:
        for x, y in DataLoader(dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers):
            probabilities.append(model(x.to(cfg.device)).softmax(dim=1).cpu().numpy())
            targets.append(y.numpy())
    return evaluation_metrics(np.concatenate(targets), np.concatenate(probabilities))


def run_experiments(cfg):
    check_input_files(cfg)
    rows, confusions = [], {}
    for stock in cfg.stocks:
        train, tests = prepare_stock(cfg, stock)
        for loss_name, slug in (("Standard CE", "standard"), ("Weighted CE", "weighted")):
            model = train_model(cfg, train, loss_name)
            metrics, cm = evaluate_model(model, tests, cfg)
            rows.append({"Stock": f"Stock {stock}", "Loss": loss_name, **metrics})
            confusions[f"stock{stock}_{slug}_confusion.csv"] = cm
            del model
    return pd.DataFrame(rows, columns=RESULT_COLUMNS).round(3), confusions


def save_results(results, confusions, cfg):
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "evaluation_metrics_all_stocks.csv", index=False, float_format="%.3f")
    for name, matrix in confusions.items():
        pd.DataFrame(matrix, index=["Actual Up", "Actual Stationary", "Actual Down"],
                     columns=["Predicted Up", "Predicted Stationary", "Predicted Down"]).to_csv(output / name)
    return output
