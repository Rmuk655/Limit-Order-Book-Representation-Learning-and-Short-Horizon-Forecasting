#!/usr/bin/env python3
"""Combined zero-shot and frozen-representation transfer experiments on LOBSTER.

Run from deeplob_captum_bundle:
  python lobster_transfer_combined.py --data-dir ..\\data\\raw\\lobster \\
      --checkpoint-dir setup2_results --out-dir ..\\results\\lobster_transfer_combined

For each horizon (10, 20, 50), this performs BOTH:
1. Zero-shot: directly evaluates the pretrained FI-2010 DeepLOB classifier on each LOBSTER stock.
   Scores forward labels and a past-movement diagnostic; includes a last-move forward baseline.
2. Frozen-encoder MLP probe: freezes the pretrained DeepLOB backbone, trains a small MLP head on
   early-period data from four stocks, chooses its epoch on their middle-period data, and tests on
   the later period of the held-out fifth stock (leave-one-instrument-out).

The pretrained DeepLOB backbone is never updated. Only the probe MLP head is trained.
Class IDs follow the checkpoint: 0=up, 1=stationary/unchanged, 2=down.

Input-scale comparison:
- `raw_unadjusted` reproduces direct zero-shot inference on LOBSTER inputs.
- `source_marginal_matched` calibrates LOBSTER prices and volumes as two groups to match the
  raw FI-2010 training-input means/stds. Calibration uses only each instrument's first
  `train_fraction` of unlabeled rows; metrics are reported on the later held-out test period.
- The checkpoint was trained on raw FI-2010 DecPre inputs (not z-scored inputs), so do NOT apply
  a generic StandardScaler to inputs. Groupwise affine matching is an exploratory, unsupervised
  target-side calibration protocol; it is not strict zero-shot inference.
"""
from __future__ import annotations

import argparse
import copy
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
    precision_score, recall_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

try:
    from reproduce_setup2 import DeepLOB
except Exception as exc:
    raise ImportError(
        "Place lobster_transfer_combined.py inside deeplob_captum_bundle, next to reproduce_setup2.py."
    ) from exc

FILE_RE = re.compile(r"^([A-Z]+)_2012-06-21_34200000_57600000_orderbook_10\.csv$")
LABELS = [0, 1, 2]


class WindowDataset(Dataset):
    """Lazy windows. Each item is [1, history, 40] plus its endpoint in the filtered row array."""
    def __init__(self, x: np.ndarray, ends: np.ndarray, history: int):
        self.x = np.asarray(x, dtype=np.float32)
        self.ends = np.asarray(ends, dtype=np.int64)
        self.history = int(history)

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, idx):
        end = int(self.ends[idx])
        window = self.x[end - self.history + 1:end + 1]
        return torch.from_numpy(np.ascontiguousarray(window)).unsqueeze(0), end


class MLPHead(nn.Module):
    """Small nonlinear probe on the pretrained 64-dimensional DeepLOB representation."""
    def __init__(self, in_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.net(x)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_files(data_dir: Path):
    found = []
    for book in sorted(data_dir.glob("*_2012-06-21_34200000_57600000_orderbook_10.csv")):
        match = FILE_RE.match(book.name)
        if not match:
            continue
        msg = data_dir / book.name.replace("_orderbook_10.csv", "_message_10.csv")
        if not msg.exists():
            raise FileNotFoundError(f"Missing paired LOBSTER message file: {msg}")
        found.append((match.group(1), book, msg))
    if len(found) < 2:
        raise FileNotFoundError(
            f"Expected at least two LOBSTER *_orderbook_10.csv/message pairs in {data_dir}."
        )
    return found


def load_lobster(book_path: Path, msg_path: Path, stride: int):
    """Sample raw events, remove invalid/crossed/halts; return inputs, midpoints, original indices, raw N."""
    book = pd.read_csv(book_path, header=None).to_numpy(dtype=np.float64)
    msg = pd.read_csv(msg_path, header=None, usecols=range(6)).to_numpy(dtype=np.float64)
    if book.ndim != 2 or book.shape[1] != 40 or len(book) != len(msg):
        raise ValueError(f"Invalid orderbook/message shape for {book_path.name}: {book.shape}, {msg.shape}")

    raw_n = len(book)
    sampled_idx = np.arange(stride - 1, raw_n, stride, dtype=np.int64)
    b = book[sampled_idx].copy()
    msg_type = msg[sampled_idx, 1].astype(np.int64)
    price_cols = np.arange(0, 40, 2)
    volume_cols = np.arange(1, 40, 2)
    prices, volumes = b[:, price_cols], b[:, volume_cols]
    valid = (
        np.isfinite(b).all(axis=1)
        & (prices > 0).all(axis=1)
        & (prices < 9_999_999_999).all(axis=1)
        & (volumes >= 0).all(axis=1)
        & (b[:, 0] > b[:, 2])
        & (msg_type != 7)
    )
    b, original_idx = b[valid], sampled_idx[valid]
    if len(b) < 1000:
        raise ValueError(f"Too few valid sampled rows for {book_path.name}: {len(b)}")

    mid_fixed = (b[:, 0] + b[:, 2]) / 2.0
    x = b.astype(np.float32, copy=True)
    x[:, price_cols] /= 10_000.0
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite inputs remained after filtering in {book_path.name}")
    return x, mid_fixed, original_idx, raw_n


def load_fi2010_source_group_stats(path: Path, val_fraction: float = 0.20):
    """Load raw DecPre FI-2010 checkpoint-training inputs and get groupwise moments.

    The reference Setup 2 trainer uses the first (1 - val_fraction) of the pooled CF_7
    matrix for gradient updates and leaves its tail for validation. We mirror that cutoff.
    One affine transform is used for all price columns and one for all volume columns, so
    the within-group level ordering is preserved.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Missing FI-2010 source matrix: {path}. Expected Train_Dst_NoAuction_DecPre_CF_7.npy "
            "under Project/data/processed. The input calibration requires the raw matrix used by Setup 2."
        )
    raw = np.load(path, allow_pickle=False) if path.suffix.lower() == ".npy" else np.loadtxt(path, dtype=np.float64)
    raw = np.asarray(raw)
    if raw.ndim != 2:
        raise ValueError(f"FI-2010 source matrix must be 2-D, got {raw.shape}")
    if raw.shape[0] == 149:
        matrix = raw
    elif raw.shape[1] == 149:
        matrix = raw.T
    else:
        raise ValueError(f"FI-2010 source matrix must have a dimension of 149, got {raw.shape}")
    split = int(np.floor(matrix.shape[1] * (1.0 - val_fraction)))
    if split < 100:
        raise ValueError(f"FI-2010 source training part is too small: {split} rows")
    source_x = np.asarray(matrix[:40, :split].T, dtype=np.float64)
    groups = {
        "price": np.arange(0, 40, 2),
        "volume": np.arange(1, 40, 2),
    }
    stats = {}
    for name, cols in groups.items():
        values = source_x[:, cols]
        stats[name] = {"mean": float(values.mean()), "std": float(values.std())}
        if not np.isfinite(stats[name]["mean"]) or not np.isfinite(stats[name]["std"]):
            raise ValueError(f"Non-finite FI-2010 source statistics for {name}")
        if stats[name]["std"] < 1e-12:
            raise ValueError(f"FI-2010 source standard deviation is ~0 for {name}")
    return stats, int(split), int(matrix.shape[1])


def match_lobster_groups_to_source(x: np.ndarray, source_stats: dict, calibration_rows: int):
    """Map each feature group to FI-2010 training-input mean/std using an unlabeled prefix only."""
    if calibration_rows < 100 or calibration_rows > len(x):
        raise ValueError(f"Invalid calibration prefix size {calibration_rows} for {len(x)} LOBSTER rows")
    out = np.asarray(x, dtype=np.float32).copy()
    groups = {"price": np.arange(0, 40, 2), "volume": np.arange(1, 40, 2)}
    audit = {"calibration_rows": int(calibration_rows)}
    prefix = np.asarray(x[:calibration_rows], dtype=np.float64)
    for name, cols in groups.items():
        target_values = prefix[:, cols]
        target_mean = float(target_values.mean())
        target_std = float(target_values.std())
        src_mean = source_stats[name]["mean"]
        src_std = source_stats[name]["std"]
        if not np.isfinite(target_mean) or not np.isfinite(target_std) or target_std < 1e-12:
            raise ValueError(f"Invalid LOBSTER calibration statistics for {name}: mean={target_mean}, std={target_std}")
        out[:, cols] = ((np.asarray(x[:, cols], dtype=np.float64) - target_mean) / target_std * src_std + src_mean).astype(np.float32)
        audit[f"{name}_target_prefix_mean"] = target_mean
        audit[f"{name}_target_prefix_std"] = target_std
        audit[f"{name}_source_train_mean"] = src_mean
        audit[f"{name}_source_train_std"] = src_std
        audit[f"{name}_matched_all_mean"] = float(out[:, cols].mean())
        audit[f"{name}_matched_all_std"] = float(out[:, cols].std())
    return out, audit


def contiguous_ends(original_idx: np.ndarray, stride: int, history: int, k: int) -> np.ndarray:
    """Endpoints for windows with continuous rows, enough history, and k future rows."""
    if len(original_idx) < history + k:
        return np.empty(0, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(original_idx) != stride) + 1]
    stops = np.r_[starts[1:], len(original_idx)]
    pieces = []
    for start, stop in zip(starts, stops):
        first_end = int(start + history - 1)
        last_end_exclusive = int(stop - k)
        if last_end_exclusive > first_end:
            pieces.append(np.arange(first_end, last_end_exclusive, dtype=np.int64))
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)


def direction_class(delta: np.ndarray) -> np.ndarray:
    """Mapping used by these evaluations: 0=up, 1=unchanged, 2=down."""
    y = np.ones(len(delta), dtype=np.int64)
    y[delta > 0] = 0
    y[delta < 0] = 2
    return y


def score_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "true_up_fraction": float(np.mean(y_true == 0)),
        "true_stationary_fraction": float(np.mean(y_true == 1)),
        "true_down_fraction": float(np.mean(y_true == 2)),
    }


def load_checkpoint(path: Path, model: nn.Module, device: torch.device):
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    try:
        obj = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    elif isinstance(obj, dict) and "model_state_dict" in obj:
        obj = obj["model_state_dict"]
    model.load_state_dict(obj, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)


def encode(model: DeepLOB, xb: torch.Tensor) -> torch.Tensor:
    """The checkpoint's 64-D learned representation immediately before its final classifier."""
    x = model.conv1(xb)
    x = model.conv2(x)
    x = model.conv3(x)
    x = torch.cat((model.inp1(x), model.inp2(x), model.inp3(x)), dim=1)
    x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], 192)
    x, _ = model.lstm(x)
    return x[:, -1, :]


def get_representations_and_logits(model, x, ends, history, device, batch_size, workers):
    """One encoder pass per horizon/instrument provides both zero-shot logits and frozen features."""
    ds = WindowDataset(x, ends, history)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=(device.type == "cuda"))
    z_chunks, logit_chunks, end_chunks = [], [], []
    model.eval()
    with torch.inference_mode():
        for xb, batch_ends in loader:
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            # Avoid CuDNN LSTM backend differences when extracting representations.
            with torch.backends.cudnn.flags(enabled=False):
                z = encode(model, xb)
            logits = model.fc1(z)
            z_chunks.append(z.cpu().numpy().astype(np.float32, copy=False))
            logit_chunks.append(logits.cpu().numpy().astype(np.float32, copy=False))
            end_chunks.append(batch_ends.numpy())
    if not z_chunks:
        return np.empty((0, 64), np.float32), np.empty((0, 3), np.float32), np.empty(0, np.int64)
    return np.concatenate(z_chunks), np.concatenate(logit_chunks), np.concatenate(end_chunks)


def make_splits(ends: np.ndarray, n_rows: int, history: int, k: int,
                train_fraction: float, val_fraction: float):
    """Chronological regions with purging: no window or forward label crosses a split edge."""
    cut1 = int(n_rows * train_fraction)
    cut2 = int(n_rows * (train_fraction + val_fraction))
    starts = ends - history + 1
    train = (ends + k < cut1)
    val = (starts >= cut1) & (ends + k < cut2)
    test = starts >= cut2
    return train, val, test, cut1, cut2


def class_weights(y: np.ndarray, device: torch.device):
    counts = np.bincount(y, minlength=3).astype(np.float64)
    weights = len(y) / (3.0 * np.maximum(counts, 1.0))
    weights = np.clip(weights, 0.25, 5.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_head(z_train, y_train, z_val, y_val, device, args, seed):
    set_seed(seed)
    scaler = StandardScaler()
    z_train_s = scaler.fit_transform(z_train).astype(np.float32)
    z_val_s = scaler.transform(z_val).astype(np.float32)
    train_ds = TensorDataset(torch.from_numpy(z_train_s), torch.from_numpy(y_train.astype(np.int64)))
    train_loader = DataLoader(train_ds, batch_size=args.head_batch_size, shuffle=True)
    head = MLPHead(z_train.shape[1], args.dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y_train, device))
    z_val_t = torch.from_numpy(z_val_s).to(device)
    best_score, best_state, best_epoch, stale = -1.0, copy.deepcopy(head.state_dict()), 0, 0
    for epoch in range(1, args.epochs + 1):
        head.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(xb), yb)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            val_pred = head(z_val_t).argmax(dim=1).cpu().numpy()
        val_macro = f1_score(y_val, val_pred, labels=LABELS, average="macro", zero_division=0)
        if val_macro > best_score:
            best_score, best_state, best_epoch, stale = float(val_macro), copy.deepcopy(head.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    return head, scaler, best_epoch, best_score


def predict_head(head, scaler, z, device, batch_size=4096):
    zs = scaler.transform(z).astype(np.float32)
    preds = []
    head.eval()
    with torch.no_grad():
        for start in range(0, len(zs), batch_size):
            xb = torch.from_numpy(zs[start:start + batch_size]).to(device)
            preds.append(head(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds) if preds else np.empty(0, np.int64)


def summary_text(df: pd.DataFrame, group_cols: list[str], model_col: str) -> str:
    agg = df.groupby([*group_cols, model_col], as_index=False).agg(
        accuracy=("accuracy", "mean"), precision=("precision_weighted", "mean"),
        f1=("f1_weighted", "mean"), macro_f1=("macro_f1", "mean"), mcc=("mcc", "mean"),
        n_tickers=("ticker" if "ticker" in df.columns else "heldout_ticker", "nunique"),
    )
    lines = [f"{'protocol':<37} {'h':>3} {'model':<31} {'acc%':>8} {'prec%':>8} {'F1%':>8} {'macroF1%':>10} {'MCC':>8}"]
    for _, r in agg.iterrows():
        protocol = str(r[group_cols[0]]) if group_cols else ""
        h = int(r["horizon"])
        lines.append(f"{protocol:<37} {h:>3} {str(r[model_col]):<31} {100*r.accuracy:>8.2f} {100*r.precision:>8.2f} {100*r.f1:>8.2f} {100*r.macro_f1:>10.2f} {r.mcc:>8.4f}")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path(r"..\data\raw\lobster"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("setup2_results"))
    p.add_argument("--source-train-file", type=Path,
                   default=Path(r"..\data\processed\Train_Dst_NoAuction_DecPre_CF_7.npy"),
                   help="Raw FI-2010 pooled CF_7 matrix used by the pretrained Setup 2 checkpoint")
    p.add_argument("--source-val-fraction", type=float, default=0.20,
                   help="Tail fraction reserved for validation when reproducing Setup 2's source-stat cutoff")
    p.add_argument("--out-dir", type=Path, default=Path(r"..\results\lobster_transfer_combined"))
    p.add_argument("--horizons", type=int, nargs="+", choices=(10, 20, 50), default=[10, 20, 50])
    p.add_argument("--history", type=int, default=100)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--train-fraction", type=float, default=0.60)
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--head-batch-size", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()

    if args.history < 20 or args.stride < 1:
        p.error("--history must be >=20 and --stride must be positive")
    if not (0.3 <= args.train_fraction <= 0.8 and 0.05 <= args.val_fraction <= 0.4 and args.train_fraction + args.val_fraction < 0.95):
        p.error("Require train fraction in [0.3,0.8], val fraction in [0.05,0.4], sum < 0.95")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("--device cuda requested, but CUDA is unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    data_dir, ckpt_dir, out_dir = args.data_dir.resolve(), args.checkpoint_dir.resolve(), args.out_dir.resolve()
    source_path = args.source_train_file.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}\nData: {data_dir}\nCheckpoints: {ckpt_dir}\nOutput: {out_dir}")
    print("Running raw zero-shot, source-marginal-matched zero-shot, and frozen-encoder MLP probe.")
    print("Preprocessing: sample every stride rows; prices divided by 10,000; volumes retained.")
    source_stats, source_train_rows, source_total_rows = load_fi2010_source_group_stats(
        source_path, args.source_val_fraction)
    print(f"FI-2010 source stats: {source_path} (first {source_train_rows:,}/{source_total_rows:,} observations)")
    print("Calibration: groupwise affine matching of all price columns and all volume columns; fit on each stock's unlabeled early prefix.")

    file_entries = find_files(data_dir)
    tickers = [e[0] for e in file_entries]
    print("Instruments:", ", ".join(tickers))
    loaded: dict[str, dict[str, Any]] = {}
    audits = []
    calibration_audits = []
    for ticker, book_path, msg_path in file_entries:
        x, mid, original_idx, raw_n = load_lobster(book_path, msg_path, args.stride)
        calibration_rows = int(len(x) * args.train_fraction)
        x_matched, cal_audit = match_lobster_groups_to_source(x, source_stats, calibration_rows)
        loaded[ticker] = {"x": x, "x_matched": x_matched, "mid": mid, "original_idx": original_idx}
        n_sampled = len(np.arange(args.stride - 1, raw_n, args.stride))
        audits.append({"ticker": ticker, "raw_orderbook_rows": raw_n,
                       "sampled_rows_before_filtering": int(n_sampled), "sampled_valid_rows": int(len(x)),
                       "valid_coverage_after_sampling": float(len(x) / max(1, n_sampled)),
                       "first_valid_original_row": int(original_idx[0]), "last_valid_original_row": int(original_idx[-1]),
                       "price_min_dollars": float(np.min(x[:, 0::2])), "price_max_dollars": float(np.max(x[:, 0::2])),
                       "source_train_file": str(source_path), "calibration_method": "groupwise_mean_std_match"})
        calibration_audits.append({"ticker": ticker, **cal_audit})
        print(f"  {ticker}: {len(x):,} valid sampled rows; calibration rows={calibration_rows:,}")
    pd.DataFrame(audits).to_csv(out_dir / "lobster_input_audit.csv", index=False)
    pd.DataFrame(calibration_audits).to_csv(out_dir / "lobster_calibration_audit.csv", index=False)

    zero_rows, probe_rows, split_rows = [], [], []
    for horizon in args.horizons:
        k = horizon // 10
        checkpoint = ckpt_dir / f"deeplob_setup2_horizon_{horizon}_best.pt"
        model = DeepLOB(num_classes=3).to(device)
        load_checkpoint(checkpoint, model, device)
        print(f"\nHorizon {horizon}: {checkpoint.name}; label offset k={k} sampled rows")
        prepared: dict[str, dict[str, Any]] = {}

        # Raw and source-marginal-matched inputs are scored on the same later test period.
        # The calibrated representation is also reused by the frozen-encoder MLP probe.
        for ticker in tickers:
            d = loaded[ticker]
            ends = contiguous_ends(d["original_idx"], args.stride, args.history, k)
            if len(ends) < 500:
                raise ValueError(f"Not enough valid windows for {ticker}, h={horizon}: {len(ends)}")
            train_mask, val_mask, test_mask, cut1, cut2 = make_splits(
                ends, len(d["x"]), args.history, k, args.train_fraction, args.val_fraction)
            if min(int(train_mask.sum()), int(val_mask.sum()), int(test_mask.sum())) == 0:
                raise ValueError(f"Empty chronological split for {ticker}, h={horizon}: train={train_mask.sum()}, val={val_mask.sum()}, test={test_mask.sum()}")

            z_raw, logits_raw, actual_ends = get_representations_and_logits(
                model, d["x"], ends, args.history, device, args.batch_size, args.workers)
            z_matched, logits_matched, matched_ends = get_representations_and_logits(
                model, d["x_matched"], ends, args.history, device, args.batch_size, args.workers)
            if not np.array_equal(actual_ends, ends) or not np.array_equal(matched_ends, ends):
                raise RuntimeError("Internal window ordering mismatch.")

            y_forward = direction_class(d["mid"][ends + k] - d["mid"][ends])
            y_past = direction_class(d["mid"][ends] - d["mid"][ends - k])
            y_last = direction_class(d["mid"][ends] - d["mid"][ends - 1])
            for scaling, logits in (("raw_unadjusted", logits_raw),
                                    ("source_marginal_matched", logits_matched)):
                zero_pred = logits.argmax(axis=1)
                for label_protocol, truth in (("forward", y_forward), ("past_diagnostic", y_past)):
                    zero_rows.append({"protocol": "zero_shot", "input_scaling": scaling,
                                      "label_protocol": label_protocol, "horizon": horizon, "ticker": ticker,
                                      "model": "DeepLOB_zero_shot", **score_metrics(truth[test_mask], zero_pred[test_mask])})
                zero_rows.append({"protocol": "zero_shot", "input_scaling": scaling,
                                  "label_protocol": "forward", "horizon": horizon, "ticker": ticker,
                                  "model": "last_move_baseline", **score_metrics(y_forward[test_mask], y_last[test_mask])})

            prepared[ticker] = {"z": z_matched, "ends": ends, "y": y_forward, "last": y_last,
                                "train": train_mask, "val": val_mask, "test": test_mask,
                                "cut1": cut1, "cut2": cut2}
            split_rows.append({"horizon": horizon, "ticker": ticker, "rows": len(d["x"]),
                               "train_windows": int(train_mask.sum()), "val_windows": int(val_mask.sum()),
                               "test_windows": int(test_mask.sum()), "train_cut_row": cut1, "test_cut_row": cut2,
                               "input_calibration_prefix_rows": int(cut1), "probe_input_scaling": "source_marginal_matched"})
            print(f"  {ticker}: windows={len(ends):,}; raw/matched test acc="
                  f"{accuracy_score(y_forward[test_mask], logits_raw.argmax(axis=1)[test_mask]):.4f}/"
                  f"{accuracy_score(y_forward[test_mask], logits_matched.argmax(axis=1)[test_mask]):.4f}; "
                  f"train/val/test windows={train_mask.sum():,}/{val_mask.sum():,}/{test_mask.sum():,}")

        # Leave-one-instrument-out probe: target stock contributes only its later test period.
        for heldout in tickers:
            sources = [t for t in tickers if t != heldout]
            ztr = np.concatenate([prepared[t]["z"][prepared[t]["train"]] for t in sources])
            ytr = np.concatenate([prepared[t]["y"][prepared[t]["train"]] for t in sources])
            zval = np.concatenate([prepared[t]["z"][prepared[t]["val"]] for t in sources])
            yval = np.concatenate([prepared[t]["y"][prepared[t]["val"]] for t in sources])
            target = prepared[heldout]
            ztest, ytest = target["z"][target["test"]], target["y"][target["test"]]
            last = target["last"][target["test"]]
            if len(np.unique(ytr)) < 2:
                raise ValueError(f"Need at least two target classes in probe train set for h={horizon}, held-out={heldout}")
            head, scaler, best_epoch, best_val_macro = train_head(
                ztr, ytr, zval, yval, device, args,
                args.seed + horizon * 100 + tickers.index(heldout))
            pred = predict_head(head, scaler, ztest, device)
            probe_rows.append({"protocol": "frozen_encoder_mlp_probe", "input_scaling": "source_marginal_matched", "label_protocol": "forward",
                               "horizon": horizon, "ticker": heldout, "source_tickers": ";".join(sources),
                               "model": "frozen_DeepLOB_plus_MLP_head", "best_epoch": best_epoch,
                               "source_validation_macro_f1": best_val_macro, **score_metrics(ytest, pred)})
            probe_rows.append({"protocol": "frozen_encoder_mlp_probe", "input_scaling": "source_marginal_matched", "label_protocol": "forward",
                               "horizon": horizon, "ticker": heldout, "source_tickers": ";".join(sources),
                               "model": "last_move_baseline", "best_epoch": np.nan,
                               "source_validation_macro_f1": np.nan, **score_metrics(ytest, last)})
            print(f"  held-out {heldout}: probe macro-F1={f1_score(ytest, pred, labels=LABELS, average='macro', zero_division=0):.4f}; last-move macro-F1={f1_score(ytest, last, labels=LABELS, average='macro', zero_division=0):.4f}; best epoch={best_epoch}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    zero = pd.DataFrame(zero_rows)
    probe = pd.DataFrame(probe_rows)
    zero.to_csv(out_dir / "lobster_zero_shot_per_stock.csv", index=False)
    probe.to_csv(out_dir / "lobster_frozen_mlp_probe_per_stock.csv", index=False)
    pd.DataFrame(split_rows).drop_duplicates().to_csv(out_dir / "lobster_probe_split_audit.csv", index=False)

    def summarize(df, group_cols, stock_col="ticker"):
        return df.groupby([*group_cols, "model"], as_index=False).agg(
            **{f"{m}_mean": (m, "mean") for m in ["accuracy", "precision_weighted", "f1_weighted", "macro_f1", "mcc", "balanced_accuracy"]},
            **{f"{m}_std": (m, "std") for m in ["accuracy", "precision_weighted", "f1_weighted", "macro_f1", "mcc"]},
            n_tickers=(stock_col, "nunique"), total_windows=("n_samples", "sum"))

    zero_summary = summarize(zero, ["input_scaling", "label_protocol", "horizon"])
    probe_summary = summarize(probe, ["input_scaling", "label_protocol", "horizon"])
    zero_summary.insert(0, "experiment", "zero_shot")
    probe_summary.insert(0, "experiment", "frozen_encoder_mlp_probe")
    summary = pd.concat([zero_summary, probe_summary], ignore_index=True, sort=False)
    summary.to_csv(out_dir / "lobster_transfer_combined_summary.csv", index=False)
    pd.DataFrame(audits).to_json(out_dir / "lobster_input_audit.json", orient="records", indent=2)

    print("\nZERO-SHOT results on the later held-out period (mean across stocks):")
    print(f"{'input scaling':<24} {'label protocol':<18} {'h':>3} {'model':<29} {'acc%':>8} {'prec%':>8} {'F1%':>8} {'macroF1%':>10} {'MCC':>8}")
    zs = zero.groupby(["input_scaling", "label_protocol", "horizon", "model"], as_index=False).agg(
        accuracy=("accuracy", "mean"), precision=("precision_weighted", "mean"), f1=("f1_weighted", "mean"),
        macro_f1=("macro_f1", "mean"), mcc=("mcc", "mean"))
    for _, r in zs.iterrows():
        print(f"{r.input_scaling:<24} {r.label_protocol:<18} {int(r.horizon):>3} {r.model:<29} {100*r.accuracy:>8.2f} {100*r.precision:>8.2f} {100*r.f1:>8.2f} {100*r.macro_f1:>10.2f} {r.mcc:>8.4f}")

    print("\nFROZEN-ENCODER MLP PROBE results on held-out-stock test periods (source-marginal-matched inputs; mean across stocks):")
    ps = probe.groupby(["horizon", "model"], as_index=False).agg(
        accuracy=("accuracy", "mean"), precision=("precision_weighted", "mean"), f1=("f1_weighted", "mean"),
        macro_f1=("macro_f1", "mean"), mcc=("mcc", "mean"))
    print(f"{'h':>3} {'model':<31} {'acc%':>8} {'prec%':>8} {'F1%':>8} {'macroF1%':>10} {'MCC':>8}")
    for _, r in ps.iterrows():
        print(f"{int(r.horizon):>3} {r.model:<31} {100*r.accuracy:>8.2f} {100*r.precision:>8.2f} {100*r.f1:>8.2f} {100*r.macro_f1:>10.2f} {r.mcc:>8.4f}")

    print("\nSaved:")
    for name in ["lobster_zero_shot_per_stock.csv", "lobster_frozen_mlp_probe_per_stock.csv",
                 "lobster_transfer_combined_summary.csv", "lobster_probe_split_audit.csv",
                 "lobster_input_audit.csv", "lobster_calibration_audit.csv"]:
        print(f"  {out_dir / name}")
    print("\nReadout: raw and source-marginal-matched zero-shot scores are evaluated on the same final held-out period.")
    print("The MLP probe uses matched inputs; its head is trained on four instruments' earlier labelled data and tested on the held-out instrument's later period.")
    print("Caveat: matching uses only unlabeled early-prefix feature distributions per stock. Report it as unsupervised input-scale calibration, not strict zero-shot transfer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
