#!/usr/bin/env python3
"""Reproduce DeepLOB's FI-2010 Setup 2 benchmark (pooled stocks).

Setup 2 in Zhang, Zohren & Roberts (IEEE TSP 2019): first 7 days for training,
last 3 days for testing. The reference PyTorch notebook uses
Train_Dst_NoAuction_DecPre_CF_7 for the first seven days and concatenates
Test_Dst_NoAuction_DecPre_CF_7/8/9 for the test period.

This script trains a single pooled-stock model separately at each prediction
horizon reported in Table II: 10, 20, and 50 ticks. It uses the author's
PyTorch notebook's DeepLOB architecture and preprocessing layout, and the
paper's stated training hyperparameters (Adam lr=0.01, eps=1, batch=32,
validation-accuracy early stopping patience=20). A 20% chronological tail of
the official training matrix is reserved for validation, as in the provided
PyTorch notebook. For numerical correctness, the model returns logits and
uses CrossEntropyLoss, whose softmax is internal.

Inputs: original [149,N] .txt matrices or their transposed [N,149] .npy copies.
Features: first 40 rows. Labels: last five rows, original labels 1/2/3 -> 0/1/2.

Example from deeplob_captum_bundle/ (when Project/data/processed is adjacent):
  python reproduce_setup2.py --data-dir ..\\data\\processed --out-dir setup2_results

Run one horizon first:
  python reproduce_setup2.py --data-dir ..\\data\\processed --horizons 10

Run all FI-2010 horizons (including horizons not tabulated in Setup 2):
  python reproduce_setup2.py --data-dir ..\\data\\processed --all-five-horizons

Caveats:
- This is a transparent PyTorch reproduction, not bit-for-bit reproduction of
  the authors' Keras/TensorFlow environment; Adam epsilon semantics can differ
  across frameworks and random seeds are not reported as fixed in the paper.
- To match the public PyTorch notebook, sliding windows are formed over the
  concatenated pooled rows. That mirrors the reference notebook's preprocessing
  rather than inferring stock boundaries (Setup 2 is not the per-stock Q2 run).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

TRAIN_STEM = "Train_Dst_NoAuction_DecPre_CF_7"
TEST_STEMS = [
    "Test_Dst_NoAuction_DecPre_CF_7",
    "Test_Dst_NoAuction_DecPre_CF_8",
    "Test_Dst_NoAuction_DecPre_CF_9",
]
FEATURE_ROWS = 40
LABEL_ROWS = 5
# Setup 2's Table II reports these 3 horizons. FI-2010 includes five label columns.
HORIZON_TO_INDEX = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}
PAPER_TABLE_II = {
    10: {"accuracy": 84.47, "precision_weighted": 84.00,
         "recall_weighted": 84.47, "f1_weighted": 83.40},
    20: {"accuracy": 74.85, "precision_weighted": 74.06,
         "recall_weighted": 74.85, "f1_weighted": 72.82},
    50: {"accuracy": 80.51, "precision_weighted": 80.38,
         "recall_weighted": 80.51, "f1_weighted": 80.35},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_file(data_dir: Path, stem: str) -> Path:
    """Prefer .txt, then .npy, allowing already-preprocessed project files."""
    for suffix in (".txt", ".npy"):
        p = data_dir / f"{stem}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Missing {stem}.txt or {stem}.npy under {data_dir.resolve()}. "
        "Expected the four NoAuction DecPre CF_7/8/9 matrices."
    )


def load_fi2010_matrix(path: Path) -> np.ndarray:
    """Return matrix in canonical [149 feature/label rows, observations] layout."""
    print(f"Loading {path.name} ...", flush=True)
    if path.suffix.lower() == ".npy":
        raw = np.load(path, allow_pickle=False)
    else:
        raw = np.loadtxt(path, dtype=np.float64)
    raw = np.asarray(raw)
    if raw.ndim != 2:
        raise ValueError(f"{path.name}: expected 2-D matrix, got {raw.shape}")
    if raw.shape[0] == 149:
        result = raw
        orientation = "features_by_observations"
    elif raw.shape[1] == 149:
        result = raw.T
        orientation = "observations_by_features (transposed)"
    else:
        raise ValueError(
            f"{path.name}: expected one dimension to be 149 (40 selected features "
            f"plus 5 labels among the original 149 rows), got {raw.shape}. "
            "Do not pass an already feature-sliced array."
        )
    print(f"  original={raw.shape}, interpreted={orientation}, canonical={result.shape}", flush=True)
    if result.shape[1] < 101:
        raise ValueError(f"{path.name}: only {result.shape[1]} observations; need > T=100")
    return np.asarray(result, dtype=np.float32)


class WindowDataset(Dataset):
    """Lazy sliding windows. Each item is X=[1,T,40], y=class at window end."""
    def __init__(self, matrix: np.ndarray, T: int, horizon_index: int):
        if matrix.ndim != 2 or matrix.shape[0] != 149:
            raise ValueError(f"WindowDataset expected [149,N], got {matrix.shape}")
        if T < 20:
            raise ValueError("T must be >=20 for the reference DeepLOB conv stack")
        if matrix.shape[1] < T:
            raise ValueError(f"Only {matrix.shape[1]} observations for T={T}")
        x = np.ascontiguousarray(matrix[:FEATURE_ROWS, :].T, dtype=np.float32)
        labels = np.rint(matrix[-LABEL_ROWS + horizon_index, :]).astype(np.int64) - 1
        if not np.isin(labels, [0, 1, 2]).all():
            raise ValueError(
                f"Unexpected labels after converting 1/2/3 to 0/1/2: "
                f"{np.unique(labels)[:20]}"
            )
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(np.ascontiguousarray(labels))
        self.T = int(T)

    def __len__(self) -> int:
        return len(self.x) - self.T + 1

    def __getitem__(self, index: int):
        x = self.x[index:index + self.T].unsqueeze(0)  # [1,T,40]
        y = self.y[index + self.T - 1]
        return x, y


class DeepLOB(nn.Module):
    """DeepLOB architecture from the authors' reference PyTorch notebook."""
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.Tanh(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.Tanh(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.Tanh(), nn.BatchNorm2d(32),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 10)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
        )
        self.inp1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(3, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(5, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        self.inp3 = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(0.01), nn.BatchNorm2d(64),
        )
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1,
                            batch_first=True)
        self.fc1 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = torch.cat((self.inp1(x), self.inp2(x), self.inp3(x)), dim=1)
        x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], 192)
        x, _ = self.lstm(x)
        return self.fc1(x[:, -1, :])  # raw logits; CE applies log-softmax internally


def probabilities_and_metrics(model: nn.Module, loader: DataLoader, device: torch.device
                               ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    true_chunks, pred_chunks, prob_chunks = [], [], []
    criterion = nn.CrossEntropyLoss(reduction="none")
    loss_sum = 0.0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device, dtype=torch.long, non_blocking=True)
            logits = model(xb)
            loss_sum += float(criterion(logits, yb).sum().item())
            total += int(yb.numel())
            probs = torch.softmax(logits, dim=1)
            true_chunks.append(yb.cpu().numpy())
            pred_chunks.append(probs.argmax(1).cpu().numpy())
            prob_chunks.append(probs.cpu().numpy())
    y_true = np.concatenate(true_chunks)
    y_pred = np.concatenate(pred_chunks)
    y_prob = np.concatenate(prob_chunks)
    metrics = {
        "n_samples": int(len(y_true)),
        "cross_entropy_loss": loss_sum / max(total, 1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "class_0_fraction": float(np.mean(y_true == 0)),
        "class_1_fraction": float(np.mean(y_true == 1)),
        "class_2_fraction": float(np.mean(y_true == 2)),
    }
    return metrics, y_true, y_prob


def run_one_horizon(
    horizon: int, train_matrix: np.ndarray, test_matrices: Sequence[np.ndarray],
    args: argparse.Namespace, device: torch.device, out_dir: Path,
) -> Dict[str, float]:
    idx = HORIZON_TO_INDEX[horizon]
    n = train_matrix.shape[1]
    split = int(np.floor(n * (1.0 - args.val_fraction)))
    train_matrix_part = train_matrix[:, :split]
    val_matrix_part = train_matrix[:, split:]
    if split <= args.T or n - split <= args.T:
        raise ValueError(
            f"Train/validation split too small for T={args.T}: train observations={split}, "
            f"validation observations={n-split}."
        )

    train_ds = WindowDataset(train_matrix_part, args.T, idx)
    val_ds = WindowDataset(val_matrix_part, args.T, idx)
    # Reference PyTorch notebook concatenates all three test files before making windows.
    test_matrix = np.concatenate(list(test_matrices), axis=1)
    test_ds = WindowDataset(test_matrix, args.T, idx)

    gen = torch.Generator().manual_seed(args.seed + horizon)
    common_loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_ds, shuffle=True, generator=gen, **common_loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **common_loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **common_loader_args)

    model = DeepLOB(num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 eps=args.adam_epsilon, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []
    checkpoint = out_dir / f"deeplob_setup2_horizon_{horizon}_best.pt"
    start_time = time.time()

    print("\n" + "=" * 78, flush=True)
    print(f"Setup 2 | horizon={horizon} ticks (label index {idx}) | device={device}", flush=True)
    print(f"windows: train={len(train_ds):,}, val={len(val_ds):,}, test={len(test_ds):,}", flush=True)
    print(f"hyperparameters: lr={args.learning_rate}, Adam eps={args.adam_epsilon}, "
          f"batch={args.batch_size}, max_epochs={args.max_epochs}, patience={args.patience}", flush=True)
    print("=" * 78, flush=True)

    for epoch in range(1, args.max_epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        train_true, train_pred = [], []
        for xb, yb in train_loader:
            xb = xb.to(device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.detach().item()) * int(yb.numel())
            train_n += int(yb.numel())
            train_true.append(yb.detach().cpu())
            train_pred.append(logits.detach().argmax(1).cpu())

        train_y = torch.cat(train_true).numpy()
        train_p = torch.cat(train_pred).numpy()
        train_loss = train_loss_sum / max(train_n, 1)
        train_acc = float(accuracy_score(train_y, train_p))

        val_metrics, val_y, val_prob = probabilities_and_metrics(model, val_loader, device)
        val_acc = val_metrics["accuracy"]
        row = {
            "horizon_ticks": horizon, "epoch": epoch,
            "train_loss": train_loss, "train_accuracy": train_acc,
            "val_loss": val_metrics["cross_entropy_loss"],
            "val_accuracy": val_acc,
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_f1_weighted": val_metrics["f1_weighted"],
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / f"training_history_horizon_{horizon}.csv", index=False)

        # Paper's stopping criterion is validation accuracy, with patience 20.
        improved = val_acc > best_val_accuracy + args.min_delta
        if improved:
            best_val_accuracy = val_acc
            best_val_loss = row["val_loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "state_dict": best_state,
                "horizon_ticks": horizon,
                "best_epoch": best_epoch,
                "best_val_accuracy": best_val_accuracy,
                "best_val_loss": best_val_loss,
                "config": vars(args) | {"data_dir": str(args.data_dir), "out_dir": str(out_dir)},
            }, checkpoint)
            stale_epochs = 0
        else:
            stale_epochs += 1

        print(
            f"h={horizon:>3} | epoch {epoch:03d}/{args.max_epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {row['val_loss']:.4f} acc {val_acc:.4f} | "
            f"best epoch {best_epoch} ({best_val_accuracy:.4f}) | "
            f"{row['epoch_seconds']:.1f}s",
            flush=True,
        )
        if stale_epochs >= args.patience:
            print(f"Early stopping: validation accuracy did not improve for {args.patience} epochs.", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"No checkpoint produced for horizon {horizon}.")
    model.load_state_dict(best_state)
    model.to(device).eval()
    test_metrics, y_test, prob_test = probabilities_and_metrics(model, test_loader, device)
    y_pred = prob_test.argmax(axis=1)
    report = classification_report(y_test, y_pred, labels=[0, 1, 2],
                                   target_names=["down", "stationary", "up"],
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out_dir / f"classification_report_horizon_{horizon}.csv")
    pd.DataFrame(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]),
                 index=["true_down", "true_stationary", "true_up"],
                 columns=["pred_down", "pred_stationary", "pred_up"]).to_csv(
                    out_dir / f"confusion_matrix_horizon_{horizon}.csv"
                 )
    result = {
        "horizon_ticks": horizon,
        "label_index": idx,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss_at_best_accuracy": best_val_loss,
        **test_metrics,
        "train_windows": len(train_ds),
        "validation_windows": len(val_ds),
        "test_windows": len(test_ds),
        "total_training_seconds": round(time.time() - start_time, 2),
        "checkpoint": checkpoint.name,
    }
    if horizon in PAPER_TABLE_II:
        ref = PAPER_TABLE_II[horizon]
        for key, value in ref.items():
            result[f"paper_{key}_percent"] = value
            result[f"reproduced_{key}_percent"] = 100.0 * result[key]
            result[f"difference_{key}_percentage_points"] = 100.0 * result[key] - value
    print(f"\nTEST RESULT horizon={horizon}: {json.dumps(result, indent=2)}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/processed"),
                        help="Folder containing the four pooled FI-2010 DecPre CF matrices")
    parser.add_argument("--out-dir", type=Path, default=Path("setup2_results"))
    parser.add_argument("--T", type=int, default=100, help="Input history length (paper architecture uses 100)")
    parser.add_argument("--horizons", type=int, nargs="+", choices=sorted(HORIZON_TO_INDEX),
                        default=[10, 20, 50], help="Prediction horizons in ticks; default reproduces Table II")
    parser.add_argument("--all-five-horizons", action="store_true",
                        help="Run all FI-2010 label horizons: 10, 20, 30, 50, 100")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="Chronological tail of the 7-day training file reserved for early stopping")
    parser.add_argument("--batch-size", type=int, default=32, help="Paper setting: 32")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="Paper setting: 0.01")
    parser.add_argument("--adam-epsilon", type=float, default=1.0, help="Paper setting: 1.0")
    parser.add_argument("--max-epochs", type=int, default=200,
                        help="Hard safety cap; paper describes about 100 epochs until early stopping")
    parser.add_argument("--patience", type=int, default=20,
                        help="Paper setting: stop if validation accuracy does not improve for 20 epochs")
    parser.add_argument("--min-delta", type=float, default=0.0,
                        help="Minimum validation-accuracy increase to count as improvement")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=0, help="Windows-safe default is 0")
    parser.add_argument("--seed", type=int, default=123,
                        help="Reproducibility seed; paper does not specify a fixed seed")
    args = parser.parse_args()
    if args.all_five_horizons:
        args.horizons = [10, 20, 30, 50, 100]
    if args.T < 20:
        parser.error("--T must be >=20 for the reference DeepLOB convolution stack")
    if not 0.05 <= args.val_fraction <= 0.4:
        parser.error("--val-fraction must be between 0.05 and 0.4")
    if args.max_epochs < 1 or args.patience < 1:
        parser.error("--max-epochs and --patience must be positive")

    args.data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_path = resolve_file(args.data_dir, TRAIN_STEM)
    test_paths = [resolve_file(args.data_dir, stem) for stem in TEST_STEMS]
    train_matrix = load_fi2010_matrix(train_path)
    test_matrices = [load_fi2010_matrix(p) for p in test_paths]
    config = {
        "experiment": "FI-2010 Setup 2 (pooled stocks)",
        "reference": "Zhang, Zohren, Roberts, IEEE TSP 2019, Table II, printed p. 3007",
        "training_file": str(train_path),
        "test_files": [str(p) for p in test_paths],
        "input_history_T": args.T,
        "prediction_horizons_ticks": args.horizons,
        "train_validation_split": "first 80% train / final 20% validation of the pre-defined 7-day training matrix",
        "test_period": "concatenation of CF_7, CF_8, CF_9 test matrices, matching reference PyTorch notebook",
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "adam_epsilon": args.adam_epsilon,
        "early_stopping": "validation accuracy",
        "patience": args.patience,
        "max_epochs_cap": args.max_epochs,
        "seed": args.seed,
        "device": str(device),
        "label_mapping": {"source_1": "down (0)", "source_2": "stationary (1)", "source_3": "up (2)"},
        "notes": [
            "DeepLOB in this script is the reference PyTorch notebook architecture.",
            "Raw logits plus CrossEntropyLoss are mathematically equivalent to softmax categorical cross entropy.",
            "PyTorch/Keras Adam epsilon implementation details can differ; exact numeric reproduction is not guaranteed.",
        ],
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Device: {device}")
    print(f"Training observations: {train_matrix.shape[1]:,}; test observations: {sum(m.shape[1] for m in test_matrices):,}")
    print(f"Horizon(s): {args.horizons}; saving to {out_dir}", flush=True)

    results = []
    for horizon in args.horizons:
        # Each horizon is independently initialized and trained from scratch.
        set_seed(args.seed + horizon)
        results.append(run_one_horizon(horizon, train_matrix, test_matrices, args, device, out_dir))
        pd.DataFrame(results).to_csv(out_dir / "setup2_results.csv", index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "setup2_results.csv", index=False)
    # Paper Table II values alongside our measured numbers.
    reference_rows = []
    for h, m in PAPER_TABLE_II.items():
        reference_rows.append({"horizon_ticks": h, **m})
    pd.DataFrame(reference_rows).to_csv(out_dir / "paper_table_ii_reference.csv", index=False)
    print("\nAll requested Setup 2 horizons completed.", flush=True)
    print(results_df[["horizon_ticks", "best_epoch", "best_val_accuracy", "accuracy",
                      "precision_weighted", "recall_weighted", "f1_weighted", "balanced_accuracy", "f1_macro"]]
          .to_string(index=False), flush=True)
    print(f"\nOutputs: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
