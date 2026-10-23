#!/usr/bin/env python3
"""End-to-end FI-2010 Q2 cross-stock DeepLOB evaluation.

Loads the five stock streams from the reference DeepLOB DecPre CF_7 training
file and CF_7/CF_8/CF_9 test files, builds stock- and split-contained windows,
trains one model per source stock, and evaluates every source model on every
target stock (5x5 by default).

Stock-boundary extraction follows the public LOBster FI-2010 loader's heuristic:
select the four largest jumps in feature row 0, plus the initial index. This is
not a native stock ID column; inspect the saved boundary/segment-size reports.

Example (run where the four .txt or .npy files are located):
    python run_q2_fi2010.py --data-dir . --out-dir q2_results --epochs 30

Quick smoke test (two stocks, one epoch; still needs all data files):
    python run_q2_fi2010.py --data-dir . --out-dir q2_smoke --stock-ids 0 1 \
        --epochs 1 --patience 1 --batch-size 256
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from pairwise_transfer import run_pairwise_transfer


TRAIN_FILENAME = "Train_Dst_NoAuction_DecPre_CF_7.txt"
TEST_FILENAMES = [
    "Test_Dst_NoAuction_DecPre_CF_7.txt",
    "Test_Dst_NoAuction_DecPre_CF_8.txt",
    "Test_Dst_NoAuction_DecPre_CF_9.txt",
]
N_STOCKS = 5
N_FEATURES = 40
N_HORIZONS = 5


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonicalize_fi2010_orientation(raw: np.ndarray) -> Tuple[np.ndarray, str]:
    """Return FI-2010 in canonical [149 features, observations] orientation.

    The original DeepLOB .txt files are [149, N]. Some local preprocessing
    pipelines save the same matrix transposed as [N, 149] .npy. The previous
    version accidentally treated the 149 feature columns as observations when
    given those transposed .npy files, producing nonsensical 5-100 point stocks.
    """
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2-D FI-2010 matrix, got shape {raw.shape}.")
    if raw.shape[0] == 149:
        return raw, "features_by_observations"
    if raw.shape[1] == 149:
        return raw.T, "observations_by_features (transposed to canonical)"
    raise ValueError(
        f"Expected one FI-2010 dimension to be 149 (full feature/label rows), got {raw.shape}. "
        "Check whether this is the full FI-2010 matrix rather than a preselected feature array."
    )


def split_pooled_fi2010_file(raw: np.ndarray, n_stocks: int = N_STOCKS
                             ) -> Tuple[List[np.ndarray], List[int]]:
    """Split a pooled FI-2010 file using the public LOBster boundary heuristic.

    Accepts either original [149, N] or transposed [N, 149] data. Returns stock
    matrices in canonical [features, observations] orientation and observation
    boundaries along the time/sample axis. The boundary rule selects the four
    largest jumps in absolute differences of feature row 0, including index 0.
    """
    raw, orientation = canonicalize_fi2010_orientation(np.asarray(raw))
    if raw.shape[0] < 45:
        raise ValueError(
            f"Expected FI-2010 matrix with at least 45 feature/label rows; got canonical shape {raw.shape}."
        )
    n_observations = raw.shape[1]
    feature = np.asarray(raw[0], dtype=np.float64)
    jumps = np.abs(np.diff(feature, prepend=np.inf))
    candidate = np.sort(np.argsort(jumps)[-(n_stocks):]).astype(int)
    if candidate[0] != 0:
        raise ValueError(
            "Could not identify the initial boundary using the reference heuristic. "
            "Check that this is a pooled FI-2010 DecPre file."
        )
    starts = candidate.tolist()
    starts.append(int(n_observations))
    if len(starts) != n_stocks + 1 or any(b <= a for a, b in zip(starts[:-1], starts[1:])):
        raise ValueError(f"Invalid inferred stock boundaries: {starts}")
    chunks = [raw[:, starts[i]:starts[i + 1]] for i in range(n_stocks)]
    sizes = [int(chunk.shape[1]) for chunk in chunks]
    # Fail fast if a feature axis was accidentally interpreted as the stock axis,
    # or the heuristic picked pathological boundaries.
    min_reasonable = max(1000, int(0.03 * n_observations))
    if min(sizes) < min_reasonable:
        raise ValueError(
            "Inferred FI-2010 stock boundaries are implausible: "
            f"orientation={orientation}, canonical shape={raw.shape}, boundaries={starts}, "
            f"segment sizes={sizes}. Each segment must contain at least {min_reasonable} observations. "
            "Verify the data orientation and confirm this is a pooled FI-2010 file."
        )
    return chunks, starts


def resolve_dataset_path(data_dir: Path, text_filename: str) -> Path:
    """Find a reference FI-2010 file saved as either .txt or a NumPy .npy array."""
    text_path = data_dir / text_filename
    numpy_path = text_path.with_suffix(".npy")
    if text_path.exists():
        return text_path
    if numpy_path.exists():
        return numpy_path
    raise FileNotFoundError(
        f"Could not find {text_path} or {numpy_path}. "
        "Expected the FI-2010 DecPre CF_7/8/9 matrices in .txt or .npy format."
    )


def load_stock_segments(path: Path, n_stocks: int = N_STOCKS
                        ) -> Tuple[List[np.ndarray], List[int]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}.")
    print(f"Loading {path.name} ...", flush=True)
    if path.suffix.lower() == ".npy":
        raw = np.load(path, allow_pickle=False)
    else:
        raw = np.loadtxt(path, dtype=np.float64)
    raw = np.asarray(raw, dtype=np.float64)
    original_shape = raw.shape
    canonical, orientation = canonicalize_fi2010_orientation(raw)
    segments, boundaries = split_pooled_fi2010_file(canonical, n_stocks=n_stocks)
    sizes = [int(s.shape[1]) for s in segments]
    print(
        f"  original_shape={original_shape}; orientation={orientation}; "
        f"canonical_shape={canonical.shape}; observation_boundaries={boundaries}; "
        f"stock_segment_sizes={sizes}",
        flush=True,
    )
    del raw, canonical
    return segments, boundaries


def feature_label_arrays(stock_matrix: np.ndarray, horizon_index: int
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """Convert reference matrix [rows, N] to X=[N,40] and labels=[N,5]."""
    if not 0 <= horizon_index < N_HORIZONS:
        raise ValueError(f"horizon_index must be 0..4, got {horizon_index}")
    x = np.ascontiguousarray(stock_matrix[:N_FEATURES, :].T, dtype=np.float32)
    labels_all = np.ascontiguousarray(stock_matrix[-N_HORIZONS:, :].T, dtype=np.float32)
    # FI-2010 source labels are 1,2,3; the notebook converts them to 0,1,2.
    chosen = np.rint(labels_all[:, horizon_index]).astype(np.int64) - 1
    if not np.isin(chosen, [0, 1, 2]).all():
        unique = np.unique(chosen)
        raise ValueError(f"Unexpected labels after subtracting one: {unique[:20]}")
    return x, labels_all


class WindowDataset(Dataset):
    """Lazy windows, preventing large [N,T,40] arrays from occupying RAM.

    Each dataset corresponds to exactly one stock and one chronological split
    or one held-out day. Therefore no input window crosses a stock/split/day
    boundary. Label is the selected horizon label at the final row of a window.
    """
    def __init__(self, stock_matrix: np.ndarray, T: int, horizon_index: int):
        if T < 19:
            raise ValueError("DeepLOB's valid temporal convolution stack requires T >= 19; use T >= 20.")
        x, y_all = feature_label_arrays(stock_matrix, horizon_index)
        if len(x) < T:
            raise ValueError(f"Segment has {len(x)} observations, fewer than T={T}.")
        self.x = torch.from_numpy(x)
        y = np.rint(y_all[:, horizon_index]).astype(np.int64) - 1
        if not np.isin(y, [0, 1, 2]).all():
            raise ValueError(f"Unexpected labels after subtracting one: {np.unique(y)}")
        self.y = torch.from_numpy(np.ascontiguousarray(y))
        self.T = int(T)
        self.length = len(x) - T + 1

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        xw = self.x[index:index + self.T].unsqueeze(0)
        y = self.y[index + self.T - 1]
        return xw, y


class DeepLOB(nn.Module):
    """DeepLOB CNN + Inception + LSTM architecture from reference notebook.

    Returns raw logits, which is the correct interface for CrossEntropyLoss.
    The convolution/LSTM feature flow follows the upstream architecture; this
    corrected output interface avoids applying softmax before CrossEntropyLoss.
    """
    def __init__(self, y_len: int = 3):
        super().__init__()
        self.y_len = y_len
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(32),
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
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(32),
        )
        self.inp1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(3, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(64),
        )
        self.inp2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=(5, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(64),
        )
        self.inp3 = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(32, 64, kernel_size=(1, 1), padding="same"),
            nn.LeakyReLU(negative_slope=0.01), nn.BatchNorm2d(64),
        )
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        self.fc1 = nn.Linear(64, y_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = torch.cat((self.inp1(x), self.inp2(x), self.inp3(x)), dim=1)
        x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], 192)
        sequence, _ = self.lstm(x)
        return self.fc1(sequence[:, -1, :])


def build_loaders(data_dir: Path, stock_ids: Sequence[int], T: int,
                  horizon_index: int, batch_size: int, workers: int,
                  val_fraction: float, seed: int, out_dir: Path
                  ) -> Dict[str, Dict[str, DataLoader]]:
    if not 0.05 <= val_fraction <= 0.4:
        raise ValueError("val_fraction should be between 0.05 and 0.4.")
    train_path = resolve_dataset_path(data_dir, TRAIN_FILENAME)
    train_stock_mats, train_bounds = load_stock_segments(train_path)
    test_segments_by_file: Dict[str, List[np.ndarray]] = {}
    boundary_report = {train_path.name: train_bounds}
    resolved_test_paths: Dict[str, Path] = {}
    for filename in TEST_FILENAMES:
        path = resolve_dataset_path(data_dir, filename)
        segs, bounds = load_stock_segments(path)
        test_segments_by_file[filename] = segs
        resolved_test_paths[filename] = path
        boundary_report[path.name] = bounds

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inferred_stock_boundaries.json").write_text(
        json.dumps(boundary_report, indent=2), encoding="utf-8"
    )

    size_rows = []
    loaders: Dict[str, Dict[str, DataLoader]] = {}
    for stock_id in stock_ids:
        train_mat = train_stock_mats[stock_id]
        n = train_mat.shape[1]
        split = int(np.floor(n * (1.0 - val_fraction)))
        if split <= T or n - split <= T:
            raise ValueError(
                f"Stock {stock_id} has too few observations for T={T} and val_fraction={val_fraction}."
            )
        # Separate the raw stream first, then form windows within each partition.
        train_ds = WindowDataset(train_mat[:, :split], T, horizon_index)
        val_ds = WindowDataset(train_mat[:, split:], T, horizon_index)

        test_datasets = []
        for filename in TEST_FILENAMES:
            test_mat = test_segments_by_file[filename][stock_id]
            test_datasets.append(WindowDataset(test_mat, T, horizon_index))
            size_rows.append({
                "stock_id": stock_id,
                "split": filename,
                "raw_observations": int(test_mat.shape[1]),
                "windows": int(test_datasets[-1].length),
            })
        test_ds = ConcatDataset(test_datasets)

        gen = torch.Generator().manual_seed(seed + stock_id)
        loaders[f"stock_{stock_id}"] = {
            "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                num_workers=workers, generator=gen, pin_memory=torch.cuda.is_available()),
            "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=workers, pin_memory=torch.cuda.is_available()),
            "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                               num_workers=workers, pin_memory=torch.cuda.is_available()),
        }
        size_rows.extend([
            {"stock_id": stock_id, "split": "train_prefix", "raw_observations": split,
             "windows": len(train_ds)},
            {"stock_id": stock_id, "split": "validation_tail", "raw_observations": n - split,
             "windows": len(val_ds)},
        ])
        print(f"stock_{stock_id}: raw train={split:,}, val={n-split:,}; "
              f"windows train={len(train_ds):,}, val={len(val_ds):,}, "
              f"test={len(test_ds):,}", flush=True)

    pd.DataFrame(size_rows).to_csv(out_dir / "stock_segment_sizes.csv", index=False)
    return loaders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."),
                        help="Directory containing DeepLOB DecPre CF_7/8/9 files (.txt or .npy)")
    parser.add_argument("--out-dir", type=Path, default=Path("q2_fi2010_results"))
    parser.add_argument("--stock-ids", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="FI-2010 stock indexes (0..4); default runs all five")
    parser.add_argument("--T", type=int, default=100, help="Input history length (default 100 events)")
    parser.add_argument("--horizon-index", type=int, default=4, choices=range(5),
                        help="FI-2010 label column: 0..4 correspond to 10/20/30/50/100-event horizons")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--boundaries-only", action="store_true",
                        help="Only infer/report stock boundaries and segment lengths; do not train")
    args = parser.parse_args()

    if len(set(args.stock_ids)) != len(args.stock_ids) or any(i < 0 or i >= N_STOCKS for i in args.stock_ids):
        parser.error("--stock-ids must be unique integers in 0..4")
    if args.T < 20:
        parser.error("--T must be >= 20 for this DeepLOB architecture")
    if not 0 <= args.horizon_index <= 4:
        parser.error("--horizon-index must be 0..4")

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.boundaries_only:
        sizes = []
        for filename in [TRAIN_FILENAME, *TEST_FILENAMES]:
            path = resolve_dataset_path(args.data_dir, filename)
            segs, bounds = load_stock_segments(path)
            for idx, seg in enumerate(segs):
                sizes.append({"file": path.name, "stock_id": idx,
                              "start_observation": bounds[idx], "end_observation_exclusive": bounds[idx+1],
                              "observations": seg.shape[1]})
        table = pd.DataFrame(sizes)
        table.to_csv(args.out_dir / "boundary_diagnostic.csv", index=False)
        print(table.to_string(index=False))
        print(f"Saved {args.out_dir / 'boundary_diagnostic.csv'}")
        return

    stock_loaders = build_loaders(
        data_dir=args.data_dir,
        stock_ids=args.stock_ids,
        T=args.T,
        horizon_index=args.horizon_index,
        batch_size=args.batch_size,
        workers=args.workers,
        val_fraction=args.val_fraction,
        seed=args.seed,
        out_dir=args.out_dir,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; stocks: {list(stock_loaders)}; T={args.T}; "
          f"horizon index={args.horizon_index}; epochs={args.epochs}", flush=True)
    result = run_pairwise_transfer(
        stock_loaders=stock_loaders,
        model_factory=lambda: DeepLOB(y_len=3),
        out_dir=str(args.out_dir),
        device=device,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        outputs_are_probabilities=False,
    )
    (args.out_dir / "run_config.json").write_text(json.dumps({
        "data_dir": str(args.data_dir.resolve()),
        "stock_ids": list(args.stock_ids),
        "T": args.T,
        "horizon_index": args.horizon_index,
        "horizon_events": [10, 20, 30, 50, 100][args.horizon_index],
        "val_fraction": args.val_fraction,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "model_returns": "raw_logits",
        "stock_boundary_method": "largest row-0 jumps; based on public LOBster FI-2010 loader heuristic",
    }, indent=2), encoding="utf-8")
    print("\nBalanced accuracy (rows=train stock; columns=test stock):")
    print(result["matrices"]["balanced_accuracy"].round(4).to_string())
    print("\nMacro-F1:")
    print(result["matrices"]["macro_f1"].round(4).to_string())
    print(f"\nResults saved under: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
