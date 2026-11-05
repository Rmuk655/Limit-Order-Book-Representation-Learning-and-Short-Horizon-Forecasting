#!/usr/bin/env python3
"""Generate FI-2010 q={10,5,0} midpoint-label CSVs and train 3 DeepLOB models locally.

Run from anywhere (paths are resolved relative to this script's repository root):
    python run_rq3_local.py

Label definition for k=10 and reference row e:
    q=10: mean(mid[e-9:e+1]) / mid[e] - 1   (past-only diagnostic)
    q=5 : mean(mid[e-4:e+6]) / mid[e] - 1   (mixed past/future)
    q=0 : mean(mid[e+1:e+11]) / mid[e] - 1  (future-only)

Class IDs follow the supplied diagram exactly: 0=down, 1=flat, 2=up.
The model always receives the past-only 100-row LOB window ending at e.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

try:
    from lobrl.models import DeepLOB
except Exception as exc:  # give a useful setup error rather than an opaque import failure
    raise SystemExit(
        "Could not import src/lobrl/models.py. Place this script in the repository root "
        "and install the project dependencies (pip install -e .).\n"
        f"Import error: {exc}"
    )

K = 10
Q_VALUES = (10, 5, 0)  # diagram order: all past, midpoint, all future
CLASS_NAMES = {0: "down", 1: "flat", 2: "up"}
SPLITS = {"train": tuple(range(1, 8)), "val": (8,), "day9": (9,), "day10": (10,)}


class TeeLogger:
    def __init__(self, path: Path):
        self.path = path
        self.file = path.open("w", encoding="utf-8", buffering=1)

    def log(self, message: str = ""):
        print(message, flush=True)
        self.file.write(str(message) + "\n")

    def close(self):
        self.file.close()


class WindowDataset(Dataset):
    """Lazy DeepLOB windows. refs are local indices into x; labels align to refs."""
    def __init__(self, x: np.ndarray, refs: np.ndarray, y: np.ndarray, history: int):
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        self.refs = np.asarray(refs, dtype=np.int64)
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.history = int(history)
        if len(self.refs) != len(self.y):
            raise ValueError("Window reference and label counts differ")

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, i):
        e = int(self.refs[i])
        return self.x[e - self.history + 1:e + 1].unsqueeze(0), self.y[i]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic operations where supported; keep cudnn benchmark disabled for comparable runs.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_prepared_data(data_path: Path, logger: TeeLogger):
    """Build fi2010.npz; download/prepare the official release only when local cache is incomplete."""
    if data_path.exists():
        logger.log(f"Using prepared FI-2010 arrays: {data_path}")
        return

    processed_full = ROOT / "data" / "processed" / "fi2010_full"
    needed = [processed_full / "Train_Dst_NoAuction_DecPre_CF_1.npy"]
    needed += [processed_full / f"Test_Dst_NoAuction_DecPre_CF_{i}.npy" for i in range(1, 10)]
    if not all(p.exists() for p in needed):
        downloader = ROOT / "scripts" / "download_data.py"
        if not downloader.exists():
            raise FileNotFoundError(
                f"Missing {data_path} and official FI-2010 cache. Expected {processed_full}."
            )
        logger.log("Prepared FI-2010 arrays not found. Downloading/preparing official FI-2010 release...")
        subprocess.run([sys.executable, str(downloader), "fi2010_full"], cwd=ROOT, check=True)

    from lobrl.data import build_fi2010
    data_path.parent.mkdir(parents=True, exist_ok=True)
    logger.log("Building stock/day-indexed data/processed/fi2010.npz ...")
    build_fi2010(data_path)
    if not data_path.exists():
        raise RuntimeError("FI-2010 preparation did not create the expected .npz file")


def load_raw_splits(data_path: Path, logger: TeeLogger, norm: str = "train"):
    """norm="train": own z-score from days 1-7 for every day. norm="released": as the DeepLOB paper
    (FI-2010 released ZScore files): days 1-7 z-scored with their own statistics, days 8-10 exactly as released."""
    z = np.load(data_path)
    required = {"lob", "stock", "day"}
    if not required.issubset(z.files):
        raise ValueError(f"{data_path} must contain {sorted(required)}; found {z.files}")
    raw = np.asarray(z["lob"], dtype=np.float64)
    stock = np.asarray(z["stock"], dtype=np.int16)
    day = np.asarray(z["day"], dtype=np.int16)
    if raw.ndim != 2 or raw.shape[1] != 40:
        raise ValueError(f"Expected FI-2010 LOB matrix (N,40), got {raw.shape}")
    if not (len(raw) == len(stock) == len(day)):
        raise ValueError("LOB, stock and day arrays have inconsistent lengths")
    if not np.isfinite(raw).all():
        raise ValueError("FI-2010 LOB contains non-finite values")

    train_mask = np.isin(day, SPLITS["train"])
    if not train_mask.any():
        raise ValueError("No FI-2010 training rows for days 1-7")
    # Exact same feature-wise training-only z-score convention as lobrl.data.zscore(mode='feature').
    mu = raw[train_mask].mean(axis=0)
    sd = raw[train_mask].std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    x_norm = ((raw - mu) / sd).astype(np.float32)
    if norm == "released":
        # Released files hold each day's rows in the same stock order as fi2010.npz (see lobrl.data.fi2010_arrays).
        from lobrl.data import fi2010_day
        for d in np.setdiff1d(np.unique(day), SPLITS["train"]):
            rel = np.asarray(fi2010_day(int(d), "ZScore")[:, :40], dtype=np.float32)
            if rel.shape[0] != int((day == d).sum()):
                raise ValueError(f"Released ZScore day {d} has {rel.shape[0]} rows, expected {(day == d).sum()}")
            x_norm[day == d] = rel
    elif norm != "train":
        raise ValueError(f"Unknown norm {norm!r}")
    mid =(raw[:, 0] + raw[:, 2]) / 2.0
    if np.any(mid <= 0):
        raise ValueError("Non-positive mid-price encountered; cannot compute relative midpoint labels")

    parts = {}
    for split_name, days in SPLITS.items():
        mask = np.isin(day, days)
        glob = np.flatnonzero(mask)
        # Keep source arrays in their original ordered sequence. Segment ID prevents cross-stock/day windows.
        parts[split_name] = {
            "x": x_norm[mask],
            "mid": mid[mask],
            "segment": (stock[mask].astype(np.int32) * 100 + day[mask].astype(np.int32)),
            "global_index": glob,
            "stock": stock[mask],
            "day": day[mask],
        }
        logger.log(f"{split_name:5s}: {len(glob):,} raw rows; days={days}")
    logger.log(f"Raw LOB shape={raw.shape}; normalized using days 1-7 only")
    return parts


def generate_labels(part: dict, q: int, history: int, zero_tolerance: float, threshold_price_units: float = 0.0,
                    horizon: int = 0):
    """Generate refs and custom midpoint labels without crossing any stock-day segment.

    score=(mean of the k midpoint observations in the q-window / current midpoint)-1.
    A tiny |score| <= zero_tolerance is considered a numerical tie and becomes flat.
    IDs: 0=down, 1=flat, 2=up.
    """
    if q not in Q_VALUES:
        raise ValueError(f"Unsupported q={q}")
    mid = np.asarray(part["mid"], dtype=np.float64)
    seg = np.asarray(part["segment"])
    n = len(mid)
    changes = np.r_[True, seg[1:] != seg[:-1]]
    starts = np.flatnonzero(changes)
    all_refs, all_y, all_score, all_lo, all_hi = [], [], [], [], []

    for i, lo in enumerate(starts):
        hi = int(starts[i + 1]) if i + 1 < len(starts) else n
        # Inclusive label interval [t-q+1, t+(k-q)] around the reference row t = e + horizon (horizon=0: t = e).
        # Last label index must be < hi. refs stay the window-end rows e.
        refs = np.arange(lo + history - 1, hi - horizon - (K - q), dtype=np.int64)
        if refs.size == 0:
            continue
        t = refs + horizon
        left = t - q + 1
        right_exclusive = t + (K - q) + 1
        prefix = np.r_[0.0, np.cumsum(mid[lo:hi], dtype=np.float64)]
        # Prefix indices are local to this segment.
        local_left = left - lo
        local_right = right_exclusive - lo
        sums = prefix[local_right] - prefix[local_left]
        avg_mid = sums / K
        rel_move = avg_mid / mid[t] - 1.0

        # Absolute price threshold is converted to a per-reference relative threshold.
        # At threshold=0, zero_tolerance handles floating-point noise around exact ties.
        rel_threshold = np.maximum(zero_tolerance, threshold_price_units / mid[t])
        y = np.full(len(refs), 1, dtype=np.int64)
        y[rel_move < -rel_threshold] = 0  # down
        y[rel_move > rel_threshold] = 2   # up
        all_refs.append(refs)
        all_y.append(y)
        all_score.append(rel_move)
        all_lo.append(left)
        all_hi.append(right_exclusive - 1)

    if not all_refs:
        raise ValueError(f"No eligible windows for q={q}; check history and segment lengths")
    return (np.concatenate(all_refs), np.concatenate(all_y), np.concatenate(all_score),
            np.concatenate(all_lo), np.concatenate(all_hi))


def make_label_frame(part: dict, refs: np.ndarray, y: np.ndarray, scores: np.ndarray,
                     left: np.ndarray, right: np.ndarray, split_name: str, q: int):
    return pd.DataFrame({
        "split": split_name,
        "global_row_index": part["global_index"][refs],
        "stock_id": part["stock"][refs],
        "day": part["day"][refs],
        "reference_mid_price": part["mid"][left + q - 1],  # mid at t = e + horizon
        "label_interval_start_global_row": part["global_index"][left],
        "label_interval_end_global_row": part["global_index"][right],
        "relative_midpoint_change": scores,
        "label_id": y,
        "label": [CLASS_NAMES[int(v)] for v in y],
        "q": q,
        "k": K,
    })


def prepare_all_labels(parts: dict, args, label_dir: Path, logger: TeeLogger):
    """Generate and save all three q-specific CSVs before starting any model training."""
    label_dir.mkdir(parents=True, exist_ok=True)
    prepared = {}
    logger.log("\nPREPARING ALL THREE LABEL FILES (0=down, 1=flat, 2=up)")
    for q in Q_VALUES:
        split_data = {}
        frames = []
        for split_name, part in parts.items():
            refs, y, scores, left, right = generate_labels(
                part, q, args.history, args.zero_tolerance, args.threshold_price_units, args.horizon
            )
            split_data[split_name] = (refs, y)
            frames.append(make_label_frame(part, refs, y, scores, left, right, split_name, q))
            counts = np.bincount(y, minlength=3)
            logger.log(f"q={q} {split_name:5s}: down/flat/up={counts.tolist()} "
                       f"({100.0 * counts[1] / max(counts.sum(), 1):.3f}% flat)")
        train_y = split_data["train"][1]
        if len(np.unique(train_y)) != 3:
            raise RuntimeError(f"q={q}: training labels do not contain all three classes; no models were started")
        out = label_dir / f"labels_q{q}.csv"
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        logger.log(f"Saved {out} ({sum(len(f) for f in frames):,} labelled references)")
        prepared[q] = split_data
    return prepared


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def proportions(y: np.ndarray, prefix: str):
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=3)
    total = max(int(counts.sum()), 1)
    return {
        f"{prefix}_n": int(counts.sum()),
        f"{prefix}_down_pct": 100.0 * counts[0] / total,
        f"{prefix}_flat_pct": 100.0 * counts[1] / total,
        f"{prefix}_up_pct": 100.0 * counts[2] / total,
    }


@torch.no_grad()
def evaluate(model, loader, device, amp: bool):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
        ys.append(y.numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    yt, yp = np.concatenate(ys), np.concatenate(ps)
    return metric_dict(yt, yp), yt, yp


def train_one_run(tag: str, start_msg: str, run_dir: Path, ckpt_meta: dict, summary_head: dict,
                  parts: dict, split_data: dict, args, logger: TeeLogger, device):
    """Train DeepLOB on one label variant and write its metrics.

    Shared by the q sweep (train_one_q) and the horizon-k sweep (run_rq3_horizon_local.train_one_k).
    tag is the log prefix (e.g. "q=10"); ckpt_meta and summary_head are the variant-specific leading
    fields of the checkpoint and of metrics.json.
    """
    seed_everything(args.seed)
    logger.log("\n" + "=" * 76)
    logger.log(start_msg)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_y = split_data["train"][1]
    if len(np.unique(train_y)) != 3:
        raise RuntimeError(f"{tag}: training labels do not contain all 3 classes; refusing to train")

    datasets = {}
    for split_name, part in parts.items():
        refs, y = split_data[split_name]
        datasets[split_name] = WindowDataset(part["x"], refs, y, args.history)
    pin = device.type == "cuda"
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin, generator=generator, drop_last=False)
    eval_loaders = {name: DataLoader(datasets[name], batch_size=args.batch_size * 2, shuffle=False,
                                     num_workers=0, pin_memory=pin)
                    for name in ("val", "day9", "day10")}

    counts = np.bincount(train_y, minlength=3)
    weights = len(train_y) / (3.0 * np.maximum(counts, 1))
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    model = DeepLOB(levels=args.levels, n_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    amp = bool(device.type == "cuda" and not args.no_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_f1, best_epoch, stale = -1.0, 0, 0
    best_state = None
    history = []
    start_time = time.time()
    logger.log(f"{tag}: device={device}; batch={args.batch_size}; AMP={amp}; "
               f"train_windows={len(datasets['train']):,}; val_windows={len(datasets['val']):,}; "
               f"test_windows={len(datasets['day9']) + len(datasets['day10']):,}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().item()) * len(y)
            seen += len(y)
            if args.log_every and batch_idx % args.log_every == 0:
                logger.log(f"{tag} epoch={epoch} batch={batch_idx}/{len(train_loader)} loss={loss.item():.5f}")

        val_metrics, _, _ = evaluate(model, eval_loaders["val"], device, amp)
        row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1),
               "val_macro_f1": val_metrics["macro_f1"], "val_mcc": val_metrics["mcc"]}
        history.append(row)
        logger.log(f"{tag} epoch={epoch}/{args.epochs} train_loss={row['train_loss']:.6f} "
                   f"val_macro_f1={row['val_macro_f1']:.5f} val_mcc={row['val_mcc']:.5f}")
        if row["val_macro_f1"] > best_f1 + 1e-8:
            best_f1, best_epoch, stale = row["val_macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, **ckpt_meta, "seed": args.seed,
                        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
                        "class_map": CLASS_NAMES, "config": vars(args)}, run_dir / "best_deeplob.pt")
        else:
            stale += 1
            if stale >= args.patience:
                logger.log(f"{tag}: early stopping after {epoch} epochs; best epoch={best_epoch}")
                break

    if best_state is None:
        raise RuntimeError(f"{tag}: no best checkpoint was produced")
    model.load_state_dict(best_state)
    metrics_rows = []
    y_all, p_all = [], []
    for split_name in ("val", "day9", "day10"):
        metrics, yt, yp = evaluate(model, eval_loaders[split_name], device, amp)
        metrics_rows.append({"split": split_name, **metrics,
                             **proportions(yt, "true"), **proportions(yp, "pred")})
        if split_name in ("day9", "day10"):
            y_all.append(yt); p_all.append(yp)
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        pd.DataFrame(cm, index=["true_down", "true_flat", "true_up"],
                     columns=["pred_down", "pred_flat", "pred_up"]).to_csv(run_dir / f"confusion_{split_name}.csv")
    y_test, p_test = np.concatenate(y_all), np.concatenate(p_all)
    test_metrics = metric_dict(y_test, p_test)
    metrics_rows.append({"split": "test_day9_day10_combined", **test_metrics,
                         **proportions(y_test, "true"), **proportions(p_test, "pred")})
    pd.DataFrame(metrics_rows).to_csv(run_dir / "metrics_by_split.csv", index=False)
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)

    summary = {
        **summary_head,
        "threshold_price_units": args.threshold_price_units,
        "zero_tolerance_relative": args.zero_tolerance,
        "seed": args.seed, "history": args.history, "levels": args.levels,
        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        **{f"test_{k}": v for k, v in test_metrics.items()},
        **proportions(train_y, "train"), **proportions(split_data["val"][1], "val"),
        **proportions(y_test, "test"), **proportions(p_test, "pred_test"),
        "train_windows": len(train_y), "val_windows": len(split_data["val"][1]),
        "test_windows": len(y_test), "runtime_seconds": time.time() - start_time,
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "amp": amp, "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0),
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.log(json.dumps(summary, indent=2, default=str))
    logger.log(f"{tag} checkpoint={run_dir / 'best_deeplob.pt'}")
    return summary


def train_one_q(q: int, parts: dict, split_data: dict, args, root_out: Path, logger: TeeLogger, device):
    name = "all past" if q == 10 else "past + future" if q == 5 else "all future"
    head = {"q": q, "q_interpretation": {10: "all_past", 5: "half_past_half_future", 0: "all_future"}[q],
            "horizon": args.horizon, "norm": args.norm}
    return train_one_run(f"q={q}", f"START q={q}: {name}", root_out / f"q{q}", {"q": q}, head,
                         parts, split_data, args, logger, device)


def make_combined_plots(summaries, output: Path, logger: TeeLogger):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        df = pd.DataFrame(summaries).sort_values("q")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].plot(df["q"], df["test_macro_f1"], marker="o")
        axes[0].set(title="Test macro-F1 vs q", xlabel="q (historical rows in 10-row label)", ylabel="Macro-F1")
        axes[1].plot(df["q"], df["test_mcc"], marker="o")
        axes[1].set(title="Test MCC vs q", xlabel="q (historical rows in 10-row label)", ylabel="MCC")
        for ax in axes:
            ax.set_xticks([0, 5, 10]); ax.grid(True, alpha=0.25)
        fig.tight_layout(); fig.savefig(output / "rq3_test_metrics_vs_q.png", dpi=180); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.8))
        df = df.sort_values("q")
        bottom = np.zeros(len(df))
        for cls, color in [("down", "#d95f5f"), ("flat", "#a5a5a5"), ("up", "#4b80c8")]:
            vals = df[f"test_{cls}_pct"].to_numpy()
            ax.bar([str(int(q)) for q in df.q], vals, bottom=bottom, label=cls.title(), color=color)
            bottom += vals
        ax.set(title="True test-label distribution", xlabel="q", ylabel="Class proportion (%)", ylim=(0, 100))
        ax.legend(); ax.grid(axis="y", alpha=0.2); fig.tight_layout()
        fig.savefig(output / "rq3_test_class_proportions.png", dpi=180); plt.close(fig)
        logger.log("Saved summary plots")
    except ImportError:
        logger.log("matplotlib unavailable; skipped plots (CSV summaries are still saved)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-file", type=Path, default=ROOT / "data" / "processed" / "fi2010.npz")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: results/rq3_local (horizon 0, norm train) else results/rq3_q_h<h>_<norm>_local")
    p.add_argument("--horizon", type=int, default=0,
                   help="rows between the input window end e and the label reference row t = e + horizon; default 0")
    p.add_argument("--norm", choices=("released", "train"), default="released",
                   help="released: as the DeepLOB paper (released ZScore files); train: own z-score from days 1-7 for all days")
    p.add_argument("--history", type=int, default=100)
    p.add_argument("--levels", type=int, default=10)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--zero-tolerance", type=float, default=1e-12,
                   help="Numerical tolerance on relative midpoint change; only used at zero threshold")
    p.add_argument("--threshold-price-units", type=float, default=0.0,
                   help="Optional absolute midpoint threshold in raw FI-2010 price units; default zero")
    p.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    p.add_argument("--allow-cpu", action="store_true", help="Allow CPU only if CUDA is unavailable (not recommended)")
    p.add_argument("--log-every", type=int, default=0, help="Log every N training batches; 0 disables batch logs")
    args = p.parse_args()

    if args.horizon < 0:
        raise SystemExit("--horizon must be >= 0")
    if args.out_dir is None:
        name = "rq3_local" if (args.horizon == 0 and args.norm == "train") else f"rq3_q_h{args.horizon}_{args.norm}_local"
        args.out_dir = ROOT / "results" / name
    args.data_file = args.data_file if args.data_file.is_absolute() else ROOT / args.data_file
    args.out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if (args.out_dir / "summary.csv").exists():
        raise SystemExit(f"{args.out_dir} already holds results; choose another --out-dir (nothing was changed)")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "run.log"
    logger = TeeLogger(log_path)
    try:
        logger.log(f"Repository root: {ROOT}")
        logger.log(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            props = torch.cuda.get_device_properties(device)
            logger.log(f"CUDA: {torch.version.cuda} | GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GiB")
        else:
            if not args.allow_cpu:
                raise RuntimeError("CUDA is unavailable. Refusing to silently train on CPU. Install a CUDA-enabled PyTorch build, verify torch.cuda.is_available(), then rerun. Use --allow-cpu only deliberately.")
            device = torch.device("cpu")
            logger.log("CUDA unavailable; explicitly allowing CPU training")

        if args.history < 20:
            raise ValueError("DeepLOB requires history >=20; this experiment uses 100")
        if args.levels != 10:
            raise ValueError("This experiment is configured for the 10-level FI-2010 DeepLOB architecture")
        if args.threshold_price_units < 0 or args.zero_tolerance < 0:
            raise ValueError("Threshold and zero tolerance must be non-negative")

        ensure_prepared_data(args.data_file, logger)
        parts = load_raw_splits(args.data_file, logger, args.norm)
        summaries = []
        # Generate and audit all three label files first. If any variant is degenerate,
        # stop before spending GPU time on any of the three trainings.
        prepared_labels = prepare_all_labels(parts, args, args.out_dir / "labels", logger)

        for q in Q_VALUES:
            summary = train_one_q(q, parts, prepared_labels[q], args, args.out_dir, logger, device)
            summaries.append(summary)
            pd.DataFrame(summaries).to_csv(args.out_dir / "summary_partial.csv", index=False)

        pd.DataFrame(summaries).to_csv(args.out_dir / "summary.csv", index=False)
        make_combined_plots(summaries, args.out_dir, logger)
        manifest = {
            "q_values_order": list(Q_VALUES), "k": K, "class_map": CLASS_NAMES,
            "formula": "t=e+horizon; mean(mid[t-q+1 .. t+(k-q)]) / mid[t] - 1", "horizon": args.horizon,
            "input": "past-only DeepLOB history window of 100 rows ending at e",
            "split": "days1-7 train, day8 validation, days9-10 test; stock/day segments isolated",
            "normalization": ("released FI-2010 ZScore: days1-7 own z-score, days8-10 as released"
                              if args.norm == "released" else "per-feature z-score fitted on days1-7 only"),
            "threshold_price_units": args.threshold_price_units,
            "zero_tolerance_relative": args.zero_tolerance,
            "best_checkpoint": "highest validation macro-F1",
            "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        }
        (args.out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logger.log("\nALL THREE RUNS COMPLETED")
        logger.log(f"Label CSVs: {args.out_dir / 'labels'}")
        logger.log(f"Summary: {args.out_dir / 'summary.csv'}")
        logger.log(f"Log: {log_path}")
    except Exception as exc:
        logger.log(f"\nFAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
