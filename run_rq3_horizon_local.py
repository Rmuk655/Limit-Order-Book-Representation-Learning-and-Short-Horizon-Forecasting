#!/usr/bin/env python3
"""FI-2010 label-horizon robustness: all-past labels with k={2,5}, predicted at horizon h=10.

Run from anywhere (paths are resolved relative to this script's repository root):
    python run_rq3_horizon_local.py

For an input window ending at reference row e, the target row is t = e + h (h = 10).
The label is the all-past (q = k) midpoint label evaluated at t:
    S = mean(mid[t-k+1 : t+1]) / mid[t] - 1
so only k varies (2, 5); the forecast horizon h is fixed.

Class IDs follow the supplied diagram: 0=down, 1=flat, 2=up.
The model always receives the past-only 100-row LOB window ending at e.
Data split, normalisation, model and training loop are identical to run_rq3_local.py.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from run_rq3_local import (
    CLASS_NAMES,
    ROOT,
    DeepLOB,
    TeeLogger,
    WindowDataset,
    ensure_prepared_data,
    evaluate,
    load_raw_splits,
    metric_dict,
    proportions,
    seed_everything,
)

H = 10
K_VALUES = (2, 5)
LABEL_NAME = "all_past"  # overridden by run_rq3_deeplob_label_local.py


def generate_labels(part: dict, k: int, h: int, history: int, zero_tolerance: float,
                    threshold_price_units: float = 0.0):
    """Refs e and all-past labels at t=e+h without crossing any stock-day segment.

    score = mean(mid[t-k+1..t]) / mid[t] - 1 ; IDs: 0=down, 1=flat, 2=up.
    """
    mid = np.asarray(part["mid"], dtype=np.float64)
    seg = np.asarray(part["segment"])
    n = len(mid)
    changes = np.r_[True, seg[1:] != seg[:-1]]
    starts = np.flatnonzero(changes)
    all_refs, all_y, all_score, all_lo, all_hi = [], [], [], [], []

    for i, lo in enumerate(starts):
        hi = int(starts[i + 1]) if i + 1 < len(starts) else n
        # Input window [e-history+1, e] and target t=e+h must both lie inside the segment.
        refs = np.arange(lo + history - 1, hi - h, dtype=np.int64)
        if refs.size == 0:
            continue
        t = refs + h
        left = t - k + 1  # >= e+1 since k <= h, and always >= lo
        prefix = np.r_[0.0, np.cumsum(mid[lo:hi], dtype=np.float64)]
        sums = prefix[t + 1 - lo] - prefix[left - lo]
        rel_move = sums / k / mid[t] - 1.0

        rel_threshold = np.maximum(zero_tolerance, threshold_price_units / mid[t])
        y = np.full(len(refs), 1, dtype=np.int64)
        y[rel_move < -rel_threshold] = 0  # down
        y[rel_move > rel_threshold] = 2   # up
        all_refs.append(refs)
        all_y.append(y)
        all_score.append(rel_move)
        all_lo.append(left)
        all_hi.append(t)

    if not all_refs:
        raise ValueError(f"No eligible windows for k={k}, h={h}; check history and segment lengths")
    return (np.concatenate(all_refs), np.concatenate(all_y), np.concatenate(all_score),
            np.concatenate(all_lo), np.concatenate(all_hi))


def make_label_frame(part: dict, refs, y, scores, left, right, split_name: str, k: int):
    return pd.DataFrame({
        "split": split_name,
        "global_row_index": part["global_index"][refs],
        "stock_id": part["stock"][refs],
        "day": part["day"][refs],
        "reference_mid_price": part["mid"][right],
        "label_interval_start_global_row": part["global_index"][left],
        "label_interval_end_global_row": part["global_index"][right],
        "relative_midpoint_change": scores,
        "label_id": y,
        "label": [CLASS_NAMES[int(v)] for v in y],
        "k": k,
        "q": k,
        "h": H,
    })


def prepare_all_labels(parts: dict, args, label_dir: Path, logger: TeeLogger):
    """Generate and save all k-specific CSVs before starting any model training."""
    label_dir.mkdir(parents=True, exist_ok=True)
    prepared = {}
    logger.log(f"\nPREPARING ALL LABEL FILES, h={H} (0=down, 1=flat, 2=up)")
    for k in K_VALUES:
        split_data = {}
        frames = []
        for split_name, part in parts.items():
            refs, y, scores, left, right = generate_labels(
                part, k, H, args.history, args.zero_tolerance, args.threshold_price_units
            )
            split_data[split_name] = (refs, y)
            frames.append(make_label_frame(part, refs, y, scores, left, right, split_name, k))
            counts = np.bincount(y, minlength=3)
            logger.log(f"k={k} {split_name:5s}: down/flat/up={counts.tolist()} "
                       f"({100.0 * counts[1] / max(counts.sum(), 1):.3f}% flat)")
        if len(np.unique(split_data["train"][1])) != 3:
            raise RuntimeError(f"k={k}: training labels do not contain all three classes; no models were started")
        out = label_dir / f"labels_k{k}_h{H}.csv"
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        logger.log(f"Saved {out} ({sum(len(f) for f in frames):,} labelled references)")
        prepared[k] = split_data
    return prepared


def train_one_k(k: int, parts: dict, split_data: dict, args, root_out: Path, logger: TeeLogger, device):
    seed_everything(args.seed)
    logger.log("\n" + "=" * 76)
    logger.log(f"START k={k}: all-past label over {k} rows, horizon h={H}")

    run_dir = root_out / f"k{k}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_y = split_data["train"][1]
    datasets = {name: WindowDataset(part["x"], split_data[name][0], split_data[name][1], args.history)
                for name, part in parts.items()}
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
    logger.log(f"k={k}: device={device}; batch={args.batch_size}; AMP={amp}; "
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
                logger.log(f"k={k} epoch={epoch} batch={batch_idx}/{len(train_loader)} loss={loss.item():.5f}")

        val_metrics, _, _ = evaluate(model, eval_loaders["val"], device, amp)
        row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1),
               "val_macro_f1": val_metrics["macro_f1"], "val_mcc": val_metrics["mcc"]}
        history.append(row)
        logger.log(f"k={k} epoch={epoch}/{args.epochs} train_loss={row['train_loss']:.6f} "
                   f"val_macro_f1={row['val_macro_f1']:.5f} val_mcc={row['val_mcc']:.5f}")
        if row["val_macro_f1"] > best_f1 + 1e-8:
            best_f1, best_epoch, stale = row["val_macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, "k": k, "h": H, "seed": args.seed,
                        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
                        "class_map": CLASS_NAMES, "config": vars(args)}, run_dir / "best_deeplob.pt")
        else:
            stale += 1
            if stale >= args.patience:
                logger.log(f"k={k}: early stopping after {epoch} epochs; best epoch={best_epoch}")
                break

    if best_state is None:
        raise RuntimeError(f"k={k}: no best checkpoint was produced")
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
        "k": k, "h": H, "label": LABEL_NAME,
        "threshold_price_units": args.threshold_price_units,
        "zero_tolerance_relative": args.zero_tolerance,
        "seed": args.seed, "history": args.history, "levels": args.levels,
        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        **{f"test_{m}": v for m, v in test_metrics.items()},
        **proportions(train_y, "train"), **proportions(split_data["val"][1], "val"),
        **proportions(y_test, "test"), **proportions(p_test, "pred_test"),
        "train_windows": len(train_y), "val_windows": len(split_data["val"][1]),
        "test_windows": len(y_test), "runtime_seconds": time.time() - start_time,
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "amp": amp, "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0),
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.log(json.dumps(summary, indent=2, default=str))
    logger.log(f"k={k} checkpoint={run_dir / 'best_deeplob.pt'}")
    return summary


def make_combined_plots(summaries, output: Path, logger: TeeLogger):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        df = pd.DataFrame(summaries).sort_values("k")
        xlabel = f"k (past rows in all-past label, h={H})"
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].plot(df["k"], df["test_macro_f1"], marker="o")
        axes[0].set(title=f"Test macro-F1 vs k (h={H})", xlabel=xlabel, ylabel="Macro-F1")
        axes[1].plot(df["k"], df["test_mcc"], marker="o")
        axes[1].set(title=f"Test MCC vs k (h={H})", xlabel=xlabel, ylabel="MCC")
        for ax in axes:
            ax.set_xticks(list(K_VALUES)); ax.grid(True, alpha=0.25)
        fig.tight_layout(); fig.savefig(output / "rq3_horizon_test_metrics_vs_k.png", dpi=180); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.8))
        bottom = np.zeros(len(df))
        for cls, color in [("down", "#d95f5f"), ("flat", "#a5a5a5"), ("up", "#4b80c8")]:
            vals = df[f"test_{cls}_pct"].to_numpy()
            ax.bar([str(int(k)) for k in df.k], vals, bottom=bottom, label=cls.title(), color=color)
            bottom += vals
        ax.set(title=f"True test-label distribution (h={H})", xlabel="k", ylabel="Class proportion (%)", ylim=(0, 100))
        ax.legend(); ax.grid(axis="y", alpha=0.2); fig.tight_layout()
        fig.savefig(output / "rq3_horizon_test_class_proportions.png", dpi=180); plt.close(fig)
        logger.log("Saved summary plots")
    except ImportError:
        logger.log("matplotlib unavailable; skipped plots (CSV summaries are still saved)")


def main():
    global H, K_VALUES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-file", type=Path, default=ROOT / "data" / "processed" / "fi2010.npz")
    p.add_argument("--horizon", type=int, default=H, help="forecast horizon h (rows ahead); default %(default)s")
    p.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES),
                   help="all-past averaging lengths k (each must be >= 2 and <= h); default %(default)s")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: results/rq3_horizon_h<h>_k<k...>_local (never an existing results folder)")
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

    H, K_VALUES = args.horizon, tuple(args.k_values)
    if any(k < 2 or k > H for k in K_VALUES):
        raise SystemExit(f"each k must satisfy 2 <= k <= h; got k={K_VALUES}, h={H}")
    if args.out_dir is None:
        args.out_dir = ROOT / "results" / f"rq3_horizon_h{H}_k{'-'.join(map(str, K_VALUES))}_local"
    if (args.out_dir / "summary.csv").exists():
        raise SystemExit(f"{args.out_dir} already holds results; choose another --out-dir (nothing was changed)")
    args.data_file = args.data_file if args.data_file.is_absolute() else ROOT / args.data_file
    args.out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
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
        parts = load_raw_splits(args.data_file, logger)
        summaries = []
        # Audit all label files first; stop before any GPU time if one is degenerate.
        prepared_labels = prepare_all_labels(parts, args, args.out_dir / "labels", logger)

        for k in K_VALUES:
            summary = train_one_k(k, parts, prepared_labels[k], args, args.out_dir, logger, device)
            summaries.append(summary)
            pd.DataFrame(summaries).to_csv(args.out_dir / "summary_partial.csv", index=False)

        pd.DataFrame(summaries).to_csv(args.out_dir / "summary.csv", index=False)
        make_combined_plots(summaries, args.out_dir, logger)
        manifest = {
            "k_values_order": list(K_VALUES), "h": H, "class_map": CLASS_NAMES,
            "formula": "t=e+h; mean(mid[t-k+1 .. t]) / mid[t] - 1",
            "input": "past-only DeepLOB history window of 100 rows ending at e",
            "split": "days1-7 train, day8 validation, days9-10 test; stock/day segments isolated",
            "normalization": "per-feature z-score fitted on days1-7 only",
            "threshold_price_units": args.threshold_price_units,
            "zero_tolerance_relative": args.zero_tolerance,
            "best_checkpoint": "highest validation macro-F1",
            "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        }
        (args.out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logger.log("\nALL RUNS COMPLETED")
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
