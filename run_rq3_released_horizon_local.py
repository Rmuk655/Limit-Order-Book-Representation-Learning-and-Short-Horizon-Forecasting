#!/usr/bin/env python3
"""FI-2010 released labels and released normalisation: how robust are the conclusions to the label horizon?

    python run_rq3_released_horizon_local.py                         # horizons 10 20 50 100, seed 1234
    python run_rq3_released_horizon_local.py --seeds 1234 1235 1236  # mean +- std over seeds
    python run_rq3_released_horizon_local.py --paper-training        # lr 0.01, eps 1, patience 20, 100 epochs, unweighted loss
    python run_rq3_released_horizon_local.py --plot-only --out-dir results/<existing>

Labels : the FI-2010 label columns 144-148 as released (horizon k = 10, 20, 30, 50, 100 events = 1, 2, 3, 5, 10 rows);
         nothing is regenerated. The label of the window ending at row e is the released label stored at row e.
Inputs : released normalisation (lobrl.data.fi2010_arrays(norm="released")): days 1-7 z-scored with their own
         mean/std (identical to the released ZScore files), days 8-10 exactly as released.
Split  : days 1-7 train, day 8 validation (early stopping on macro-F1), days 9 and 10 test (also reported combined).
Model  : DeepLOB, past-only 100-row window of 10 levels (same model, window and loop settings as run_rq3_local.py).
Classes: remapped to 0=down, 1=flat, 2=up (released: 1=up, 2=stationary, 3=down).
Metrics: accuracy, macro-F1, weighted-F1 (the paper's F1: its recall equals accuracy), MCC, per split.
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
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from run_rq3_local import (
    CLASS_NAMES,
    ROOT,
    DeepLOB,
    TeeLogger,
    WindowDataset,
    evaluate,
    metric_dict,
    proportions,
    seed_everything,
)

sys.path.insert(0, str(ROOT / "src"))
from lobrl.data import FI_HORIZONS, fi2010_arrays, window_ends  # noqa: E402

HORIZONS = (10, 20, 50, 100)  # events; rows = events // 10
SPLITS = ("train", "val", "day9", "day10")
METRICS = ("accuracy", "macro_f1", "weighted_f1", "mcc")
METRIC_TITLES = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "weighted_f1": "Weighted F1", "mcc": "MCC"}


def full_metrics(y_true, y_pred):
    m = metric_dict(y_true, y_pred)
    m["weighted_f1"] = float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="weighted", zero_division=0))
    return m


def load_parts(logger):
    """{split: (x, segment)} plus released labels y (n, 5) remapped to 0=down,1=flat,2=up."""
    arrays = fi2010_arrays("released")
    parts = {}
    for name in SPLITS:
        x, y, stock, day = arrays[name]
        parts[name] = {"x": x, "y": 2 - y.astype(np.int64), "segment": stock.astype(np.int64) * 100 + day.astype(np.int64)}
        logger.log(f"{name:5s}: {len(x):,} rows")
    return parts


def make_refs(parts, horizon, history):
    """Window ends and labels for one horizon; windows stay in one stock-day and the label stays in it too."""
    col = FI_HORIZONS.index(horizon)
    out = {}
    for name, p in parts.items():
        refs = np.flatnonzero(window_ends(p["segment"], history, horizon // 10))
        out[name] = (refs, p["y"][refs, col])
    if len(np.unique(out["train"][1])) != 3:
        raise RuntimeError(f"horizon {horizon}: training labels do not contain all three classes")
    return out


def train_one(horizon, seed, parts, split_data, args, out_dir, logger, device):
    seed_everything(seed)
    run_dir = out_dir / f"h{horizon}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.log("\n" + "=" * 76)
    logger.log(f"START horizon={horizon} events ({horizon // 10} rows) seed={seed}")

    datasets = {n: WindowDataset(parts[n]["x"], *split_data[n], args.history) for n in SPLITS}
    pin = device.type == "cuda"
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True, num_workers=0,
                              pin_memory=pin, generator=torch.Generator().manual_seed(seed))
    eval_loaders = {n: DataLoader(datasets[n], batch_size=args.batch_size * 2, shuffle=False, num_workers=0,
                                  pin_memory=pin) for n in ("val", "day9", "day10")}

    train_y = split_data["train"][1]
    counts = np.bincount(train_y, minlength=3)
    weight = None
    if not args.no_class_weights:
        weight = torch.tensor(len(train_y) / (3.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    model = DeepLOB(levels=args.levels, n_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, eps=args.epsilon)
    criterion = nn.CrossEntropyLoss(weight=weight)
    amp = bool(device.type == "cuda" and not args.no_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    logger.log(f"h={horizon}: train/val/test windows = {len(datasets['train']):,}/{len(datasets['val']):,}/"
               f"{len(datasets['day9']) + len(datasets['day10']):,}; class weights={None if weight is None else weight.tolist()}")

    best_f1, best_epoch, stale, best_state, hist = -1.0, 0, 0, None, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().item()) * len(y)
            seen += len(y)
        vm, _, _ = evaluate(model, eval_loaders["val"], device, amp)
        hist.append({"epoch": epoch, "train_loss": loss_sum / max(seen, 1),
                     "val_macro_f1": vm["macro_f1"], "val_mcc": vm["mcc"], "val_accuracy": vm["accuracy"]})
        logger.log(f"h={horizon} seed={seed} epoch={epoch}/{args.epochs} train_loss={hist[-1]['train_loss']:.6f} "
                   f"val_macro_f1={vm['macro_f1']:.5f} val_mcc={vm['mcc']:.5f}")
        if vm["macro_f1"] > best_f1 + 1e-8:
            best_f1, best_epoch, stale = vm["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, "horizon": horizon, "seed": seed, "best_epoch": best_epoch,
                        "config": vars(args)}, run_dir / "best_deeplob.pt")
        else:
            stale += 1
            if stale >= args.patience:
                logger.log(f"h={horizon}: early stopping after {epoch} epochs; best epoch={best_epoch}")
                break
    model.load_state_dict(best_state)

    rows, ys, ps = [], [], []
    for n in ("val", "day9", "day10"):
        m, yt, yp = evaluate(model, eval_loaders[n], device, amp)
        rows.append({"split": n, **full_metrics(yt, yp), **proportions(yt, "true"), **proportions(yp, "pred")})
        if n != "val":
            ys.append(yt); ps.append(yp)
        pd.DataFrame(confusion_matrix(yt, yp, labels=[0, 1, 2]), index=["true_down", "true_flat", "true_up"],
                     columns=["pred_down", "pred_flat", "pred_up"]).to_csv(run_dir / f"confusion_{n}.csv")
    yt, yp = np.concatenate(ys), np.concatenate(ps)
    rows.append({"split": "test", **full_metrics(yt, yp), **proportions(yt, "true"), **proportions(yp, "pred")})
    pd.DataFrame(rows).to_csv(run_dir / "metrics_by_split.csv", index=False)
    pd.DataFrame(hist).to_csv(run_dir / "training_history.csv", index=False)

    majority = int(np.argmax(counts))  # reference: always predict the most frequent training class
    maj = full_metrics(yt, np.full_like(yt, majority))
    summary = {"horizon_events": horizon, "horizon_rows": horizon // 10, "seed": seed, "best_epoch": best_epoch,
               "best_val_macro_f1": best_f1,
               **{f"test_{k}": v for k, v in rows[-1].items() if k in METRICS},
               **{f"{s}_{k}": r[k] for s, r in (("day9", rows[1]), ("day10", rows[2])) for k in METRICS},
               **{f"majority_{k}": v for k, v in maj.items()},
               **proportions(train_y, "train"), **proportions(yt, "test"), **proportions(yp, "pred_test"),
               "train_windows": len(train_y), "test_windows": len(yt), "runtime_seconds": time.time() - t0,
               "device": str(device)}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.log(f"h={horizon} seed={seed}: test acc={summary['test_accuracy']:.4f} macro_f1={summary['test_macro_f1']:.4f} "
               f"weighted_f1={summary['test_weighted_f1']:.4f} mcc={summary['test_mcc']:.4f}")
    return summary


def make_plots(df: pd.DataFrame, out_dir: Path, logger=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = df.drop(columns=["device"], errors="ignore").select_dtypes("number").groupby("horizon_events").agg(["mean", "std"])
    hs = list(agg.index)
    multi = df["seed"].nunique() > 1
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, m in zip(axes, METRICS):
        mean, std = agg[f"test_{m}"]["mean"].to_numpy(), agg[f"test_{m}"]["std"].fillna(0).to_numpy()
        ax.errorbar(range(len(hs)), mean, yerr=std if multi else None, marker="o", capsize=3, label="DeepLOB (test)")
        if m != "mcc":
            ax.plot(range(len(hs)), agg[f"majority_{m}"]["mean"], "k--", alpha=0.5, label="majority class")
        for i, v in enumerate(mean):
            ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xticks(range(len(hs)), [str(h) for h in hs])
        ax.set(title=METRIC_TITLES[m], xlabel="label horizon k (events)", ylim=(0, 1) if m != "mcc" else (None, None))
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("FI-2010 released labels + released normalisation: test (days 9-10) vs label horizon"
                 + (f", mean ± std over {df['seed'].nunique()} seeds" if multi else ""))
    fig.tight_layout()
    fig.savefig(out_dir / "rq3_released_metrics_vs_horizon.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharex=True)
    for ax, m in zip(axes, METRICS):
        for day, style in (("day9", "o-"), ("day10", "s--")):
            ax.plot(range(len(hs)), agg[f"{day}_{m}"]["mean"], style, label=day)
        ax.set_xticks(range(len(hs)), [str(h) for h in hs])
        ax.set(title=f"{METRIC_TITLES[m]} per test day", xlabel="label horizon k (events)")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "rq3_released_metrics_by_day.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bottom = np.zeros(len(hs))
    for cls, color in (("down", "#d95f5f"), ("flat", "#a5a5a5"), ("up", "#4b80c8")):
        vals = agg[f"test_{cls}_pct"]["mean"].to_numpy()
        ax.bar([str(h) for h in hs], vals, bottom=bottom, label=cls.title(), color=color)
        bottom += vals
    ax.set(title="True test-label distribution (released labels)", xlabel="label horizon k (events)",
           ylabel="Class proportion (%)", ylim=(0, 100))
    ax.legend(); ax.grid(axis="y", alpha=0.2); fig.tight_layout()
    fig.savefig(out_dir / "rq3_released_class_proportions.png", dpi=180)
    plt.close(fig)
    if logger:
        logger.log("Saved plots")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS), choices=FI_HORIZONS,
                   help="released label horizons in events; default %(default)s")
    p.add_argument("--seeds", type=int, nargs="+", default=[1234])
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rq3_released_horizon_local")
    p.add_argument("--history", type=int, default=100)
    p.add_argument("--levels", type=int, default=10)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--epsilon", type=float, default=1e-8, help="Adam epsilon")
    p.add_argument("--no-class-weights", action="store_true", help="plain cross-entropy")
    p.add_argument("--paper-training", action="store_true",
                   help="Zhang et al. 2019 settings: lr 0.01, Adam eps 1, patience 20, 100 epochs, unweighted loss")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--plot-only", action="store_true", help="re-plot summary.csv in --out-dir")
    args = p.parse_args()
    if args.paper_training:
        args.learning_rate, args.epsilon, args.patience, args.epochs, args.no_class_weights = 0.01, 1.0, 20, 100, True
    args.out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir

    if args.plot_only:
        make_plots(pd.read_csv(args.out_dir / "summary.csv"), args.out_dir)
        print(f"Plots written to {args.out_dir}")
        return
    if (args.out_dir / "summary.csv").exists():
        raise SystemExit(f"{args.out_dir} already holds results; choose another --out-dir (nothing was changed)")
    if args.history < 20 or args.levels != 10:
        raise SystemExit("DeepLOB here needs history >= 20 and levels == 10")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logger = TeeLogger(args.out_dir / "run.log")
    try:
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            logger.log(f"CUDA GPU: {torch.cuda.get_device_properties(device).name}")
        elif args.allow_cpu:
            device = torch.device("cpu")
            logger.log("CUDA unavailable; explicitly allowing CPU training")
        else:
            raise RuntimeError("CUDA is unavailable. Refusing to silently train on CPU; use --allow-cpu deliberately.")
        logger.log(f"config: {vars(args)}")
        parts = load_parts(logger)
        labelled = {h: make_refs(parts, h, args.history) for h in args.horizons}  # fail before any GPU time
        for h, sd in labelled.items():
            for n in SPLITS:
                c = np.bincount(sd[n][1], minlength=3)
                logger.log(f"horizon={h} {n:5s}: down/flat/up={c.tolist()} ({100 * c[1] / c.sum():.1f}% flat)")

        summaries = []
        for h in args.horizons:
            for seed in args.seeds:
                summaries.append(train_one(h, seed, parts, labelled[h], args, args.out_dir, logger, device))
                pd.DataFrame(summaries).to_csv(args.out_dir / "summary_partial.csv", index=False)
        df = pd.DataFrame(summaries)
        df.to_csv(args.out_dir / "summary.csv", index=False)
        make_plots(df, args.out_dir, logger)
        (args.out_dir / "experiment_manifest.json").write_text(json.dumps({
            "labels": "FI-2010 released columns 144-148, horizons in events", "horizons": list(args.horizons),
            "seeds": list(args.seeds), "class_map": CLASS_NAMES,
            "normalisation": "released (days 1-7 own z-score; days 8-10 as released)",
            "split": "days 1-7 train, day 8 val, days 9-10 test", "metrics": list(METRICS),
            "training": {k: getattr(args, k) for k in ("epochs", "patience", "batch_size", "learning_rate", "epsilon",
                                                       "no_class_weights", "paper_training")},
        }, indent=2), encoding="utf-8")
        logger.log("\nALL RUNS COMPLETED")
    except Exception as exc:
        logger.log(f"\nFAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
