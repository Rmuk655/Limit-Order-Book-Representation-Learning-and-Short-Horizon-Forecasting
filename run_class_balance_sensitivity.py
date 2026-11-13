#!/usr/bin/env python3
"""Effective-class-balance sensitivity for DeepLOB on the FI-2010 all-past label (5 runs, 1 seed each; "natural" = unweighted CE, omega = 1).

Historical-pattern classification diagnostic (not future forecasting). The label, features, 100-row input
history, per-segment handling, training-only z-score and chronological split are reused unchanged from
run_rq3_local.py (q=10 = all-past):
    score = mean(mid[e-9 .. e]) / mid[e] - 1 ;  down: score < -tol, up: score > +tol, else flat (tol = 1e-12)
    class ids 0=down, 1=flat, 2=up ; train days 1-7, validation day 8, test days 9-10.

Conditions change only the effective training-loss contribution of each class, q_k, via per-class weights
    omega_k = q_k / p_k      (p_k = natural share of class k in the final training sequences)
so that p_k * omega_k = q_k. Loss = mean over the batch of omega_{y_i} * CE_i (reduction="none", plain mean;
NOT PyTorch's weighted-mean, which divides by the sum of batch weights). Dataset counts are never altered.

Examples:
    python run_class_balance_sensitivity.py --dry-run
    python run_class_balance_sensitivity.py --condition all
    python run_class_balance_sensitivity.py --condition moderate flat_rare --seed 1234 --epochs 5
    python run_class_balance_sensitivity.py --compare-only
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support)
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_rq3_local as base  # noqa: E402  (label generation, data loading, dataset, seeding: reused as is)
from run_rq3_local import DeepLOB, WindowDataset, generate_labels, load_raw_splits, seed_everything  # noqa: E402

SCRIPT_VERSION = "class_balance_sensitivity_v1"
Q = 10  # all-past label in run_rq3_local
CLASS_NAMES = base.CLASS_NAMES  # {0: down, 1: flat, 2: up}
NAME_TO_ID = {v: k for k, v in CLASS_NAMES.items()}
CLASSES = [CLASS_NAMES[i] for i in range(3)]
# Targets are written in Up / Flat / Down order, as specified.
# "natural" = None: q = p, so omega = 1 for every class (plain unweighted cross-entropy).
CONDITIONS: Dict[str, Optional[Dict[str, float]]] = {
    "balanced": {"up": 1 / 3, "flat": 1 / 3, "down": 1 / 3},
    "moderate": {"up": 0.40, "flat": 0.20, "down": 0.40},
    "flat_dominant": {"up": 0.05, "flat": 0.90, "down": 0.05},
    "flat_rare": {"up": 0.475, "flat": 0.05, "down": 0.475},
    "natural": None,
}
REFERENCE = "moderate"
# Fixed budget chosen from existing validation evidence only (results/rq3_local/q10/training_history.csv,
# same model/label/optimizer/seed, balanced weights): val macro-F1 rose to epoch 5 (0.7945) then fell/plateaued
# (0.7907 at epoch 8, 0.7919 at epoch 10) while train loss kept falling. Test scores were not used.
DEFAULT_EPOCHS = 5
APPROX_NATURAL_TOL = 0.02  # |q_k - p_k| <= 2 percentage points for every class
EVAL_SPLITS = ("val", "day9", "day10")


class Log:
    def __init__(self, path: Path | None = None):
        self.f = path.open("a", encoding="utf-8", buffering=1) if path else None

    def log(self, msg: str = ""):
        print(msg, flush=True)
        if self.f:
            self.f.write(str(msg) + "\n")

    def close(self):
        if self.f:
            self.f.close()


def sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- weights
def compute_class_weights(counts: np.ndarray, targets_by_name: Dict[str, float]) -> dict:
    """omega_k = q_k / p_k, indexed by class id. Fails clearly if any class is absent or targets are invalid."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape != (3,):
        raise ValueError(f"expected 3 class counts, got {counts.shape}")
    absent = [CLASS_NAMES[i] for i in range(3) if counts[i] == 0]
    if absent:
        raise ValueError(f"training class(es) absent: {absent}; counts={counts.tolist()}")
    p = counts / counts.sum()
    if targets_by_name is None:  # natural: q = p, omega = 1 (unweighted CE)
        q = p.copy()
    else:
        q = np.array([targets_by_name[CLASS_NAMES[i]] for i in range(3)], dtype=np.float64)
    if abs(q.sum() - 1.0) > 1e-9 or (q <= 0).any():
        raise ValueError(f"targets must be positive and sum to 1, got {q.tolist()}")
    omega = q / p
    return {"counts": counts.tolist(), "p": p.tolist(), "q": q.tolist(), "omega": omega.tolist(),
            "p_times_omega": (p * omega).tolist()}


# --------------------------------------------------------------------------- data context
class Context:
    pass


def labelled(part: dict, args):
    refs, y, *_ = generate_labels(part, Q, args.history, args.zero_tolerance, 0.0)
    if args.smoke:  # bug-hunting subset only: evenly strided windows, same code path
        sel = np.linspace(0, len(refs) - 1, min(args.smoke, len(refs))).astype(np.int64)
        refs, y = refs[sel], y[sel]
    return refs, y


def build_context(args, log: Log) -> Context:
    if not args.data_file.exists():
        raise SystemExit(f"Missing prepared data {args.data_file}. Prepare it first (no automatic download here).")
    ctx = Context()
    ctx.parts = load_raw_splits(args.data_file, log)
    ctx.split_data, ctx.ids, ctx.split_sha = {}, {}, {}
    for name, part in ctx.parts.items():
        refs, y = labelled(part, args)
        ctx.split_data[name] = (refs, y)
        gi = part["global_index"][refs]
        ctx.ids[name] = pd.DataFrame({"split": name, "stock_id": part["stock"][refs], "day": part["day"][refs],
                                      "global_row_index": gi, "true_label": y})
        ctx.split_sha[name] = sha(gi, y)
    ctx.data_sha = sha(*[p["x"] for p in ctx.parts.values()])
    ctx.label_fn_sha = hashlib.sha256(inspect.getsource(generate_labels).encode()).hexdigest()
    ctx.datasets = {n: WindowDataset(ctx.parts[n]["x"], *ctx.split_data[n], args.history) for n in ctx.parts}
    ctx.train_counts = np.bincount(ctx.split_data["train"][1], minlength=3)
    ctx.test_ids = pd.concat([ctx.ids["day9"], ctx.ids["day10"]], ignore_index=True)
    ctx.test_sha = sha(ctx.test_ids["global_row_index"].to_numpy(), ctx.test_ids["true_label"].to_numpy())
    return ctx


def verify_class_mapping(ctx: Context, args, log: Log):
    """Check ids/names/sign convention against an independent recomputation of the label formula."""
    assert CLASS_NAMES == {0: "down", 1: "flat", 2: "up"}, CLASS_NAMES
    part = ctx.parts["train"]
    refs, y, score, _, _ = generate_labels(part, Q, args.history, args.zero_tolerance, 0.0)
    tol = args.zero_tolerance
    assert (y[score < -tol] == NAME_TO_ID["down"]).all()
    assert (y[score > tol] == NAME_TO_ID["up"]).all()
    assert (y[np.abs(score) <= tol] == NAME_TO_ID["flat"]).all()
    rng = np.random.default_rng(0)
    pick = rng.choice(len(refs), size=min(3000, len(refs)), replace=False)
    mid, seg = part["mid"], part["segment"]
    for i in pick:
        e = int(refs[i])
        assert seg[e - 9] == seg[e] and e - args.history + 1 >= 0 and seg[e - args.history + 1] == seg[e]
        s = mid[e - 9:e + 1].mean() / mid[e] - 1.0
        assert abs(s - score[i]) < 1e-9, (e, s, score[i])
    log.log(f"Class mapping verified: 0=down (score<-tol), 1=flat (|score|<=tol), 2=up (score>tol); "
            f"score = mean(mid[e-9..e])/mid[e]-1 (up = past average above current mid); "
            f"exact ties in train: {int((np.abs(score) <= tol).sum()):,}")


def split_table(ctx: Context) -> pd.DataFrame:
    rows = []
    for name, (_, y) in ctx.split_data.items():
        c = np.bincount(y, minlength=3)
        rows.append({"split": name, "n": int(c.sum()),
                     **{f"{CLASSES[i]}_count": int(c[i]) for i in range(3)},
                     **{f"{CLASSES[i]}_prop": float(c[i] / c.sum()) for i in range(3)}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- order / init
class FixedOrderBatchSampler:
    """Epoch e uses randperm drawn from a generator seeded by (seed, e): identical across conditions."""

    def __init__(self, n: int, batch_size: int, seed: int):
        self.n, self.bs, self.seed, self.epoch = n, batch_size, seed, 1

    def order(self, epoch: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed * 100003 + epoch)
        return torch.randperm(self.n, generator=g)

    def __iter__(self):
        perm = self.order(self.epoch)
        for i in range(0, self.n, self.bs):
            yield perm[i:i + self.bs].tolist()

    def __len__(self):
        return (self.n + self.bs - 1) // self.bs


def batch_order_sha(n: int, bs: int, seed: int, epochs: int) -> str:
    s = FixedOrderBatchSampler(n, bs, seed)
    return sha(*[s.order(e).numpy() for e in range(1, epochs + 1)])


def fresh_model(args, device):
    seed_everything(args.seed)
    model = DeepLOB(levels=args.levels, n_classes=3).to(device)
    init_sha = sha(*[p.detach().cpu().numpy() for p in model.state_dict().values()])
    return model, init_sha


# --------------------------------------------------------------------------- metrics
def full_metrics(y, p) -> dict:
    labels = [0, 1, 2]
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    cm = confusion_matrix(y, p, labels=labels)
    pc = np.bincount(p, minlength=3)
    tc = np.bincount(y, minlength=3)
    out = {"n": int(len(y)),
           "accuracy": float((y == p).mean()),
           "balanced_accuracy": float(balanced_accuracy_score(y, p)),
           "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
           "mcc": float(matthews_corrcoef(y, p)),
           "confusion_matrix_rows_true_cols_pred": cm.tolist()}
    for i, c in enumerate(CLASSES):
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = float(prec[i]), float(rec[i]), float(f1[i])
        out[f"support_{c}"] = int(sup[i])
        out[f"pred_prop_{c}"] = float(pc[i] / len(p))
        out[f"true_prop_{c}"] = float(tc[i] / len(y))
    return out


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    ys, probs, nll = [], [], 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
        logits = logits.float().cpu()
        nll += float(F.cross_entropy(logits, y, reduction="sum"))  # unweighted
        probs.append(torch.softmax(logits, 1).numpy())
        ys.append(y.numpy())
    y_true, pr = np.concatenate(ys), np.concatenate(probs)
    return y_true, pr, nll / len(y_true)


# --------------------------------------------------------------------------- run directory handling
def fingerprint(name: str, ctx: Context, args) -> dict:
    w = compute_class_weights(ctx.train_counts, CONDITIONS[name])
    return {
        "script_version": SCRIPT_VERSION, "condition": name, "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate, "optimizer": "Adam",
        "lr_schedule": "constant", "grad_clip_max_norm": 1.0, "amp": bool(args.amp), "history": args.history,
        "levels": args.levels, "label": "all_past q=10 k=10", "zero_tolerance": args.zero_tolerance,
        "threshold_price_units": 0.0, "class_map": {str(k): v for k, v in CLASS_NAMES.items()},
        "targets_by_name": CONDITIONS[name], "omega": w["omega"], "train_counts": w["counts"],
        "split_sha": ctx.split_sha, "test_sha": ctx.test_sha, "data_sha": ctx.data_sha,
        "label_fn_sha": ctx.label_fn_sha, "checkpoint": "final epoch (no best-epoch selection)",
    }


def run_status(name: str, out_root: Path, fp: dict) -> str:
    """'skip' (complete+matching), 'new'. Raises on complete-but-different. Aside-renames leftovers; never deletes."""
    final = out_root / name
    if final.exists():
        cfg_path = final / "config.json"
        stored = json.loads(cfg_path.read_text("utf-8")).get("fingerprint") if cfg_path.exists() else None
        if (final / "COMPLETE").exists() and stored == json.loads(json.dumps(fp)):
            return "skip"
        raise SystemExit(f"{final} exists with a different or unverified configuration. Nothing was changed. "
                         f"Use another --out-dir or move that folder yourself.")
    running = out_root / f"{name}.running"
    if running.exists():
        aside = out_root / f"{name}.incomplete_{datetime.now():%Y%m%d_%H%M%S}"
        running.rename(aside)
    return "new"


# --------------------------------------------------------------------------- training
def train_condition(name: str, ctx: Context, args, out_root: Path, log: Log, device) -> dict:
    fp = fingerprint(name, ctx, args)
    w = compute_class_weights(ctx.train_counts, CONDITIONS[name])
    run_dir = out_root / f"{name}.running"
    run_dir.mkdir(parents=True)
    amp = bool(args.amp)

    model, init_sha = fresh_model(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    omega = torch.tensor(w["omega"], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=omega, reduction="none")

    n_train = len(ctx.datasets["train"])
    sampler = FixedOrderBatchSampler(n_train, args.batch_size, args.seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(ctx.datasets["train"], batch_sampler=sampler, num_workers=0, pin_memory=pin)
    eval_loaders = {s: DataLoader(ctx.datasets[s], batch_size=args.batch_size * 2, shuffle=False,
                                  num_workers=0, pin_memory=pin) for s in EVAL_SPLITS}
    order_sha = batch_order_sha(n_train, args.batch_size, args.seed, args.epochs)
    steps = len(sampler) * args.epochs

    pd.DataFrame({"class": CLASSES, "label_id": [0, 1, 2], "train_count": w["counts"], "natural_p": w["p"],
                  "target_q": w["q"], "omega": w["omega"], "p_times_omega": w["p_times_omega"]}
                 ).to_csv(run_dir / "class_weights.csv", index=False)
    split_table(ctx).to_csv(run_dir / "split_summary.csv", index=False)
    log.log(f"\n{'=' * 72}\nSTART {name}: targets(up/flat/down)={[round(w['q'][NAME_TO_ID[c]], 4) for c in ('up', 'flat', 'down')]}"
            f" omega(down/flat/up)={np.round(w['omega'], 4).tolist()} steps={steps}")

    curves, t0 = [], time.time()
    for epoch in range(1, args.epochs + 1):
        sampler.epoch = epoch
        model.train()
        wsum = csum = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            logits = logits.float()
            per_example = criterion(logits, y)  # omega_{y_i} * CE_i
            loss = per_example.mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            wsum += float(per_example.detach().sum())
            csum += float(F.cross_entropy(logits.detach(), y, reduction="sum"))
            seen += len(y)
        yv, pv, vloss = predict(model, eval_loaders["val"], device, amp)
        m = full_metrics(yv, pv.argmax(1))
        row = {"epoch": epoch, "train_loss_weighted": wsum / seen, "train_ce_unweighted": csum / seen,
               "val_ce_unweighted": vloss, "val_macro_f1": m["macro_f1"], "val_mcc": m["mcc"],
               "val_accuracy": m["accuracy"], "val_balanced_accuracy": m["balanced_accuracy"],
               **{f"val_recall_{c}": m[f"recall_{c}"] for c in CLASSES}, "elapsed_s": time.time() - t0}
        curves.append(row)
        log.log(f"{name} epoch {epoch}/{args.epochs} train_w={row['train_loss_weighted']:.5f} "
                f"train_ce={row['train_ce_unweighted']:.5f} val_ce={vloss:.5f} val_f1={m['macro_f1']:.4f} "
                f"val_mcc={m['mcc']:.4f} ({row['elapsed_s'] / 60:.1f} min)")
        pd.DataFrame(curves).to_csv(run_dir / "learning_curves.csv", index=False)

    torch.save({"state_dict": model.state_dict(), "epoch": args.epochs, "condition": name, "seed": args.seed,
                "fingerprint": fp, "class_map": CLASS_NAMES}, run_dir / "final_checkpoint.pt")

    results, test_y, test_p = {}, [], []
    for s in EVAL_SPLITS:
        y, pr, loss = predict(model, eval_loaders[s], device, amp)
        results[s] = {**full_metrics(y, pr.argmax(1)), "ce_unweighted": loss}
        if s != "val":
            test_y.append(y); test_p.append(pr)
    y_test, pr_test = np.concatenate(test_y), np.concatenate(test_p)
    pred_test = pr_test.argmax(1)
    if not (y_test == ctx.test_ids["true_label"].to_numpy()).all():
        raise RuntimeError("test label order does not match sample identifiers")
    results["test"] = full_metrics(y_test, pred_test)
    pd.DataFrame(results["test"]["confusion_matrix_rows_true_cols_pred"],
                 index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES]
                 ).to_csv(run_dir / "confusion_matrix_test.csv")
    pred_df = ctx.test_ids.copy()
    pred_df["pred_label"] = pred_test
    for i, c in enumerate(CLASSES):
        pred_df[f"prob_{c}"] = pr_test[:, i]
    pred_df.to_csv(run_dir / "test_predictions.csv", index=False)

    config = {"fingerprint": fp, "weights": w, "split_counts": split_table(ctx).to_dict("records"),
              "init_weights_sha256": init_sha, "batch_order_sha256": order_sha,
              "test_sample_ids_sha256": ctx.test_sha, "optimizer_steps": steps,
              "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
              "runtime_seconds": time.time() - t0, "finished": datetime.now().isoformat(timespec="seconds"),
              "note": "Targets change effective loss contributions, not dataset class counts."}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_curves(curves, run_dir / "learning_curves.png", name)
    (run_dir / "COMPLETE").write_text(datetime.now().isoformat(), encoding="utf-8")
    run_dir.rename(out_root / name)
    t = results["test"]
    log.log(f"DONE {name}: test macro_f1={t['macro_f1']:.4f} mcc={t['mcc']:.4f} bal_acc={t['balanced_accuracy']:.4f} "
            f"pred(d/f/u)={[round(t[f'pred_prop_{c}'], 3) for c in CLASSES]}")
    return results


def plot_curves(curves, path: Path, name: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    df = pd.DataFrame(curves)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(df.epoch, df.train_loss_weighted, marker="o", label="train (weighted)")
    ax[0].plot(df.epoch, df.train_ce_unweighted, marker="o", label="train (unweighted CE)")
    ax[0].plot(df.epoch, df.val_ce_unweighted, marker="o", label="val (unweighted CE)")
    ax[0].set(title=f"{name}: loss", xlabel="epoch"); ax[0].legend(); ax[0].grid(alpha=0.25)
    ax[1].plot(df.epoch, df.val_macro_f1, marker="o", label="val macro-F1")
    ax[1].plot(df.epoch, df.val_mcc, marker="o", label="val MCC")
    ax[1].set(title=f"{name}: validation", xlabel="epoch"); ax[1].legend(); ax[1].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- comparison
def compare(out_root: Path, log: Log):
    runs = {}
    for name in CONDITIONS:
        d = out_root / name
        if (d / "COMPLETE").exists():
            runs[name] = {"metrics": json.loads((d / "metrics.json").read_text("utf-8")),
                          "config": json.loads((d / "config.json").read_text("utf-8"))}
    missing = [n for n in CONDITIONS if n not in runs]
    if missing:
        log.log(f"Comparison skipped; incomplete conditions: {missing}")
        return
    cfgs = [r["config"] for r in runs.values()]
    for key in ("batch_order_sha256", "test_sample_ids_sha256"):
        if len({c[key] for c in cfgs}) != 1:
            raise RuntimeError(f"{key} differs across conditions; runs are not comparable")
    # Init weights may differ only when a run was made on another machine (torch build / CPU RNG); warn, do not fail.
    init_by = {n: r["config"]["init_weights_sha256"][:10] for n, r in runs.items()}
    init_same = len(set(init_by.values())) == 1
    if not init_same:
        log.log(f"WARNING: init weights differ across conditions {init_by}; same seed but different machine/torch build.")
    if len({json.dumps(c["fingerprint"]["split_sha"], sort_keys=True) for c in cfgs}) != 1:
        raise RuntimeError("split sample identifiers differ across conditions")
    log.log("Checks passed: batch order, split and test sample identifiers identical (init weights: see warning if any).")

    keys = ["macro_f1", "mcc", "balanced_accuracy", "accuracy"] + \
           [f"{m}_{c}" for m in ("recall", "precision", "f1", "pred_prop") for c in CLASSES]
    rows = []
    ref = runs[REFERENCE]["metrics"]["test"]
    for name, r in runs.items():
        t = r["metrics"]["test"]
        w = r["config"]["weights"]
        row = {"condition": name,
               **{f"target_{c}": w["q"][NAME_TO_ID[c]] for c in ("up", "flat", "down")},
               **{f"omega_{CLASSES[i]}": w["omega"][i] for i in range(3)},
               "seed": r["config"]["fingerprint"]["seed"], "epochs": r["config"]["fingerprint"]["epochs"],
               "val_ce_unweighted_final": r["metrics"]["val"]["ce_unweighted"]}
        for k in keys:
            row[k] = t[k]
        for k in keys:
            row[f"delta_vs_{REFERENCE}_{k}"] = t[k] - ref[k]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "comparison.csv", index=False)
    plot_comparison(df, out_root / "comparison_plot.png")
    text = interpretation(df, runs)
    if not init_same:
        odd = sorted(n for n, h in init_by.items() if list(init_by.values()).count(h) == 1)
        text += ("\nInit note: condition(s) " + str(odd) + " start from different initial weights (same seed, trained "
                 "on another machine/torch build); batch order, data and labels are identical.\n")
    (out_root / "interpretation.md").write_text(text, encoding="utf-8")
    log.log(f"Wrote {out_root / 'comparison.csv'}, comparison_plot.png, interpretation.md")


def plot_comparison(df: pd.DataFrame, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colors = ["#4b80c8", "#6aa84f", "#d98f3b", "#a64d79", "#7f7f7f"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for a, k, t in ((ax[0], "macro_f1", "Test macro-F1"), (ax[1], "mcc", "Test MCC")):
        a.bar(df.condition, df[k], color=colors)
        a.set(title=t); a.tick_params(axis="x", rotation=30); a.grid(axis="y", alpha=0.25)
        lo = df[k].min(); a.set_ylim(min(0.0, lo - 0.1) if lo < 0.1 else lo - 0.1, df[k].max() + 0.04)
        for i, v in enumerate(df[k]):
            a.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    width = 0.8 / len(df)
    for i, (cond, col) in enumerate(zip(df.condition, colors)):
        vals = [df.loc[df.condition == cond, f"recall_{c}"].iloc[0] for c in CLASSES]
        ax[2].bar(np.arange(3) + (i - (len(df) - 1) / 2) * width, vals, width, label=cond, color=col)
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(CLASSES)
    ax[2].set(title="Test per-class recall", ylim=(0, 1)); ax[2].legend(fontsize=8); ax[2].grid(axis="y", alpha=0.25)
    fig.suptitle("Effective class-balance sensitivity (1 seed per condition; no seed-variance estimate)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def interpretation(df: pd.DataFrame, runs: dict) -> str:
    w = runs[REFERENCE]["config"]["weights"]
    p = dict(zip(CLASSES, w["p"]))
    q = CONDITIONS[REFERENCE]
    approx = all(abs(q[c] - p[c]) <= APPROX_NATURAL_TOL for c in CLASSES)
    nat = ", ".join(f"{c} {100 * p[c]:.2f}%" for c in ("up", "flat", "down"))
    lines = ["# Class-balance sensitivity: preliminary interpretation", "",
             "Historical-pattern classification diagnostic on the all-past label, not future forecasting.", "",
             f"Natural training proportions (n={sum(w['counts']):,}): {nat}.",
             (f"The `moderate` target (0.40/0.20/0.40) is approximately natural: every class is within "
              f"{100 * APPROX_NATURAL_TOL:.0f} percentage points of its measured share."
              if approx else
              f"The `moderate` target (0.40/0.20/0.40) is NOT approximately natural: at least one class differs "
              f"from its measured share by more than {100 * APPROX_NATURAL_TOL:.0f} percentage points, so it is "
              f"only a reference condition."), "",
             "Test results (days 9-10, final-epoch checkpoint; deltas vs `moderate`):", "",
             "| condition | macro-F1 | dF1 | MCC | dMCC | recall down/flat/up | predicted share down/flat/up |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        rec = "/".join(f"{r[f'recall_{c}']:.3f}" for c in CLASSES)
        pp = "/".join(f"{r[f'pred_prop_{c}']:.3f}" for c in CLASSES)
        lines.append(f"| {r.condition} | {r.macro_f1:.4f} | {r[f'delta_vs_{REFERENCE}_macro_f1']:+.4f} | "
                     f"{r.mcc:.4f} | {r[f'delta_vs_{REFERENCE}_mcc']:+.4f} | {rec} | {pp} |")
    lines += ["", "Caveat: each condition was trained once with one seed, so these differences are preliminary "
              "sensitivity evidence only. They do not estimate training-seed uncertainty, and differences of the "
              "size seen between seeds cannot be distinguished from effects of the weighting.",
              "Weights change effective loss contributions only; dataset class counts, validation and test "
              "distributions are unchanged. Validation loss is unweighted cross-entropy."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- checks / dry run
def self_checks(log: Log):
    rng = np.random.default_rng(1)
    for _ in range(20):
        counts = rng.integers(100, 10000, size=3)
        for name, t in CONDITIONS.items():
            w = compute_class_weights(counts, t)
            assert np.allclose(np.array(w["p_times_omega"]), w["q"]), name
            assert abs(sum(w["p_times_omega"]) - 1) < 1e-12
    for t in CONDITIONS.values():
        if t is not None:
            assert t["up"] == t["down"] and abs(sum(t.values()) - 1) < 1e-12
    wn = compute_class_weights(np.array([30, 50, 20]), None)
    assert np.allclose(wn["omega"], 1.0), wn
    try:
        compute_class_weights(np.array([5, 0, 5]), CONDITIONS["balanced"])
    except ValueError:
        pass
    else:
        raise AssertionError("absent class not rejected")
    log.log("Self-checks passed: omega*p == q, targets sum to 1 and up==down, absent class rejected.")


def dry_run(args, out_root: Path, log: Log):
    self_checks(log)
    ctx = build_context(args, log)
    verify_class_mapping(ctx, args, log)
    # Identical split/sample identifiers across conditions: rebuild labels independently per condition.
    for name in CONDITIONS:
        for s, part in ctx.parts.items():
            refs, y = labelled(part, args)
            assert sha(part["global_index"][refs], y) == ctx.split_sha[s], (name, s)
    log.log("Identical sample identifiers/labels across all conditions: OK")
    log.log("\nSplit counts:\n" + split_table(ctx).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    w0 = compute_class_weights(ctx.train_counts, CONDITIONS["balanced"])
    log.log(f"\nTraining counts (down/flat/up) = {w0['counts']}  natural p = {np.round(w0['p'], 5).tolist()}")
    log.log(f"\n{'condition':14s} {'targets up/flat/down':26s} {'omega down/flat/up':36s} p*omega (down/flat/up)")
    for name, t in CONDITIONS.items():
        w = compute_class_weights(ctx.train_counts, t)
        log.log(f"{name:14s} {str([round(w['q'][NAME_TO_ID[c]], 4) for c in ('up', 'flat', 'down')]):26s} "
                f"{str(np.round(w['omega'], 4).tolist()):36s} {np.round(w['p_times_omega'], 4).tolist()}")
    m = all(abs(CONDITIONS['moderate'][c] - p) <= APPROX_NATURAL_TOL for c, p in zip(CLASSES, w0["p"]))
    log.log(f"\n'moderate' approximately natural (within {100 * APPROX_NATURAL_TOL:.0f} pp per class): {m}")
    # Interface check + identical init and batch order across conditions.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    inits = set()
    for _ in CONDITIONS:
        model, init_sha = fresh_model(args, device)
        inits.add(init_sha)
    n_train = len(ctx.datasets["train"])
    orders = {batch_order_sha(n_train, args.batch_size, args.seed, 2) for _ in CONDITIONS}
    assert len(inits) == 1 and len(orders) == 1
    x, y = next(iter(DataLoader(ctx.datasets["train"], batch_size=8)))
    out = model.to(device)(x.to(device))
    assert out.shape == (8, 3), out.shape
    pe = nn.CrossEntropyLoss(weight=torch.ones(3, device=device), reduction="none")(out.float(), y.to(device))
    assert pe.shape == (8,)
    log.log(f"Model interface OK (logits {tuple(out.shape)}, per-example loss {tuple(pe.shape)}); "
            f"identical init and batch order across conditions: OK")
    steps = ((n_train + args.batch_size - 1) // args.batch_size)
    log.log(f"\nBudget: {args.epochs} epochs x {steps} steps = {steps * args.epochs} optimizer steps per condition "
            f"(batch {args.batch_size}, Adam lr {args.learning_rate}, constant); final-epoch checkpoint evaluated.")
    log.log(f"Device: {device} | AMP: {args.amp} | output dir: {out_root}")
    for name in CONDITIONS:
        d = out_root / name
        if d.exists():
            try:
                cfg = json.loads((d / "config.json").read_text("utf-8")).get("fingerprint") if (d / "config.json").exists() else None
                same = (d / "COMPLETE").exists() and cfg == json.loads(json.dumps(fingerprint(name, ctx, args)))
                log.log(f"Existing {name}: " + ("complete and matching -> would be skipped" if same
                                               else "MISMATCH -> run would refuse and change nothing"))
            except Exception as exc:
                log.log(f"Existing {name}: unreadable ({exc})")
        else:
            log.log(f"{name}: no existing run")
    log.log("\nDry run finished. No training was started and nothing was written.")


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", nargs="+", default=["all"], choices=["all", *CONDITIONS])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                   help=f"fixed training budget (default {DEFAULT_EPOCHS}, chosen from validation evidence)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "class_balance_sensitivity")
    p.add_argument("--data-file", type=Path, default=ROOT / "data" / "processed" / "fi2010.npz")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--history", type=int, default=100)
    p.add_argument("--levels", type=int, default=10)
    p.add_argument("--zero-tolerance", type=float, default=1e-12)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--smoke", type=int, default=0, metavar="N",
                   help="debug only: use ~N evenly strided windows per split (use a separate --out-dir)")
    p.add_argument("--dry-run", action="store_true", help="validate setup and print conditions/weights; no training")
    p.add_argument("--compare-only", action="store_true", help="rebuild comparison from completed runs")
    args = p.parse_args()
    args.amp = not args.no_amp
    args.out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    args.data_file = args.data_file if args.data_file.is_absolute() else ROOT / args.data_file
    if args.epochs < 1 or args.history < 20 or args.levels != 10:
        raise SystemExit("invalid epochs/history/levels")
    names = list(CONDITIONS) if "all" in args.condition else [c for c in CONDITIONS if c in args.condition]

    if args.dry_run:
        log = Log(None)
        dry_run(args, args.out_dir, log)
        cmd = (f"python run_class_balance_sensitivity.py --condition all --seed {args.seed} "
               f"--epochs {args.epochs} --out-dir {args.out_dir.relative_to(ROOT) if args.out_dir.is_relative_to(ROOT) else args.out_dir}")
        print(f"\nStart command:\n  {cmd}")
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = Log(args.out_dir / "run.log")
    try:
        if args.compare_only:
            compare(args.out_dir, log)
            return
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif args.allow_cpu:
            device = torch.device("cpu")
        else:
            raise RuntimeError("CUDA unavailable; refusing to train on CPU (use --allow-cpu deliberately).")
        log.log(f"\n#### {datetime.now():%Y-%m-%d %H:%M:%S} conditions={names} seed={args.seed} "
                f"epochs={args.epochs} device={device} torch={torch.__version__}")
        self_checks(log)
        ctx = build_context(args, log)
        verify_class_mapping(ctx, args, log)
        for name in names:
            fp = fingerprint(name, ctx, args)
            if run_status(name, args.out_dir, fp) == "skip":
                log.log(f"SKIP {name}: completed run with matching configuration exists")
                continue
            train_condition(name, ctx, args, args.out_dir, log, device)
        compare(args.out_dir, log)
    except Exception as exc:
        log.log(f"FAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        log.close()


if __name__ == "__main__":
    main()
