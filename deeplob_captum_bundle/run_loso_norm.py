#!/usr/bin/env python3
"""Leave-one-stock-out (LOSO) for DeepLOB on FI-2010, NORMALISED version of run_loso.py (kept unchanged next to this file).

Same protocol as run_loso.py, plus a per-stock z-score of the 40 input features (stock's own train-prefix mean/std). Default --norm stock;
--norm none reproduces run_loso.py. Results go to a separate folder (e.g. ../results/loso_norm_stock) so both versions are kept.

For each held-out stock f in 0..4: train on the other 4 stocks' train prefixes (80%), early-stop on their
validation tails (20%), test on stock f's day 7/8/9 test files. Same protocol as run_q2_fi2010.py (T=100,
horizon index 4 = 100 events, lr 1e-4, batch 64, patience 5 on val loss, 30 epochs max, DeepLOB with raw logits).

    python run_loso_norm.py --data-dir ../data/processed --out-dir ../results/loso_norm_stock --seeds 124 125 126 --slots 4   # all 15 runs
    python run_loso_norm.py --data-dir ... --out-dir ... --fold 2 --seed 124                                      # one run (worker mode)

Finished runs (result.json present) are skipped, so the launcher can be restarted.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def normalise_per_stock(loaders):
    """Z-score each stock's 40 features with the mean/std of that stock's own TRAIN prefix (no label or later-day data used).

    The FI-2010 DecPre files are scaled by fixed constants, so a stock at a different price level stays shifted. This puts every
    stock on the same footing. The statistics come from the held-out stock's own training prefix, never from its test days.
    """
    for name, ld in loaders.items():
        tr = ld["train"].dataset
        mean = tr.x.mean(dim=0, keepdim=True)
        std = tr.x.std(dim=0, keepdim=True).clamp_min(1e-8)
        parts = [tr, ld["val"].dataset, *ld["test"].dataset.datasets]
        for ds in parts:
            ds.x.sub_(mean).div_(std)


def run_one(args):
    import numpy as np
    import torch
    from torch.utils.data import ConcatDataset, DataLoader
    from pairwise_transfer import _train_one_source, evaluate_loader
    from run_q2_fi2010 import DeepLOB, build_loaders, set_seed

    out = Path(args.out_dir) / f"fold{args.fold}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    loaders = build_loaders(Path(args.data_dir), [0, 1, 2, 3, 4], args.T, args.horizon_index, args.batch_size, 0,
                            args.val_fraction, args.seed, out)
    if args.norm == "stock":
        normalise_per_stock(loaders)
    others = [f"stock_{i}" for i in range(5) if i != args.fold]
    pin = torch.cuda.is_available()
    train = DataLoader(ConcatDataset([loaders[s]["train"].dataset for s in others]), batch_size=args.batch_size,
                       shuffle=True, pin_memory=pin, generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(ConcatDataset([loaders[s]["val"].dataset for s in others]), batch_size=args.batch_size, pin_memory=pin)
    test = loaders[f"stock_{args.fold}"]["test"]
    device = torch.device("cuda" if pin else "cpu")
    print(f"fold {args.fold} seed {args.seed}: train={len(train.dataset):,} val={len(val.dataset):,} test={len(test.dataset):,} dev={device}", flush=True)
    t0 = time.time()
    model, best_epoch, best_val = _train_one_source(DeepLOB(3).to(device), train, val, device, args.epochs, args.patience,
                                                    args.lr, 0.0, False, None)
    res = evaluate_loader(model, test, device)
    res.update(held_out_stock=args.fold, seed=args.seed, best_epoch=best_epoch, best_val_loss=best_val, n_train=len(train.dataset),
               minutes=(time.time() - t0) / 60, T=args.T, horizon_index=args.horizon_index, lr=args.lr, batch_size=args.batch_size,
               patience=args.patience, epochs=args.epochs, norm=args.norm)
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)


def launcher(args):
    out_dir = Path(args.out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    todo = [(f, s) for s in args.seeds for f in range(5) if not (out_dir / f"fold{f}_s{s}" / "result.json").exists()]
    print(f"{len(todo)} runs to do", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    prefix = ["nice", "-n", "10"] if os.name == "posix" else []
    running = {}
    while todo or running:
        for slot in range(args.slots):
            if slot in running and running[slot][0].poll() is not None:
                p, tag, t0 = running.pop(slot)
                print(f"[{time.strftime('%H:%M:%S')}] end   {tag} rc={p.returncode} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if slot not in running and todo:
                f, s = todo.pop(0)
                tag = f"fold{f}_s{s}"
                cmd = prefix + [sys.executable, str(HERE / "run_loso_norm.py"), "--data-dir", args.data_dir, "--out-dir", args.out_dir,
                                "--fold", str(f), "--seed", str(s), "--epochs", str(args.epochs), "--patience", str(args.patience), "--norm", args.norm]
                running[slot] = (subprocess.Popen(cmd, env=env, stdout=open(out_dir / "logs" / f"{tag}.log", "w"), stderr=subprocess.STDOUT), tag, time.time())
                print(f"[{time.strftime('%H:%M:%S')}] start {tag} (slot {slot})", flush=True)
        time.sleep(10)
    print("all done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out-dir", default="loso_results")
    ap.add_argument("--fold", type=int, help="worker mode: held-out stock 0..4")
    ap.add_argument("--seed", type=int, default=124)
    ap.add_argument("--seeds", type=int, nargs="+", default=[124, 125, 126])
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--horizon-index", type=int, default=4)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--norm", choices=("none", "stock"), default="stock",
                    help="none: DecPre inputs as before; stock: z-score each stock with its own train-prefix statistics")
    a = ap.parse_args()
    run_one(a) if a.fold is not None else launcher(a)
