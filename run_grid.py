"""DeepLOB sensitivity grid: depth / history / horizon sweeps x {weighted, plain} loss x 3 seeds = 66 runs.

Settings (11): default (h10 L10 T100); depth L=1,2,3,5; history T=20,50 (T=10 is impossible: the DeepLOB time convs need T>=20); horizon h=20,30,50,100.
Each run calls scripts/train.py with its own output folder results/grid/<tag>/. Finished runs (metrics.json present)
are skipped, so the script can be restarted any time. Failed runs are logged and the queue continues.

Jobs are listed by priority (weighted seed 0 first, plain seed 2 last). --part splits them between machines:
the laptop takes every 5th job, the server the rest.

    python run_grid.py --part server --slots 3 --gpus 0 1      # IITH server
    python run_grid.py --part laptop --slots 1                 # laptop
    python run_grid.py --dry-run                               # print the job list only
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SETTINGS = [  # (horizon, levels, window)
    (10, 10, 100),
    (10, 1, 100), (10, 2, 100), (10, 3, 100), (10, 5, 100),
    (10, 10, 20), (10, 10, 50),
    (20, 10, 100), (30, 10, 100), (50, 10, 100), (100, 10, 100),
]
SEEDS = (0, 1, 2)
LOSSES = (("weighted", True), ("plain", False))


def build_jobs():
    jobs = []
    for seed in SEEDS:
        for loss, weighted in LOSSES:
            for h, L, T in SETTINGS:
                jobs.append({"tag": f"h{h}_L{L}_T{T}_{loss}_s{seed}", "h": h, "L": L, "T": T, "weighted": weighted, "seed": seed})
    return jobs


def done(out_dir, tag):
    return any((out_dir / tag).glob("*/metrics.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("all", "server", "laptop"), default="all")
    ap.add_argument("--slots", type=int, default=1, help="runs in parallel")
    ap.add_argument("--gpus", type=int, nargs="*", default=[], help="CUDA device ids, used round-robin; empty keeps the default")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--norm", default="released", help="released (paper) | train")
    ap.add_argument("--config", default="configs/fi2010_deeplob.yaml")
    ap.add_argument("--out-dir", default="results/grid")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="take jobs from the end of the list (lowest priority first)")
    ap.add_argument("--take", type=int, default=0, help="with --reverse: only the last N jobs of the part")
    ap.add_argument("--exclude", nargs="*", default=[], help="tags to leave alone (running elsewhere)")
    ap.add_argument("--skip-claimed", action="store_true",
                    help="also skip runs that already have a log file (started by another runner, still running or crashed)")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.part == "laptop":
        jobs = [j for i, j in enumerate(jobs) if i % 5 == 4]
    elif args.part == "server":
        jobs = [j for i, j in enumerate(jobs) if i % 5 != 4]
    if args.reverse:
        jobs = jobs[::-1][:args.take or None]
    jobs = [j for j in jobs if j["tag"] not in args.exclude]
    out_dir = ROOT / args.out_dir
    todo = [j for j in jobs if not done(out_dir, j["tag"])]
    if args.skip_claimed:
        todo = [j for j in todo if not (out_dir / "logs" / f"{j['tag']}.log").exists()]
    print(f"{len(jobs)} jobs in part '{args.part}', {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if args.dry_run:
        for j in todo:
            print(j["tag"])
        return
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    prefix = ["nice", "-n", "10"] if os.name == "posix" else []
    running = {}  # slot -> (Popen, tag, start)
    n = 0
    while todo or running:
        for slot in range(args.slots):
            if slot in running and running[slot][0].poll() is not None:
                p, tag, t0 = running.pop(slot)
                print(f"[{time.strftime('%H:%M:%S')}] end   {tag} rc={p.returncode} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if slot not in running and todo:
                j = todo.pop(0)
                e = dict(env)
                if args.gpus:
                    e["CUDA_VISIBLE_DEVICES"] = str(args.gpus[n % len(args.gpus)])
                n += 1
                cmd = prefix + [sys.executable, "scripts/train.py", "--config", args.config, "--set",
                                f"horizon={j['h']}", f"levels={j['L']}", f"window={j['T']}", f"seed={j['seed']}",
                                f"class_weighted_loss={str(j['weighted']).lower()}", f"norm={args.norm}",
                                f"epochs={args.epochs}", f"patience={args.patience}", f"out_dir={args.out_dir}/{j['tag']}"]
                log = open(out_dir / "logs" / f"{j['tag']}.log", "w")
                running[slot] = (subprocess.Popen(cmd, cwd=ROOT, env=e, stdout=log, stderr=subprocess.STDOUT), j["tag"], time.time())
                print(f"[{time.strftime('%H:%M:%S')}] start {j['tag']} (slot {slot})", flush=True)
        time.sleep(10)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
