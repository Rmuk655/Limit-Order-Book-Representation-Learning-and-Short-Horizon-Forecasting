"""TransLOB (lobrl.translob, Wallbridge 2020) through the CNN pipeline (lobrl.cnn.run): days 1-7 train, day 8
validation, days 9-10 test, training-only z-score, class-weighted CE, macro-F1/MCC, last-move baseline.

    python scripts/train_translob.py --list              # numbered run list (5 horizons x 3 seeds = 15 runs)
    python scripts/train_translob.py --index 3           # one run (for a worker / SLURM array task)
    python scripts/train_translob.py                     # all runs in order
    python scripts/train_translob.py --summarize         # results/translob/summary.csv

Paper hyperparameters (Table 2): Adam, lr 1e-4, batch 32, 150 epochs. The paper has no validation set and keeps
the last epoch; here the checkpoint with the best day-8 macro-F1 is kept, and training stops after `--patience`
epochs without improvement (the paper notes convergence "significantly earlier" than 150 epochs).
Paper horizons are k = 10, 20, 50, 100; h = 30 is added to match the CNN runs. Finished runs are skipped.
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.cnn import CNNConfig, OUT, run, summarize  # noqa: E402

RESULTS = OUT.parent / "translob"
HORIZONS = (10, 20, 30, 50, 100)
SEEDS = (0, 1, 2)


def configs(epochs, patience):
    base = CNNConfig(model="translob", batch_size=32, lrs=(1e-4,), epochs=epochs, patience=patience)
    return [replace(base, horizon=h, seed=s) for s in SEEDS for h in HORIZONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, help="run only this run number")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    a = ap.parse_args()
    runs = configs(a.epochs, a.patience)
    if a.list:
        for i, c in enumerate(runs):
            print(i, c.name)
        return
    if a.summarize:
        print(summarize(RESULTS).to_string())
        return
    for i, cfg in enumerate(runs):
        if a.index is None or a.index == i:
            print(f"[run {i}/{len(runs) - 1}]", end=" ")
            run(cfg, RESULTS)


if __name__ == "__main__":
    main()
