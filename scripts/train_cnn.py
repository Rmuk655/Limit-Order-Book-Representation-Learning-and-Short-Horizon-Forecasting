"""Train and evaluate the 2D CNN (lobrl.cnn) on FI-2010: days 1-7 train, day 8 validation, days 9-10 test.

    python scripts/train_cnn.py                                    # default: h=10, 10 levels, T=100, weighted CE
    python scripts/train_cnn.py --levels 5 --history 50 --horizon 20 --unweighted --seed 1 --lr 1e-4 3e-4
    python scripts/train_cnn.py --sweep                            # full depth/history/horizon grid, 3 seeds
Finished runs (results/cnn/<name>/metrics.json) are skipped, so an interrupted sweep resumes where it stopped.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.cnn import CNNConfig, grid, run, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--levels", type=int, default=10)
    ap.add_argument("--history", type=int, default=100)
    ap.add_argument("--unweighted", action="store_true", help="plain cross-entropy instead of class-weighted")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, nargs="+", default=[1e-4])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds for --sweep")
    a = ap.parse_args()
    base = CNNConfig(lrs=tuple(a.lr), epochs=a.epochs)
    configs = grid(tuple(a.seeds), base) if a.sweep else [CNNConfig(
        a.horizon, a.levels, a.history, not a.unweighted, a.seed, tuple(a.lr), epochs=a.epochs)]
    for i, cfg in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}]", end=" ")
        run(cfg)
    print(summarize().to_string())


if __name__ == "__main__":
    main()
