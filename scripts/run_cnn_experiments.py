"""CNN runs of experiments 5, 6b and 7 (experiment table of the report), one run per call, for SLURM arrays.
Experiment 6a (training-only z-score) is not run: it is the CNN default, so it equals experiment 1.

    python scripts/run_cnn_experiments.py --list                     # numbered run list
    python scripts/run_cnn_experiments.py --index 4                  # run number 4 (= $SLURM_ARRAY_TASK_ID)
    python scripts/run_cnn_experiments.py --exp e7 --index 0         # number within experiment 7 only
    python scripts/run_cnn_experiments.py --summarize                # results/cnn_experiments/<exp>/summary.csv

  e5   class imbalance   plain CE                                               3 seeds    3 runs
  e6b  normalisation     global z-score, raw DecPre, released min-max           1 seed     3 runs
  e7   stock transfer    train + validate on 1 stock, test on all 5             3 seeds   15 runs

Everything else is the CNN default (h=10, L=10, T=100, class-weighted CE, lr 1e-4, 50 epochs, patience 8).
Each run writes results/cnn_experiments/<exp>/<run name>/{best.pt, metrics.json}; best.pt is the checkpoint
with the best day-8 macro-F1, reloadable with lobrl.cnn.load_checkpoint (Integrated Gradients). Finished runs
are skipped, so resubmitting the array only redoes runs that failed.
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.cnn import CNNConfig, OUT, run, summarize  # noqa: E402

RESULTS = OUT.parent / "cnn_experiments"
SEEDS = (0, 1, 2)


def experiments(base: CNNConfig):
    return {
        "e5": [replace(base, weighted_loss=False, seed=s) for s in SEEDS],
        "e6b": [replace(base, norm=n, seed=SEEDS[0]) for n in ("train_global", "none", "released_minmax")],
        "e7": [replace(base, train_stock=k, seed=s) for k in range(1, 6) for s in SEEDS],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["e5", "e6b", "e7"])
    ap.add_argument("--index", type=int, help="run number in the --list order (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--base-norm", default="train", help="normalisation of the default model (e5 and e7)")
    ap.add_argument("--epochs", type=int, default=50)
    a = ap.parse_args()

    exps = experiments(CNNConfig(norm=a.base_norm, epochs=a.epochs))
    runs = [(e, cfg) for e in a.exp for cfg in exps[e]]
    if a.list:
        for i, (e, cfg) in enumerate(runs):
            print(f"{i:3d}  {e:4s}  {cfg.name}")
        print(f"{len(runs)} runs -> sbatch --array=0-{len(runs) - 1}")
    elif a.summarize:
        for e in a.exp:
            if (RESULTS / e).exists():
                print(f"== {e}\n{summarize(RESULTS / e).to_string()}")
    elif a.index is not None:
        e, cfg = runs[a.index]
        print(f"run {a.index}/{len(runs) - 1}: {e} {cfg.name}", flush=True)
        run(cfg, out=RESULTS / e)
    else:
        ap.error("give --index, --list or --summarize")


if __name__ == "__main__":
    main()
