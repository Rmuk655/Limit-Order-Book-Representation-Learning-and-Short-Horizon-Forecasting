"""Final tuned TransLOB (lobrl.translob_tuned) through the shared FI-2010 pipeline: days 1-7 train, day 8
validation (checkpoint and early stopping on macro-F1), days 9-10 test, training-only z-score, class-weighted CE.

    python scripts/train_translob_tuned.py --list          # numbered runs (5 horizons x 3 seeds = 15)
    python scripts/train_translob_tuned.py --index 3       # one run (for a worker / SLURM array task)
    python scripts/train_translob_tuned.py                 # all runs in order; finished runs are skipped
    python scripts/train_translob_tuned.py --summarize     # results/translob_tuned/summary.csv

The configuration was chosen by short screening runs (scripts/tune_translob.py: 8 epochs, seed 0, h = 10 and 50,
ranked on validation day 8 only; test days were not used for selection). Changes from the paper model
(scripts/train_translob.py), each kept because it raised validation macro-F1 in the screen:
  * training recipe: batch 256 (vs 32), AdamW lr 1e-3 with weight decay 0.01 (vs Adam 1e-4 + L2 on the head),
    1-epoch linear warm-up then per-step cosine decay, gradient clipping at norm 1; ~6x faster per epoch
  * head: [last step, time mean] of the transformer output -> 64 -> 3, instead of flattening all T x d values
    into a 96k-weight layer (the largest single gain)
  * inputs: the 40 LOB columns plus their first differences x_t - x_{t-1}
  * pre-norm transformer blocks with a final LayerNorm (stable at the higher learning rate)
  * wider: 32 conv features, projected to d = 64, 4 attention heads (paper: 14 features, d = 15, 3 heads);
    74k parameters vs the paper's 102k. Width only helped once the pooled head replaced the flatten head.
Screening results: results/tables/translob_tuning.md.
Unchanged from the paper: dilated causal convolutions (kernel 2, dilations 1..16), temporal encoding, causal
multi-head attention, one block applied twice with shared weights, T = 100, 10 levels.
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.cnn import OUT, run, summarize  # noqa: E402
from lobrl.translob_tuned import TunedConfig, build, fit  # noqa: E402

RESULTS = OUT.parent / "translob_tuned"
HORIZONS = (10, 20, 30, 50, 100)
SEEDS = (0, 1, 2)

FINAL = TunedConfig(
    tag="translob_tuned",
    norm_first=True, pool="lastmean", deltas=True,          # architecture changes (see docstring)
    channels=32, d_model=64, heads=4, layers=2, shared=True, dropout=0.0, hidden=64, head_dropout=0.1, l2=0.0,
    lrs=(1e-3,), batch_size=256, warmup_epochs=1.0, weight_decay=0.01, clip=1.0, label_smoothing=0.0,
    epochs=30, patience=8,
)


def configs(epochs, patience):
    return [replace(FINAL, horizon=h, seed=s, epochs=epochs, patience=patience) for s in SEEDS for h in HORIZONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, help="run only this run number")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--epochs", type=int, default=FINAL.epochs)
    ap.add_argument("--patience", type=int, default=FINAL.patience)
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
            run(cfg, RESULTS, build=build, fit=fit)


if __name__ == "__main__":
    main()
