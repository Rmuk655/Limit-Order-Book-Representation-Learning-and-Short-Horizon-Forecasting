"""Plot the CNN sweeps from results/cnn/*/metrics.json (no training): python scripts/visualize_cnn_results.py

Writes results/cnn/summary.csv and results/cnn/sweeps.png: macro-F1 and MCC (mean +- std over seeds, test days
9 and 10 averaged) against depth, history and horizon, for weighted and plain CE, with the last-move baseline.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.cnn import OUT, CNNConfig, summarize  # noqa: E402

DEFAULT = CNNConfig()
SWEEPS = [("levels", "LOB depth (levels)"), ("history", "History length T (rows)"), ("horizon", "Horizon h (events)")]
LOSSES = [(True, "Weighted CE", "#2a78d6"), (False, "Plain CE", "#eb6834")]


def sweep_rows(summary, factor):
    """Rows where every factor except `factor` is at its default."""
    mask = True
    for other, _ in SWEEPS:
        if other != factor:
            mask = mask & (summary[other] == getattr(DEFAULT, other))
    return summary[mask].sort_values(factor)


def main():
    summary = summarize()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharey="row")
    for col, (factor, label) in enumerate(SWEEPS):
        rows = sweep_rows(summary, factor)
        for row, (metric, name) in enumerate([("macro_f1", "Macro F1"), ("mcc", "MCC")]):
            ax = axes[row, col]
            for weighted, loss, color in LOSSES:
                r = rows[rows.weighted_loss == weighted]
                ax.errorbar(r[factor], r[f"{metric}_mean"], yerr=r[f"{metric}_std"].fillna(0), color=color,
                            lw=2, marker="o", ms=6, capsize=3, label=loss)
            base = rows.groupby(factor)[f"last_move_{metric}_mean"].mean()
            ax.plot(base.index, base.values, color="#8a8a85", lw=1.5, ls="--", label="Last-move baseline")
            ax.set_xticks(sorted(rows[factor].unique()))
            ax.grid(axis="y", color="#e5e4df", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 1:
                ax.set_xlabel(label)
            if col == 0:
                ax.set_ylabel(name)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("2D CNN on FI-2010 (test days 9-10, mean ± std over seeds)")
    fig.savefig(OUT / "sweeps.png", dpi=200)
    print(summary.to_string())
    print("Saved", OUT / "summary.csv", "and", OUT / "sweeps.png")


if __name__ == "__main__":
    main()
