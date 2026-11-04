"""Plot saved CNN CSV results without loading data or training models.

Run from the project root:
    python scripts/visualize_cnn_results.py
    python scripts/visualize_cnn_results.py --output-dir results/cnn_figures

Requires pandas, numpy, and matplotlib (already in requirements.txt).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures without opening GUI windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("Accuracy (%)", "Macro F1-score (%)", "MCC", "Directional ROC-AUC")
COLORS = ("#0072B2", "#D55E00")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def metric_axes():
    return plt.subplots(2, 2, figsize=(12, 8), layout="constrained")


def format_axis(ax, metric):
    ax.set_title(metric)
    ax.set_ylabel(metric)
    ax.set_ylim((-1, 1) if metric == "MCC" else (0, 100 if "(%)" in metric else 1))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def plot_stock_metrics(csv_path, output):
    table = pd.read_csv(csv_path)
    stocks = sorted(table["Stock"].unique(), key=lambda s: int(s.split()[-1]))
    losses = list(table["Loss"].unique())
    fig, axes = metric_axes()
    x = np.arange(len(stocks))
    width = 0.8 / len(losses)
    for ax, metric in zip(axes.flat, METRICS):
        for i, loss in enumerate(losses):
            values = table[table["Loss"] == loss].set_index("Stock")[metric].reindex(stocks)
            ax.bar(x + (i - (len(losses) - 1) / 2) * width, values,
                   width, label=loss, color=COLORS[i % len(COLORS)])
        ax.set_xticks(x, stocks)
        format_axis(ax, metric)
        ax.legend()
    fig.suptitle("CNN performance by stock")
    save(fig, output / "metrics_by_stock.png")


def plot_rq1(csv_path, output):
    table = pd.read_csv(csv_path)
    # Average runs within each stock first, then give each stock equal weight.
    by_stock = table.groupby(["Levels", "Lookback", "Stock", "Loss"])[list(METRICS)].mean()
    summary = by_stock.groupby(level=["Levels", "Lookback", "Loss"]).mean().reset_index()
    sweeps = (
        ("Levels", "Lookback", summary["Lookback"].max(), "depth_sweep.png"),
        ("Lookback", "Levels", summary["Levels"].max(), "lookback_sweep.png"),
    )
    for varying, fixed, value, filename in sweeps:
        subset = summary[summary[fixed] == value]
        fig, axes = metric_axes()
        for ax, metric in zip(axes.flat, METRICS):
            for i, (loss, group) in enumerate(subset.groupby("Loss", sort=False)):
                group = group.sort_values(varying)
                ax.plot(group[varying], group[metric], marker="o", label=loss,
                        color=COLORS[i % len(COLORS)])
            ax.set_xlabel(varying)
            ax.set_xticks(sorted(subset[varying].unique()))
            format_axis(ax, metric)
            ax.legend()
        fig.suptitle(f"RQ1: {varying.lower()} sweep ({fixed}={value})\n"
                     "Equal-weight stock averages")
        save(fig, output / filename)


def plot_confusions(folder, output):
    files = sorted(folder.glob("stock*_confusion.csv"))
    if not files:
        return
    stocks = sorted({p.stem.split("_")[0] for p in files},
                    key=lambda s: int(s.removeprefix("stock")))
    losses = [loss for loss in ("standard", "weighted")
              if any(f"_{loss}_" in p.name for p in files)]
    fig, axes = plt.subplots(len(losses), len(stocks), squeeze=False,
                             figsize=(4 * len(stocks), 4 * len(losses)),
                             layout="constrained")
    for row, loss in enumerate(losses):
        for col, stock in enumerate(stocks):
            ax = axes[row, col]
            path = folder / f"{stock}_{loss}_confusion.csv"
            if not path.exists():
                ax.set_visible(False)
                continue
            table = pd.read_csv(path, index_col=0)
            counts = table.to_numpy(dtype=float)
            totals = counts.sum(axis=1, keepdims=True)
            fractions = np.divide(counts, totals, out=np.zeros_like(counts), where=totals != 0)
            ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
            for r, c in np.ndindex(counts.shape):
                ax.text(c, r, f"{counts[r, c]:,.0f}\n{fractions[r, c]:.1%}",
                        ha="center", va="center",
                        color="white" if fractions[r, c] > 0.5 else "black")
            ax.set(xticks=range(len(table.columns)), yticks=range(len(table.index)),
                   xticklabels=[s.removeprefix("Predicted ") for s in table.columns],
                   yticklabels=[s.removeprefix("Actual ") for s in table.index],
                   xlabel="Predicted", ylabel="Actual",
                   title=f"{stock.capitalize()} | {loss.capitalize()} CE")
    fig.suptitle(f"{folder.name}: confusion matrices\nCounts and percentages within each actual class")
    save(fig, output / "confusion_matrices.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-stocks-dir", type=Path, default=ROOT / "cnn_results_all_stocks")
    parser.add_argument("--rq1-dir", type=Path, default=ROOT / "cnn_rq1_results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "cnn_figures")
    args = parser.parse_args()

    metrics = args.all_stocks_dir / "evaluation_metrics_all_stocks.csv"
    if metrics.exists():
        plot_stock_metrics(metrics, args.output_dir / "all_stocks")
    else:
        print(f"Skipping missing file: {metrics}")
    plot_confusions(args.all_stocks_dir, args.output_dir / "all_stocks")

    rq1_metrics = args.rq1_dir / "rq1_metrics.csv"
    if rq1_metrics.exists():
        plot_rq1(rq1_metrics, args.output_dir / "rq1")
    else:
        print(f"Skipping missing file: {rq1_metrics}")
    for folder in sorted(args.rq1_dir.iterdir()) if args.rq1_dir.exists() else []:
        if folder.is_dir():
            plot_confusions(folder, args.output_dir / "rq1" / folder.name)


if __name__ == "__main__":
    main()
