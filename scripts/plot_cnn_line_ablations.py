"""Line plots of test metrics vs. each CNN ablation factor (no training): python scripts/plot_cnn_line_ablations.py

Reads results/cnn_aiganesh/summary.csv (one row per condition; test days 9 and 10 averaged per run, then
mean +- std over seeds) and writes to results/cnn_figures/line_ablations/:
  levels.png    metrics vs. LOB levels per side              (h = 10, T = 100)
  history.png   metrics vs. lookback T, one line per horizon (only h = 10 has a full T sweep)
  horizon.png   metrics vs. prediction horizon h             (10 levels, T = 100)
Dashed grey lines = last-move baseline (macro-F1 and MCC only; it depends on the labels, so it is
constant across levels/history but changes with the horizon).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "cnn_aiganesh" / "summary.csv"
OUT = ROOT / "results" / "cnn_figures" / "line_ablations"

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BASE = "#8c8b86"
METRICS = [("macro_f1", "Macro-F1", True), ("mcc", "MCC", True), ("accuracy", "Accuracy", False),
           ("roc_auc_ovr", "ROC-AUC (one-vs-rest)", False)]
HORIZON_COLORS = {10: "#0d366b", 20: "#1c5cab", 30: "#5598e7", 50: "#86b6ef", 100: "#c4dcf8"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def finish(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def line(ax, x, df, m, color, label, marker="o"):
    """Mean over seeds with +- std band where more than one seed exists."""
    mean = df[f"{m}_mean"].to_numpy()
    std = df[f"{m}_std"].fillna(0).to_numpy()
    ax.plot(x, mean, marker=marker, color=color, lw=2, ms=6, label=label)
    if (df["seeds"] > 1).any():
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0)


def panels(xlabel, title, foot, name, draw):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (m, mname, has_base) in zip(axes.flat, METRICS):
        draw(ax, m, has_base)
        ax.set_title(mname, loc="left")
        ax.set_xlabel(xlabel)
        finish(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper right", ncol=min(len(labels), 5), frameon=False)
    fig.suptitle(title, x=0.0, ha="left", fontweight="bold")
    fig.text(0.0, -0.02, foot, color=INK2, fontsize=8.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", (OUT / f"{name}.png").relative_to(ROOT))


def main():
    s = pd.read_csv(SUMMARY)
    foot_std = "Points = mean over seeds; shaded band = +-1 std where >1 seed (else single run). Test days 9-10."

    # ---- levels: h = 10, T = 100
    lv = s[(s.horizon == 10) & (s.history == 100)].sort_values("levels")

    def draw_levels(ax, m, has_base):
        line(ax, lv.levels, lv, m, "#2a78d6", "CNN")
        if has_base:
            ax.plot(lv.levels, lv[f"last_move_{m}_mean"], ls="--", color=BASE, lw=1.5, label="Last-move baseline")
        ax.set_xticks(lv.levels)

    panels("LOB levels per side", "Depth ablation - test metrics vs. LOB levels (h = 10, T = 100)",
           foot_std, "levels", draw_levels)

    # ---- history: T sweep, one line per horizon (only h = 10 has more than one T)
    hs = s.copy()
    hs_horizons = sorted(hs.horizon.unique())
    hs_levels = hs[hs.levels == 10]

    def draw_history(ax, m, has_base):
        for h in hs_horizons:
            d = hs_levels[hs_levels.horizon == h].sort_values("history")
            if len(d) < 2:          # horizons run only at T = 100 cannot form a line
                continue
            line(ax, d.history, d, m, HORIZON_COLORS[h], f"h = {h}")
            if has_base and h == 10:
                ax.plot(d.history, d[f"last_move_{m}_mean"], ls="--", color=BASE, lw=1.5, label="Last-move (h = 10)")
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 50, 100], ["10", "20", "50", "100"])
        ax.minorticks_off()

    panels("History length T (snapshots, log scale)", "History ablation - test metrics vs. lookback T (10 levels)",
           "Only h = 10 was run at several lookbacks; other horizons exist only at T = 100 and are not drawn. "
           "Points with 1 seed have no band (T = 10, 20, 50).", "history", draw_history)

    # ---- horizon: T = 100, 10 levels
    hz = s[(s.levels == 10) & (s.history == 100)].sort_values("horizon")

    def draw_horizon(ax, m, has_base):
        line(ax, hz.horizon, hz, m, "#2a78d6", "CNN")
        if has_base:
            ax.plot(hz.horizon, hz[f"last_move_{m}_mean"], ls="--", color=BASE, lw=1.5, label="Last-move baseline")
        ax.set_xticks(hz.horizon)

    panels("Prediction horizon h (events)", "Horizon ablation - test metrics vs. prediction horizon (10 levels, T = 100)",
           "Labels change with h, so the last-move baseline also changes with h.", "horizon", draw_horizon)


if __name__ == "__main__":
    main()
