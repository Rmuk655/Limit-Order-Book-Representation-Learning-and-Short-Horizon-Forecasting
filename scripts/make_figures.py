#!/usr/bin/env python3
"""Draw the DeepLOB grid and leave-one-stock-out figures from the summary CSVs.

    python scripts/make_figures.py        # -> results/figures/grid/*.png, results/figures/loso/*.png
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"
OUT = RES / "figures"
COLORS = {"plain": "tab:blue", "weighted": "tab:orange"}


def read_grid():
    cols = ["h", "L", "T", "loss", "acc", "acc_sd", "f1", "f1_sd", "mcc", "mcc_sd", "n"]
    return pd.read_csv(RES / "grid_summary.csv", skiprows=3, header=None, names=cols)


def sweep(df, x, title, xlabel, fname, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (m, label) in zip(axes, (("f1", "Macro-F1"), ("mcc", "MCC"))):
        for loss, g in df.groupby("loss"):
            g = g.sort_values(x)
            ax.errorbar(g[x], g[m], yerr=g[m + "_sd"], marker="o", capsize=3, color=COLORS[loss], label=loss)
        ax.set(xlabel=xlabel, ylabel=label)
        ax.set_xticks(sorted(df[x].unique()))
        ax.grid(alpha=0.25)
    axes[0].legend(title="loss")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=170)
    plt.close(fig)


def grid_figures():
    out = OUT / "grid"
    out.mkdir(parents=True, exist_ok=True)
    g = read_grid()
    sweep(g[(g.h == 10) & (g["T"] == 100)], "L", "DeepLOB levels sweep (h=10, T=100, mean ± std, 3 seeds)", "LOB levels L", "levels_sweep.png", out)
    sweep(g[(g.h == 10) & (g.L == 10)], "T", "DeepLOB history sweep (h=10, L=10, mean ± std, 3 seeds)", "history length T", "history_sweep.png", out)
    sweep(g[(g.L == 10) & (g["T"] == 100)], "h", "DeepLOB horizon sweep (L=10, mean ± std, 3 seeds)", "horizon h", "horizon_sweep.png", out)


def loso_figures():
    out = OUT / "loso"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["fold", "acc", "acc_sd", "bal", "bal_sd", "f1", "f1_sd", "nll", "nll_sd", "n"]
    d = pd.read_csv(RES / "loso_summary.csv", skiprows=3, header=None, names=cols)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(d["fold"].astype(str), d["f1"], yerr=d["f1_sd"], capsize=3, color="tab:blue")
    ax.set(xlabel="held-out stock", ylabel="macro-F1", title="DeepLOB leave-one-stock-out (3 seeds)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "loso_macro_f1.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    grid_figures()
    loso_figures()
    print("saved", OUT)
