"""Figures for the final report that the RQ analysis scripts do not make, plus copies of the RQ figures.

    python analysis/report_extra_figures.py          # run from the repository root

Writes to docs/course/final_report/assets/:
  rq2_lobster.png       FI-2010 -> LOBSTER transfer variants (results/tables/seed_aggregate/lobster_transfer.csv)
  rq3_grid_loss.png     DeepLOB depth / history / horizon grid, class-weighted vs plain CE
                        (results/tables/grid_summary.csv)
  rq*_*.png             the figures of final_results/rq{1,2,3}_results, downscaled to at most 2000 px wide
Nothing is retrained; every number is read from the files above.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "course" / "final_report" / "assets"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DARK, LIGHT = "#184f95", "#86b6ef"

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)


def lobster():
    d = pd.read_csv(ROOT / "results" / "tables" / "seed_aggregate" / "lobster_transfer.csv")
    series = [  # (label, experiment, input scaling, label protocol, model, colour, marker, linestyle)
        ("Zero-shot DeepLOB, raw inputs", "zero_shot", "raw_unadjusted", "forward", "DeepLOB_zero_shot",
         "#e87ba4", "v", "-"),
        ("Zero-shot DeepLOB, inputs matched to FI-2010", "zero_shot", "source_marginal_matched", "forward",
         "DeepLOB_zero_shot", "#eda100", "^", "-"),
        ("Frozen encoder + MLP probe (matched)", "frozen_encoder_mlp_probe", "source_marginal_matched", "forward",
         "frozen_DeepLOB_plus_MLP_head", "#2a78d6", "o", "-"),
        ("Last-move rule", "zero_shot", "source_marginal_matched", "forward", "last_move_baseline",
         "#8a8984", "s", "--"),
        ("Zero-shot DeepLOB (matched), all-past diagnostic label", "zero_shot", "source_marginal_matched",
         "past_diagnostic", "DeepLOB_zero_shot", "#1baf7a", "D", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, (metric, title) in zip(axes, (("macro_f1", "Macro-F1"), ("mcc", "MCC"))):
        for label, exp, scal, proto, model, colour, marker, ls in series:
            s = d[(d.experiment == exp) & (d.input_scaling == scal) & (d.label_protocol == proto)
                  & (d.model == model)].sort_values("horizon")
            ax.errorbar(s.horizon, s[f"{metric}_mean_mean"], yerr=s[f"{metric}_mean_std"], color=colour,
                        marker=marker, linestyle=ls, linewidth=2, markersize=6, capsize=3, label=label, zorder=3)
        ax.set_xticks([10, 20, 50])
        ax.set_xlabel("Horizon h (events)")
        ax.set_title(title, loc="left", fontweight="bold")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.8)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(OUT / "rq2_lobster.png", dpi=220)
    plt.close(fig)


def grid_loss():
    g = pd.read_csv(ROOT / "results" / "tables" / "grid_summary.csv")
    for k in ("macro_f1", "accuracy"):
        parts = g[k].str.split("±", expand=True).astype(float)
        g[f"{k}_m"], g[f"{k}_s"] = parts[0], parts[1]
    panels = [("levels", "Depth L (h = 10, T = 100)", dict(horizon=10, window=100)),
              ("window", "History T (h = 10, L = 10)", dict(horizon=10, levels=10)),
              ("horizon", "Horizon h (L = 10, T = 100)", dict(levels=10, window=100))]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey="row")
    for c, (axis, xlabel, fixed) in enumerate(panels):
        sub = g
        for k, v in fixed.items():
            sub = sub[sub[k] == v]
        for r, (metric, name) in enumerate((("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"))):
            ax = axes[r, c]
            for loss, colour, marker, label in (("weighted", DARK, "o", "class-weighted CE (default)"),
                                                ("plain", LIGHT, "s", "plain CE")):
                s = sub[sub.loss == loss].sort_values(axis)
                ax.errorbar(s[axis], s[f"{metric}_m"], yerr=s[f"{metric}_s"], color=colour, marker=marker,
                            linewidth=2, markersize=6, capsize=3, label=label, zorder=3)
            ax.set_xscale("log")
            ax.set_xticks(sorted(sub[axis].unique()), [str(v) for v in sorted(sub[axis].unique())])
            ax.minorticks_off()
            _style(ax)
            if r == 0:
                ax.set_title(xlabel, loc="left", fontweight="bold", fontsize=10)
            if c == 0:
                ax.set_ylabel(name)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "rq3_grid_loss.png", dpi=220)
    plt.close(fig)


def copy_rq_figures():
    for rq in ("rq1", "rq2", "rq3"):
        for f in sorted((ROOT / "final_results" / f"{rq}_results").glob("fig*.png")):
            im = Image.open(f).convert("RGB")
            if im.width > 2000:
                im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
            name = f"{rq}_{f.stem.split('_', 1)[1]}.png"
            im.save(OUT / name, optimize=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lobster()
    grid_loss()
    copy_rq_figures()
    print("saved to", OUT)
