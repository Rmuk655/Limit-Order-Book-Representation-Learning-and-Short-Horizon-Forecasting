"""Bar charts and confusion matrices for each CNN ablation (no training): python scripts/plot_cnn_ablations.py

Reads metrics.json from
  results/cnn_aiganesh/              rows 1-4: default, depth (levels), history (T), horizon (h)
  results/cnn_experiments/e5/        row 5: loss (plain vs class-weighted CE)
  results/cnn_experiments/e6b/       row 6b: input normalisation
  results/cnn_experiments/e7/        row 7: stock transfer (train on one stock)
and writes to results/cnn_figures/ablations/, per ablation:
  <name>_bars.png       macro-F1 and MCC per setting (CNN vs last-move baseline), mean +- std over seeds
  <name>_confusion.png  confusion matrix per setting, row-normalised (recall), summed over test days and seeds
All scores are on the test days 9 and 10 (averaged); the default is h=10, 10 levels, T=100, weighted CE,
z-score fitted on the training days.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "cnn_figures" / "ablations"
SOURCES = {"main": RES / "cnn_aiganesh", "loss": RES / "cnn_experiments" / "e5",
           "norm": RES / "cnn_experiments" / "e6b", "transfer": RES / "cnn_experiments" / "e7"}

CNN, CNN_DEFAULT, BASE = "#86b6ef", "#2a78d6", "#b4b3ad"   # ablated setting, default setting, baseline
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"])
CLASSES = ("Up", "Stationary", "Down")                      # label 0, 1, 2
DEFAULT = dict(horizon=10, levels=10, history=100, weighted_loss=True, norm="train", train_stock=0)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.facecolor": "white"})


# ---------------------------------------------------------------- data
def load_runs():
    rows = []
    for source, folder in SOURCES.items():
        for f in sorted(folder.glob("*/metrics.json")):
            r = json.loads(f.read_text())
            c, t = r["config"], r["test"]
            row = dict(source=source, run=f.parent.name, seed=c["seed"],
                       **{k: c.get(k, v) for k, v in DEFAULT.items()},
                       confusion=np.sum([t[d]["cnn"]["confusion"] for d in t], axis=0))
            for m in ("accuracy", "macro_f1", "mcc"):
                row[m] = np.mean([t[d]["cnn"][m] for d in t])
                row[f"lm_{m}"] = np.mean([t[d]["last_move"][m] for d in t])
            for s in t["day9"]["per_stock"]:
                row[f"own_stock{s}"] = np.mean([t[d]["per_stock"][s]["cnn"]["macro_f1"] for d in t])
            rows.append(row)
    return pd.DataFrame(rows)


def at_default(df, *free):
    """Runs with every factor at its default except those in `free`."""
    m = pd.Series(True, index=df.index)
    for k, v in DEFAULT.items():
        if k not in free:
            m &= df[k] == v
    return df[m]


# ---------------------------------------------------------------- plotting
def finish(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


def bars(groups, title, xlabel, name, note=None, baseline=True):
    """groups: list of (label, runs DataFrame, is_default). Two panels (macro-F1, MCC): CNN bar per setting
    (mean +- std over seeds), with the last-move baseline as a grey bar beside it."""
    fig, axes = plt.subplots(1, 2, figsize=(max(7, 1.6 * len(groups) + 3) * 1.25, 4.2), layout="constrained")
    x = np.arange(len(groups))
    w = 0.38 if baseline else 0.6
    for ax, (m, mname) in zip(axes, [("macro_f1", "Macro-F1"), ("mcc", "MCC")]):
        mean = np.array([g[m].mean() for _, g, _ in groups])
        std = np.array([g[m].std() if len(g) > 1 else 0.0 for _, g, _ in groups])
        colors = [CNN_DEFAULT if d else CNN for _, _, d in groups]
        off = -(w + 0.03) / 2 if baseline else 0
        b = ax.bar(x + off, mean, w, yerr=std, color=colors, capsize=3, edgecolor="white", lw=1,
                   error_kw=dict(ecolor=INK2, lw=1))
        ax.bar_label(b, labels=[f"{v:.3f}" for v in mean], padding=3, fontsize=8.5, color=INK)
        if baseline:
            lm = np.array([g[f"lm_{m}"].mean() for _, g, _ in groups])
            bb = ax.bar(x - off, lm, w, color=BASE, edgecolor="white", lw=1)
            ax.bar_label(bb, labels=[f"{v:.3f}" for v in lm], padding=3, fontsize=8.5, color=INK2)
        ax.set_xticks(x, [f"{lab}\n(n={len(g)})" for lab, g, _ in groups])
        ax.set_ylim(0, 1.0 if m == "macro_f1" else max(0.9, np.nanmax(mean) + 0.1))
        ax.set_title(mname, loc="left")
        ax.set_xlabel(xlabel)
        finish(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CNN_DEFAULT), plt.Rectangle((0, 0), 1, 1, color=CNN)]
    labels = ["CNN, default setting", "CNN, ablated setting"]
    if baseline:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=BASE))
        labels.append("Last-move baseline")
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False, bbox_to_anchor=(1, 1.08))
    fig.suptitle(title, x=0.0, ha="left", y=1.08, fontweight="bold")
    foot = "n = number of seeds; error bars = std over seeds. Test days 9-10."
    fig.text(0.0, -0.06, foot + (" " + note if note else ""), color=INK2, fontsize=8.5)
    save(fig, f"{name}_bars.png")


def confusions(groups, title, name):
    """One row-normalised confusion matrix per setting (counts summed over test days and seeds)."""
    n = len(groups)
    cols = min(n, 5)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.9 * cols + 0.8, 2.9 * rows + 0.6), layout="constrained",
                             squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, (label, g, is_def) in zip(axes.flat, groups):
        cm = np.sum(list(g.confusion), axis=0).astype(float)
        rec = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(rec, cmap=BLUES, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{rec[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if rec[i, j] > 0.55 else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(3), CLASSES, fontsize=8)
        ax.set_yticks(range(3), CLASSES, fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{label}{'  (default)' if is_def else ''}", fontsize=10, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("True class")
    for ax in axes[-1, :]:
        if ax.has_data():
            ax.set_xlabel("Predicted class")
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("Share of the true class (recall)")
    cb.outline.set_visible(False)
    fig.suptitle(title, x=0.0, ha="left", fontweight="bold")
    save(fig, f"{name}_confusion.png")


def ablation(groups, title, xlabel, name, **kw):
    bars(groups, title, xlabel, name, **kw)
    confusions(groups, title + " - confusion matrices", name)


# ---------------------------------------------------------------- the ablations
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    main_ = df[df.source == "main"]
    default = at_default(main_)
    print(f"{len(df)} runs:", df.source.value_counts().to_dict())

    g = [(f"{v}", at_default(main_, "levels").query("levels == @v"), v == 10) for v in (1, 2, 3, 5, 10)]
    ablation(g, "Depth ablation - LOB levels per side (row 2; h = 10, T = 100)", "Price levels per side",
             "levels")

    g = [(f"T = {v}", at_default(main_, "history").query("history == @v"), v == 100) for v in (10, 20, 50, 100)]
    ablation(g, "History ablation - window length T (row 3; h = 10, 10 levels)", "History length (snapshots)",
             "history")

    g = [(f"h = {v}", at_default(main_, "horizon").query("horizon == @v"), v == 10) for v in (10, 20, 30, 50, 100)]
    ablation(g, "Horizon ablation - prediction horizon h (row 4; 10 levels, T = 100)", "Horizon (events)",
             "horizon", note="Labels differ per horizon, so the baseline changes too.")

    g = [("Weighted CE", default, True), ("Plain CE", df[df.source == "loss"], False)]
    ablation(g, "Loss ablation - class-weighted vs. plain cross-entropy (row 5)", "Loss", "loss")

    names = {"train": "Z-score\n(training days)", "train_global": "Global z-score", "none": "Raw DecPre",
             "released_minmax": "Released\nmin-max"}
    norm = df[df.source == "norm"]
    g = [(names["train"], default[default.seed == 0], True)] + \
        [(names[n], norm[norm.norm == n], False) for n in ("train_global", "none", "released_minmax")]
    ablation(g, "Normalisation ablation (row 6b; 1 seed each)", "Input normalisation", "normalisation",
             note="Default shown for seed 0 only, to match the single-seed runs.")

    tr = df[df.source == "transfer"]
    stocks = sorted(int(s) for s in tr.train_stock.unique())
    rows = []
    for s in stocks:   # per run: macro-F1 on its own stock vs. mean over the other four
        for _, r in tr[tr.train_stock == s].iterrows():
            others = np.mean([r[f"own_stock{o}"] for o in stocks if o != s])
            rows.append(dict(train=f"Stock {s}", own=r[f"own_stock{s}"], other=others))
    for _, r in default.iterrows():
        rows.append(dict(train="All 5 (default)", own=np.mean([r[f"own_stock{o}"] for o in stocks]),
                         other=np.nan))
    t = pd.DataFrame(rows)
    order = [f"Stock {s}" for s in stocks] + ["All 5 (default)"]
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    x, w = np.arange(len(order)), 0.38
    for k, (col, lab, color) in enumerate([("own", "Tested on the training stock", CNN_DEFAULT),
                                           ("other", "Tested on the other 4 stocks", CNN)]):
        mean = t.groupby("train")[col].mean().reindex(order)
        std = t.groupby("train")[col].std().reindex(order).fillna(0)
        b = ax.bar(x + (k - 0.5) * (w + 0.03), mean, w, yerr=std, color=color, capsize=3, edgecolor="white",
                   label=lab, error_kw=dict(ecolor=INK2, lw=1))
        ax.bar_label(b, labels=["" if np.isnan(v) else f"{v:.3f}" for v in mean], padding=3, fontsize=8.5)
    ax.axhline(default.lm_macro_f1.mean(), color=INK2, ls="--", lw=1.2)
    ax.text(len(order) - 0.5, default.lm_macro_f1.mean() + 0.015, "Last-move baseline", ha="right",
            color=INK2, fontsize=8.5)
    ax.set_xticks(x, order)
    ax.set_xlabel("Trained on")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1)
    finish(ax)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Stock-transfer ablation - train on one stock (row 7; h = 10, 3 seeds)", loc="left")
    fig.text(0.0, -0.05, "Error bars = std over seeds. 'All 5 (default)' is the row-1 model trained on all "
             "stocks, scored per stock and averaged.", color=INK2, fontsize=8.5)
    save(fig, "transfer_bars.png")
    g = [(f"Train stock {s}", tr[tr.train_stock == s], False) for s in stocks] + [("All 5 stocks", default, True)]
    confusions(g, "Stock-transfer ablation - confusion matrices (all test stocks)", "transfer")


if __name__ == "__main__":
    main()
