"""Figures for scripts/occlusion_cnn.py: python scripts/plot_occlusion.py  (reads results/cnn_occlusion/)

Per split (val = day 8, test = days 9-10 averaged):
  occlusion_<split>.png   2x2: drop in macro-F1 per single level, macro-F1 keeping only the top k levels,
                          drop per 10-snapshot lag block, macro-F1 keeping only the last t snapshots; one line per horizon
  occlusion_groups_<split>.png  drop for ask vs bid side and price vs volume fields, per horizon
Lines = mean over 3 seeds x repeats, band = +-1 std.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "cnn_occlusion"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e5e4df"
H_COLORS = {10: "#0d366b", 20: "#1c5cab", 30: "#3f86dc", 50: "#e07b39", 100: "#b34a1a"}
SPLIT_NAME = {"val": "validation day 8", "test": "test days 9-10"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def finish(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def series(s, h, names, col):
    d = s[(s.horizon == h)].set_index("group").reindex(names)
    return d[f"{col}_mean"].to_numpy(), d[f"{col}_std"].fillna(0).to_numpy()


def band(ax, x, mean, std, color, label):
    ax.plot(x, mean, marker="o", ms=4, lw=1.8, color=color, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0)


def plot_split(s, split, out):
    s = s[s.split == split]
    hs = sorted(s.horizon.unique())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")

    ax = axes[0, 0]
    lv = list(range(1, 11))
    for h in hs:
        band(ax, lv, *(100 * v for v in series(s, h, [f"level_{k}" for k in lv], "drop_macro_f1")),
             H_COLORS[h], f"h = {h}")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(lv)
    ax.set_xlabel("Level permuted (1 = best quote)")
    ax.set_ylabel("Macro-F1 drop (points)")
    ax.set_title("One level permuted", loc="left")

    ax = axes[0, 1]
    ks = [1, 2, 3, 5, 7, 10]
    for h in hs:
        names = [f"levels_top_{k}" for k in ks[:-1]] + ["none"]
        band(ax, ks, *series(s, h, names, "macro_f1"), H_COLORS[h], f"h = {h}")
    ax.set_xticks(ks)
    ax.set_xlabel("Levels kept (deeper levels permuted)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Only the top k levels kept", loc="left")

    ax = axes[1, 0]
    blocks = [f"lag_{a}-{a + 9}" for a in range(0, 100, 10)]
    x = np.arange(len(blocks))
    for h in hs:
        band(ax, x, *(100 * v for v in series(s, h, blocks, "drop_macro_f1")), H_COLORS[h], f"h = {h}")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [b[4:] for b in blocks], rotation=45)
    ax.set_xlabel("Lag block permuted (snapshots before the prediction time)")
    ax.set_ylabel("Macro-F1 drop (points)")
    ax.set_title("One 10-snapshot block permuted", loc="left")

    ax = axes[1, 1]
    ts = [1, 5, 10, 20, 50, 100]
    for h in hs:
        names = [f"history_last_{t}" for t in ts[:-1]] + ["none"]
        band(ax, ts, *series(s, h, names, "macro_f1"), H_COLORS[h], f"h = {h}")
    ax.set_xscale("log")
    ax.set_xticks(ts, [str(t) for t in ts])
    ax.minorticks_off()
    ax.set_xlabel("Last t snapshots kept (older ones permuted, log scale)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Only the last t snapshots kept", loc="left")

    for ax in axes.flat:
        finish(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(hs), frameon=False)
    fig.suptitle(f"Permutation occlusion of the trained CNN (10 levels, T = 100) - {SPLIT_NAME[split]}",
                 x=0.0, ha="left", fontweight="bold")
    fig.text(0.0, -0.06, "Permuted cells are copied from another random window of the same split. "
             "Mean over 3 seeds x repeats; band = +-1 std.", color=INK2, fontsize=8.5)
    fig.savefig(out / f"occlusion_{split}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / f"occlusion_{split}.png")

    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    names = ["side_ask", "side_bid", "field_price", "field_volume"]
    x, w = np.arange(len(names)), 0.8 / len(hs)
    for i, h in enumerate(hs):
        m, sd = series(s, h, names, "drop_macro_f1")
        ax.bar(x + (i - (len(hs) - 1) / 2) * w, 100 * m, w, yerr=100 * sd, color=H_COLORS[h], label=f"h = {h}",
               capsize=2, error_kw=dict(ecolor=INK2, lw=0.8))
    ax.set_xticks(x, ["Ask side", "Bid side", "Prices", "Volumes"])
    ax.set_ylabel("Macro-F1 drop (points)")
    ax.set_title(f"Side and field occlusion (all levels, all lags) - {SPLIT_NAME[split]}", loc="left")
    ax.legend(frameon=False, ncol=len(hs))
    finish(ax)
    fig.savefig(out / f"occlusion_groups_{split}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / f"occlusion_groups_{split}.png")


def plot_all(out=OUT):
    s = pd.read_csv(out / "occlusion_summary.csv")
    for split in ("val", "test"):
        if (s.split == split).any():
            plot_split(s, split, out)


# ---------------------------------------------------------------- level x lag heatmap (occlusion_cnn.py --heatmap)
OUT_HEAT = ROOT / "results" / "cnn_occlusion_heatmap"
HEAT_LAGS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 14), (15, 19), (20, 29), (30, 49), (50, 99))
HEAT_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "heat", ["#ffffff", "#fde7d4", "#f4a36b", "#d4562a", "#8c2a0e"])


def plot_heatmap(out=OUT_HEAT):
    """occlusion_heatmap_<split>.png: one panel per horizon, rows = level (1 = best quote, top), columns = lag
    block (newest left), colour = macro-F1 drop when that one level x lag cell is permuted. Shared colour scale."""
    s = pd.read_csv(out / "occlusion_summary.csv")
    lag_names = [f"{a}" if a == b else f"{a}-{b}" for a, b in HEAT_LAGS]
    for split in ("val", "test"):
        d = s[s.split == split]
        if d.empty:
            continue
        hs = sorted(d.horizon.unique())
        grids = {}
        for h in hs:
            dh = d[d.horizon == h].set_index("group")
            grids[h] = 100 * np.array([[dh.loc[f"cell_L{lv}_lag{a}-{b}", "drop_macro_f1_mean"] for a, b in HEAT_LAGS]
                                       for lv in range(1, 11)])
        vmax = max(g.max() for g in grids.values())
        fig, axes = plt.subplots(1, len(hs), figsize=(4.1 * len(hs), 4.8), layout="constrained", sharey=True)
        for ax, h in zip(np.atleast_1d(axes), hs):
            g = grids[h]
            im = ax.imshow(np.clip(g, 0, None), cmap=HEAT_CMAP, vmin=0, vmax=vmax, aspect="auto")
            for i in range(g.shape[0]):
                for j in range(g.shape[1]):
                    if abs(g[i, j]) >= 0.05:
                        ax.text(j, i, f"{g[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                                color="white" if g[i, j] > 0.55 * vmax else INK)
            ax.set_xticks(range(len(lag_names)), lag_names, rotation=60, fontsize=8)
            ax.set_yticks(range(10), [str(lv) for lv in range(1, 11)])
            ax.set_title(f"h = {h}", loc="left")
            ax.set_xlabel("Lag (snapshots before prediction)")
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
        np.atleast_1d(axes)[0].set_ylabel("LOB level (1 = best quote)")
        cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
        cb.set_label("Macro-F1 drop (points)")
        cb.outline.set_visible(False)
        fig.suptitle(f"Where the trained CNN looks: macro-F1 drop when one level x lag cell is permuted - "
                     f"{SPLIT_NAME[split]}", x=0.0, ha="left", fontweight="bold")
        fig.text(0.0, -0.04, "Each cell: the 4 columns (ask/bid price and volume) of one level over one lag block, "
                 "copied from another random window. Mean over 3 seeds x repeats; values < 0.05 not printed. "
                 "Drops are marginal (cells removed together cost more than their sum).", color=INK2, fontsize=8.5)
        fig.savefig(out / f"occlusion_heatmap_{split}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", out / f"occlusion_heatmap_{split}.png")


if __name__ == "__main__":
    import sys
    if "--heatmap" in sys.argv:
        plot_heatmap()
    else:
        plot_all()
