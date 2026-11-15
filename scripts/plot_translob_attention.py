"""TransLOB attention maps from the trained checkpoints (no training): python scripts/plot_translob_attention.py

Reads results/translob/translob_h*_L10_T100_wce_s*/best.pt and runs test windows from day 9 through the model,
recording the masked self-attention weights of the shared transformer block in both of its iterations
(3 heads each). Writes to results/translob_figures/:
  attention_sample.png    one random day-9 window, h = 10, seed 0: query x key map per head and iteration
                          (the view of Wallbridge 2020, Fig. 2)
  attention_mean.png      the same maps averaged over N_WINDOWS day-9 windows (h = 10, seed 0)
  attention_lag.png       attention of the newest snapshot (query t = 100) over how far back each key is, per head,
                          one line per horizon (mean over windows and the 3 seeds)
  attention_lookback.png  mean look-back distance of the newest snapshot, and its attention share on the 10 most
                          recent snapshots, per horizon (heads averaged; mean +- std over seeds) vs. uniform attention
and results/tables/translob_attention_lookback.csv.
One snapshot (row) of FI-2010 = 10 events, so the 100-snapshot window covers about 1000 events.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lobrl.cnn import _on_device, load_checkpoint  # noqa: E402
from lobrl.data import get_fi2010  # noqa: E402

RES = ROOT / "results"
OUT = RES / "translob_figures"
HORIZONS, SEEDS = (10, 20, 30, 50, 100), (0, 1, 2)
N_WINDOWS, SAMPLE_SEED = 2000, 0

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"])
HORIZON_COLORS = {10: "#0d366b", 20: "#1c5cab", 30: "#5598e7", 50: "#86b6ef", 100: "#d6732a"}
HEAD_COLORS = ("#2a78d6", "#d6732a", "#3a9e5f")
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.facecolor": "white"})


@torch.no_grad()
def attention(model, x):
    """Attention weights (iterations, B, heads, T, T) of the shared block, following TransLOB.features exactly."""
    h = model.norm(model.convs(x.squeeze(1).transpose(1, 2)).transpose(1, 2))
    h = torch.cat([h, model.position.expand(len(h), -1, -1)], -1)
    weights = []
    for _ in range(model.iterations):
        blk = model.block
        a, w = blk.attn(h, return_weights=True)
        z = blk.norm1(a + h)
        h = blk.norm2(blk.mlp(z) + z)
        weights.append(w)
    assert torch.allclose(h, model.features(x), atol=1e-5)       # same path as the model's own forward
    return torch.stack(weights)


def windows(h, device):
    data = get_fi2010(h, 10, 100, batch_size=1024)
    x, y, ends, offsets = _on_device(data["day9"].dataset, device)
    pick = torch.as_tensor(np.linspace(0, len(ends) - 1, N_WINDOWS).astype(int), device=device)
    return x[ends[pick][:, None] + offsets].unsqueeze(1), y[ends[pick]]


def finish(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name, foot=None):
    if foot:
        fig.text(0.0, -0.03, foot, color=INK2, fontsize=8.5)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


def maps(w, title, name, foot):
    """w: (iterations, heads, T, T) -> grid of query x key heatmaps."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), layout="constrained")
    for it in range(2):
        for hd in range(3):
            ax = axes[it, hd]
            m = w[it, hd]
            im = ax.imshow(m, cmap=BLUES, norm=PowerNorm(0.4, vmin=0, vmax=np.percentile(m[np.tril_indices(100)],
                                                                                        99.5)))
            ax.set_title(f"Iteration {it + 1}, head {hd + 1}", loc="left", fontsize=10)
            ax.set_xlabel("Key: snapshot attended to")
            if hd == 0:
                ax.set_ylabel("Query: snapshot updated")
            ax.set_xticks([0, 25, 50, 75, 99], ["1", "25", "50", "75", "100"])
            ax.set_yticks([0, 25, 50, 75, 99], ["1", "25", "50", "75", "100"])
            for s in ax.spines.values():
                s.set_visible(False)
            cb = fig.colorbar(im, ax=ax, shrink=0.75)
            cb.outline.set_visible(False)
    fig.suptitle(title, x=0.0, ha="left", fontweight="bold")
    save(fig, name, foot)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lags = np.arange(100)
    profile, rows = {}, []                       # profile[h]: (seeds, iterations, heads, 100) over lag
    for h in HORIZONS:
        x, y = windows(h, device)
        per_seed = []
        for s in SEEDS:
            model, _ = load_checkpoint(RES / "translob" / f"translob_h{h}_L10_T100_wce_s{s}", device)
            w = torch.cat([attention(model, x[i:i + 500]) for i in range(0, len(x), 500)], 1).cpu().numpy()
            if h == 10 and s == 0:
                i = np.random.default_rng(SAMPLE_SEED).integers(len(x))
                cls = ("Up", "Stationary", "Down")[int(y[i])]
                maps(w[:, i], f"TransLOB attention - one test window (h = 10, seed 0, true label: {cls})",
                     "attention_sample.png", "Day-9 window chosen at random. Masked (causal) attention: a snapshot "
                     "only attends to itself and earlier snapshots. Colour on a power scale (gamma 0.4) per panel.")
                maps(w.mean(1), f"TransLOB attention - mean over {N_WINDOWS} test windows (h = 10, seed 0)",
                     "attention_mean.png", "Windows spread evenly over day 9. Colour on a power scale (gamma 0.4) "
                     "per panel. Rows near the top can only attend to few keys, so their weights are larger.")
            last = w[:, :, :, -1, ::-1].mean(1)                   # newest query, keys reordered to lag 0..99
            per_seed.append(last)
            for it in range(2):
                for hd in range(3):
                    rows.append(dict(horizon=h, seed=s, iteration=it + 1, head=hd + 1,
                                     mean_lookback=float((last[it, hd] * lags).sum()),
                                     share_last10=float(last[it, hd, :10].sum())))
        profile[h] = np.stack(per_seed)
        print(f"h={h} done", flush=True)

    # ---- attention of the newest snapshot over lag
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained", sharex=True)
    for it in range(2):
        for hd in range(3):
            ax = axes[it, hd]
            for h in HORIZONS:
                ax.plot(lags, profile[h][:, it, hd].mean(0), color=HORIZON_COLORS[h], lw=1.6, label=f"h = {h}")
            ax.axhline(0.01, color=INK2, ls="--", lw=1)
            ax.set_yscale("log")
            ax.set_title(f"Iteration {it + 1}, head {hd + 1}", loc="left", fontsize=10)
            if hd == 0:
                ax.set_ylabel("Attention weight (log)")
            finish(ax)
    axes[0, 0].text(99, 0.0115, "uniform", ha="right", color=INK2, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.supxlabel("Snapshots back from the newest (1 snapshot = 10 events)", fontsize=10)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, frameon=False)
    fig.suptitle("Where the newest snapshot looks - attention over look-back distance, per head and horizon",
                 x=0.0, ha="left", fontweight="bold")
    fig.text(0.0, -0.08, f"Query = snapshot 100 (the most recent). Mean over {N_WINDOWS} day-9 windows and 3 seeds. "
             "Dashed line = uniform attention (1/100). Heads are matched by index only; different seeds can "
             "learn different roles per head.", color=INK2, fontsize=8.5)
    save(fig, "attention_lag.png")

    # ---- mean look-back per head and horizon
    t = pd.DataFrame(rows)
    t.to_csv(RES / "tables" / "translob_attention_lookback.csv", index=False, float_format="%.4f")
    # head-averaged per seed (head indices are not aligned across seeds), then mean +- std over seeds
    hs = t.groupby(["iteration", "horizon", "seed"])[["mean_lookback", "share_last10"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = np.arange(len(HORIZONS))
    panels = (("mean_lookback", "Mean look-back of the newest snapshot\n(snapshots; 1 snapshot = 10 events)", 49.5,
               "uniform attention"),
              ("share_last10", "Share of attention on the 10 most\nrecent snapshots", 0.10, "uniform attention"))
    for ax, (col, ylabel, ref, reftext) in zip(axes, panels):
        for it, color in ((1, "#86b6ef"), (2, "#0d366b")):
            g = hs[hs.iteration == it].groupby("horizon")[col]
            mean, std = g.mean().reindex(HORIZONS).to_numpy(), g.std().reindex(HORIZONS).to_numpy()
            ax.plot(x, mean, marker="o", color=color, lw=2, label=f"Iteration {it}")
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2, lw=0)
            for xi, v in zip(x, mean):
                ax.annotate(f"{v:.2f}" if col == "share_last10" else f"{v:.0f}", (xi, v), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=8, color=color)
        ax.axhline(ref, color=INK2, ls="--", lw=1)
        ax.text(len(HORIZONS) - 1, ref, reftext, ha="right", va="bottom", color=INK2, fontsize=8)
        ax.set_xticks(x, [f"h = {h}" for h in HORIZONS])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 60 if col == "mean_lookback" else 0.75)
        finish(ax)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("How far back TransLOB looks - attention of the newest snapshot vs. prediction horizon", x=0.0,
                 ha="left", fontweight="bold")
    save(fig, "attention_lookback.png", f"Averaged over the 3 heads and {N_WINDOWS} day-9 windows per seed; line = "
         "mean over 3 seeds, band = +-1 std. Heads are averaged because head indices are not aligned across seeds.")
    summary = t.groupby(["iteration", "horizon"])[["mean_lookback", "share_last10"]].mean().round(3)
    print(summary.to_string())


if __name__ == "__main__":
    main()
