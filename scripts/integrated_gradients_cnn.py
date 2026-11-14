"""Integrated Gradients on the trained CNN checkpoints (no training): python scripts/integrated_gradients_cnn.py

Second, gradient-based answer to "which LOB levels and which lags does the trained model use?", as a
cross-check of the permutation occlusion (scripts/occlusion_cnn.py), which can create unrealistic inputs.

For each checkpoint results/cnn_aiganesh/h*_L10_T100_wce_s*/ (10 levels, T = 100) and a fixed random sample of
windows per split (the same windows for every seed of a horizon):
  attribution(x) = (x - x0) * mean over alpha of d logit_c(x0 + alpha (x - x0)) / dx      (Sundararajan et al. 2017)
  baseline x0 = 0 = the training-day mean book (inputs are z-scored on the training days),
  c = the class the model predicts for x, alpha on a `--steps`-point midpoint rule.
Completeness check: sum(attribution) should equal logit_c(x) - logit_c(x0); the relative error is reported.

Importance of a cell = mean over windows of |attribution|, summed over the cell's inputs, as a share of the total
(shares add up to 100% per checkpoint, unlike occlusion drops). Cells = one level (its 4 columns) x one lag block,
same blocks as the occlusion heatmap.

Writes to results/cnn_ig/:
  ig_maps.npz           mean |attribution| per (horizon, seed, split) as a (T, 40) array, lag 0 = last row
  ig_cells.csv          share per (split, horizon, seed, level, lag block); test = days 9 and 10 averaged
  ig_check.csv          completeness error per (horizon, seed, split)
  ig_heatmap_<split>.png   level x lag share heatmap, one panel per horizon
  ig_profiles_<split>.png  share per level, and cumulative share within the last t snapshots
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occlusion_cnn import HEAT_LAGS, LEVELS, T, checkpoints, load_model  # noqa: E402
from lobrl.data import get_fi2010  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "cnn_aiganesh"
OUT = ROOT / "results" / "cnn_ig"


def integrated_gradients(model, x, steps):
    """x: (B, T, F). Returns attributions (B, T, F), target class (B,), and the completeness gap per window."""
    with torch.no_grad():
        target = model(x.unsqueeze(1)).argmax(1)
    base = torch.zeros_like(x)
    grads = torch.zeros_like(x)
    for k in range(steps):
        a = (k + 0.5) / steps
        xi = (base + a * (x - base)).requires_grad_(True)
        out = model(xi.unsqueeze(1)).gather(1, target[:, None]).sum()
        grads += torch.autograd.grad(out, xi)[0]
    attr = (x - base) * grads / steps
    with torch.no_grad():
        fx = model(x.unsqueeze(1)).gather(1, target[:, None])[:, 0]
        f0 = model(base.unsqueeze(1)).gather(1, target[:, None])[:, 0]
    return attr, target, fx - f0


def run_split(model, ds, idx, steps, device, batch):
    x_all = ds.x.to(device)
    ends = torch.as_tensor(ds.ends[idx], device=device)
    offsets = torch.arange(-T + 1, 1, device=device)
    total = torch.zeros(T, 4 * LEVELS, device=device, dtype=torch.float64)
    gaps, sums = [], []
    for i in range(0, len(ends), batch):
        x = x_all[ends[i:i + batch, None] + offsets]
        attr, _, gap = integrated_gradients(model, x, steps)
        total += attr.abs().sum(0).double()
        sums.append(attr.sum((1, 2)).detach().cpu())
        gaps.append(gap.cpu())
    s, g = torch.cat(sums), torch.cat(gaps)
    rel_err = float(((s - g).abs() / g.abs().clamp_min(1e-6)).median())
    return (total / len(ends)).cpu().numpy(), rel_err


def cells(m):
    """(T, 40) mean |attr| -> {(level, lag block): share}."""
    tot = m.sum()
    out = {}
    for lv in range(1, LEVELS + 1):
        for a, b in HEAT_LAGS:
            out[(lv, f"{a}-{b}")] = m[T - 1 - b:T - a, 4 * (lv - 1):4 * lv].sum() / tot
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--windows", type=int, default=8000, help="random windows per split")
    ap.add_argument("--steps", type=int, default=32, help="integration steps")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    ckpts = checkpoints(args.runs)[:args.limit]
    print(f"{len(ckpts)} checkpoints, {args.windows} windows per split, {args.steps} steps, {device}", flush=True)

    maps, rows, checks = {}, [], []
    data_h = None
    for h, seed, d in ckpts:
        if data_h is None or data_h[0] != h:
            data = get_fi2010(h, LEVELS, T, norm="train")
            rng = np.random.default_rng(h)              # same windows for all seeds of this horizon
            idx = {s: np.sort(rng.choice(len(data[s].dataset), min(args.windows, len(data[s].dataset)),
                                         replace=False)) for s in ("val", "day9", "day10")}
            data_h = (h, data, idx)
        model = load_model(d, device)
        for split in ("val", "day9", "day10"):
            start = time.perf_counter()
            m, err = run_split(model, data_h[1][split].dataset, data_h[2][split], args.steps, device, args.batch)
            maps[f"h{h}_s{seed}_{split}"] = m
            checks.append(dict(horizon=h, seed=seed, split=split, completeness_median_rel_err=err))
            print(f"h{h} s{seed} {split}: completeness err {err:.3f}  ({time.perf_counter() - start:.0f}s)",
                  flush=True)
        for split, m in (("val", maps[f"h{h}_s{seed}_val"]),
                         ("test", (maps[f"h{h}_s{seed}_day9"] + maps[f"h{h}_s{seed}_day10"]) / 2)):
            for (lv, lag), v in cells(m).items():
                rows.append(dict(split=split, horizon=h, seed=seed, level=lv, lag=lag, share=v))
        np.savez(args.out / "ig_maps.npz", **maps)
        pd.DataFrame(rows).to_csv(args.out / "ig_cells.csv", index=False, float_format="%.6f")
        pd.DataFrame(checks).to_csv(args.out / "ig_check.csv", index=False, float_format="%.4f")
    plot(args.out)


# ---------------------------------------------------------------- figures
def plot(out=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_occlusion import HEAT_CMAP, H_COLORS, INK, INK2, SPLIT_NAME, finish

    c = pd.read_csv(out / "ig_cells.csv")
    z = np.load(out / "ig_maps.npz")
    lag_names = [f"{a}" if a == b else f"{a}-{b}" for a, b in HEAT_LAGS]
    for split in ("val", "test"):
        d = c[c.split == split]
        hs = sorted(d.horizon.unique())
        mean = d.groupby(["horizon", "level", "lag"]).share.mean()
        # share per snapshot: divide each block by its width so wide lag blocks don't look hotter
        grids = {h: 100 * np.array([[mean[(h, lv, f"{a}-{b}")] / (b - a + 1) for a, b in HEAT_LAGS]
                                    for lv in range(1, 11)])
                 for h in hs}
        vmax = max(g.max() for g in grids.values())
        fig, axes = plt.subplots(1, len(hs), figsize=(4.1 * len(hs), 4.8), layout="constrained", sharey=True)
        for ax, h in zip(np.atleast_1d(axes), hs):
            g = grids[h]
            im = ax.imshow(g, cmap=HEAT_CMAP, vmin=0, vmax=vmax, aspect="auto")
            for i in range(10):
                for j in range(len(HEAT_LAGS)):
                    if g[i, j] >= 0.05:
                        ax.text(j, i, f"{g[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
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
        cb.set_label("Share of total |attribution| per snapshot (%)")
        cb.outline.set_visible(False)
        fig.suptitle(f"Integrated Gradients: attribution per level and lag, per snapshot - "
                     f"{SPLIT_NAME[split]}", x=0.0, ha="left", fontweight="bold")
        fig.text(0.0, -0.04, "Baseline = training-mean book (0 after z-scoring); target = predicted class; "
                 "mean |attribution| over sampled windows, summed over the level's 4 columns, as % of the total, "
                 "divided by the number of snapshots in the lag block. Mean over 3 seeds.",
                 color=INK2, fontsize=8.5)
        fig.savefig(out / f"ig_heatmap_{split}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", out / f"ig_heatmap_{split}.png")

        # per-level share and cumulative share over lags, at full (per-snapshot) resolution
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        for h in hs:
            per = []
            for k in z.files:
                m_ = re.match(rf"h{h}_s(\d+)_(\w+)$", k)
                if m_ and (m_.group(2) == split or (split == "test" and m_.group(2) in ("day9", "day10"))):
                    per.append(z[k] / z[k].sum())
            m = np.mean(per, axis=0)                               # (T, 40), sums to 1
            lv = m.reshape(T, LEVELS, 4).sum((0, 2))
            axes[0].plot(range(1, 11), 100 * lv, marker="o", ms=4, lw=1.8, color=H_COLORS[h], label=f"h = {h}")
            by_lag = m.sum(1)[::-1]                                # index 0 = lag 0
            axes[1].plot(np.arange(1, T + 1), 100 * np.cumsum(by_lag), lw=1.8, color=H_COLORS[h], label=f"h = {h}")
        axes[0].set_xticks(range(1, 11))
        axes[0].set_xlabel("LOB level (1 = best quote)")
        axes[0].set_ylabel("Share of |attribution| (%)")
        axes[0].set_title("Share per level", loc="left")
        axes[1].set_xscale("log")
        axes[1].set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
        axes[1].minorticks_off()
        axes[1].set_xlabel("Last t snapshots (log scale)")
        axes[1].set_ylabel("Cumulative share of |attribution| (%)")
        axes[1].set_title("Share within the last t snapshots", loc="left")
        for ax in axes:
            finish(ax)
        axes[1].legend(frameon=False, loc="lower right")
        fig.suptitle(f"Integrated Gradients profiles - {SPLIT_NAME[split]}", x=0.0, ha="left", fontweight="bold")
        fig.savefig(out / f"ig_profiles_{split}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", out / f"ig_profiles_{split}.png")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot()
    else:
        main()
