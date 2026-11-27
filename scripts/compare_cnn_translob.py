"""CNN vs. TransLOB across prediction horizons (no training): python scripts/compare_cnn_translob.py

Both models went through the same pipeline (lobrl.cnn.run): days 1-7 train, day 8 validation, days 9-10 test,
10 levels, T = 100, class-weighted CE, z-score fitted on the training days, 3 seeds per horizon.
Reads
  results/cnn_aiganesh/h*_L10_T100_wce_s*/metrics.json      CNN (row 4 horizon sweep)
  results/translob/translob_h*_L10_T100_wce_s*/metrics.json  TransLOB (scripts/train_translob.py)
  results/tables/baselines.json                             logistic regression on OFI features (scripts/baselines.py)
Writes
  results/tables/cnn_vs_translob.csv   one row per (horizon, model): mean and std over seeds of every metric
  results/tables/cnn_vs_translob.md    report-ready tables (macro-F1 / MCC / accuracy / ROC-AUC, cost)
  results/cnn_figures/translob/
    horizon_lines.png    4 metrics vs. horizon: CNN, TransLOB, last-move and logistic-OFI baselines
    horizon_bars.png     macro-F1 and MCC per horizon, all four predictors side by side
    confusion.png        row-normalised confusion matrices, CNN (top) vs. TransLOB (bottom), per horizon
    training_curves.png  validation macro-F1 per epoch, one line per seed, per horizon
Scores are averaged over test days 9 and 10 per run, then mean +- std over seeds.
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
SOURCES = {"CNN": RES / "cnn_aiganesh", "TransLOB": RES / "translob"}
BASELINES = RES / "tables" / "baselines.json"
TABLES = RES / "tables"
OUT = RES / "cnn_figures" / "translob"

HORIZONS = (10, 20, 30, 50, 100)
TEST_DAYS = ("day9", "day10")
MODEL_METRICS = ("accuracy", "macro_f1", "mcc", "roc_auc_ovr", "directional_auc")
BASE_METRICS = ("accuracy", "macro_f1", "mcc")
CLASSES = ("Up", "Stationary", "Down")

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e5e4df"
COLORS = {"CNN": "#2a78d6", "TransLOB": "#d6732a", "Last-move": "#8c8b86", "Logistic (OFI)": "#b4b3ad"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"])
NAMES = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "mcc": "MCC", "roc_auc_ovr": "ROC-AUC (one-vs-rest)",
         "directional_auc": "Directional AUC"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.facecolor": "white"})


# ---------------------------------------------------------------- data
def load_runs():
    """One row per (model, horizon, seed) at 10 levels, T = 100, default loss / norm / all stocks."""
    rows = []
    for model, folder in SOURCES.items():
        for f in sorted(folder.glob("*/metrics.json")):
            r = json.loads(f.read_text())
            c, t = r["config"], r["test"]
            if (c["levels"], c["history"], c["weighted_loss"], c.get("norm", "train"), c.get("train_stock", 0)) \
                    != (10, 100, True, "train", 0):
                continue
            row = dict(model=model, horizon=c["horizon"], seed=c["seed"], parameters=r["parameters"],
                       latency_ms=r["latency_ms"], best_epoch=r["best_epoch"],
                       epochs_run=len(r["history"]),
                       sec_per_epoch=np.mean([e["seconds"] for e in r["history"]]),
                       curve=[e["val_macro_f1"] for e in r["history"]],
                       confusion=np.sum([t[d]["cnn"]["confusion"] for d in TEST_DAYS], axis=0))
            for m in MODEL_METRICS:
                row[m] = np.mean([t[d]["cnn"][m] for d in TEST_DAYS])
            rows.append(row)
    runs = pd.DataFrame(rows)
    counts = runs.groupby(["model", "horizon"]).size().unstack()
    assert (counts == 3).all().all(), f"expected 3 seeds per model and horizon, got\n{counts}"
    return runs


def load_baselines():
    b = json.loads(BASELINES.read_text())
    rows = []
    for h in HORIZONS:
        for key, name in (("last_move", "Last-move"), ("logreg_ofi", "Logistic (OFI)")):
            rows.append(dict(model=name, horizon=h, seeds=1,
                             **{f"{m}_mean": np.mean([b[f"h{h}/{key}/{d}"][m] for d in TEST_DAYS])
                                for m in BASE_METRICS}))
    return pd.DataFrame(rows)


def summarize(runs, base):
    num = list(MODEL_METRICS) + ["parameters", "latency_ms", "best_epoch", "epochs_run", "sec_per_epoch"]
    g = runs.groupby(["model", "horizon"])
    s = g[num].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    s.insert(2, "seeds", g.size().to_numpy())
    out = pd.concat([s, base], ignore_index=True)
    order = {m: i for i, m in enumerate(COLORS)}
    return out.sort_values(["horizon", "model"], key=lambda c: c.map(order) if c.name == "model" else c) \
        .reset_index(drop=True)


# ---------------------------------------------------------------- tables
def write_tables(s):
    TABLES.mkdir(parents=True, exist_ok=True)
    s.to_csv(TABLES / "cnn_vs_translob.csv", index=False, float_format="%.4f")

    def cell(r, m):
        mean, std = r.get(f"{m}_mean"), r.get(f"{m}_std")
        if pd.isna(mean):
            return "-"
        return f"{mean:.3f} ± {std:.3f}" if pd.notna(std) else f"{mean:.3f}"

    lines = ["# CNN vs. TransLOB across horizons", "",
             "Test days 9-10 averaged per run; mean ± std over 3 seeds (baselines are deterministic). "
             "10 levels, T = 100, class-weighted CE, z-score on training days. "
             "Best predictor per horizon in **bold**.", ""]
    for m in ("macro_f1", "mcc", "accuracy", "roc_auc_ovr", "directional_auc"):
        models = list(COLORS) if m in BASE_METRICS else ["CNN", "TransLOB"]
        cols = models + ["TransLOB − CNN"]
        lines += [f"## {NAMES[m]}", "", "| h | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for h in HORIZONS:
            d = s[s.horizon == h].set_index("model")
            best = d.loc[models, f"{m}_mean"].idxmax()
            cells = [(f"**{cell(d.loc[x], m)}**" if x == best else cell(d.loc[x], m)) for x in models]
            cells.append(f"{d.loc['TransLOB', f'{m}_mean'] - d.loc['CNN', f'{m}_mean']:+.3f}")
            lines.append(f"| {h} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Cost (mean over all 15 runs per model)", "",
              "| Model | Parameters | Latency / window (ms) | Best epoch | Seconds / epoch |", "|---|---|---|---|---|"]
    for model in SOURCES:
        d = s[s.model == model]
        lines.append(f"| {model} | {d.parameters_mean.mean():,.0f} | {d.latency_ms_mean.mean():.2f} | "
                     f"{d.best_epoch_mean.mean():.0f} | {d.sec_per_epoch_mean.mean():.0f} |")
    lines += ["", "Latency and seconds/epoch were measured on different GPU jobs, so they are indicative only."]
    (TABLES / "cnn_vs_translob.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", (TABLES / "cnn_vs_translob.csv").relative_to(ROOT), "and .md")


# ---------------------------------------------------------------- figures
def finish(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name, foot=None):
    if foot:
        fig.text(0.0, -0.03, foot, color=INK2, fontsize=8.5)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


def horizon_lines(s):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    x = np.arange(len(HORIZONS))
    for ax, m in zip(axes.flat, ("macro_f1", "mcc", "accuracy", "roc_auc_ovr")):
        for model, color in COLORS.items():
            d = s[s.model == model].set_index("horizon").reindex(HORIZONS)
            if d[f"{m}_mean"].isna().all():
                continue
            mean = d[f"{m}_mean"].to_numpy()
            if model in SOURCES:
                std = d[f"{m}_std"].to_numpy()
                ax.plot(x, mean, marker="o", color=color, lw=2, ms=6, label=model)
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, lw=0)
            else:
                ax.plot(x, mean, ls="--", marker=".", color=color, lw=1.5, label=f"{model} baseline")
        ax.set_xticks(x, [str(h) for h in HORIZONS])
        ax.set_xlabel("Prediction horizon h (events)")
        ax.set_title(NAMES[m], loc="left")
        finish(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
    fig.suptitle("CNN vs. TransLOB - test metrics vs. prediction horizon (10 levels, T = 100)", x=0.0, ha="left",
                 fontweight="bold")
    fig.text(0.0, -0.06, "Mean over 3 seeds, band = +-1 std. Test days 9-10. Baselines have no ROC-AUC "
             "(hard labels only). Horizons are evenly spaced on the x-axis.", color=INK2, fontsize=8.5)
    save(fig, "horizon_lines.png")


def horizon_bars(s):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained")
    x = np.arange(len(HORIZONS))
    models = list(COLORS)
    w = 0.8 / len(models)
    for ax, m in zip(axes, ("macro_f1", "mcc")):
        for k, model in enumerate(models):
            d = s[s.model == model].set_index("horizon").reindex(HORIZONS)
            mean = d[f"{m}_mean"].to_numpy()
            std = d[f"{m}_std"].fillna(0).to_numpy() if f"{m}_std" in d else np.zeros(len(x))
            b = ax.bar(x + (k - (len(models) - 1) / 2) * w, mean, w * 0.95, yerr=std, color=COLORS[model],
                       label=model, capsize=2, error_kw=dict(ecolor=INK2, lw=0.8))
            ax.bar_label(b, labels=[f"{v:.2f}" for v in mean], padding=2, fontsize=7, color=INK2, rotation=90)
        ax.set_xticks(x, [f"h = {h}" for h in HORIZONS])
        ax.set_ylim(0, 1.0 if m == "macro_f1" else 0.85)
        ax.set_title(NAMES[m], loc="left")
        finish(ax, "y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=4, frameon=False)
    fig.suptitle("CNN vs. TransLOB vs. baselines per horizon", x=0.0, ha="left", fontweight="bold")
    save(fig, "horizon_bars.png", "Error bars = std over 3 seeds (models only). Test days 9-10.")


def confusion(runs):
    fig, axes = plt.subplots(2, len(HORIZONS), figsize=(2.9 * len(HORIZONS) + 0.8, 6.4), layout="constrained")
    for i, model in enumerate(SOURCES):
        for j, h in enumerate(HORIZONS):
            ax = axes[i, j]
            cm = np.sum(list(runs[(runs.model == model) & (runs.horizon == h)].confusion), axis=0).astype(float)
            rec = cm / cm.sum(1, keepdims=True)
            im = ax.imshow(rec, cmap=BLUES, vmin=0, vmax=1)
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, f"{rec[a, b]:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if rec[a, b] > 0.55 else INK, fontweight="bold" if a == b else "normal")
            ax.set_xticks(range(3), CLASSES, fontsize=8)
            ax.set_yticks(range(3), CLASSES if j == 0 else [], fontsize=8)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{model}, h = {h}", fontsize=10, loc="left", color=COLORS[model])
            if j == 0:
                ax.set_ylabel("True class")
            if i == 1:
                ax.set_xlabel("Predicted class")
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("Share of the true class (recall)")
    cb.outline.set_visible(False)
    fig.suptitle("Confusion matrices - CNN (top) vs. TransLOB (bottom), summed over test days and seeds",
                 x=0.0, ha="left", fontweight="bold")
    save(fig, "confusion.png")


def training_curves(runs):
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(3.2 * len(HORIZONS), 3.4), layout="constrained",
                             sharey=True)
    for ax, h in zip(axes, HORIZONS):
        for model in SOURCES:
            d = runs[(runs.model == model) & (runs.horizon == h)]
            for k, (_, r) in enumerate(d.iterrows()):
                ax.plot(np.arange(1, len(r.curve) + 1), r.curve, color=COLORS[model], lw=1, alpha=0.8,
                        label=model if k == 0 else None)
                ax.plot(r.best_epoch, r.curve[r.best_epoch - 1], "o", color=COLORS[model], ms=4)
        ax.set_title(f"h = {h}", loc="left")
        ax.set_xlabel("Epoch")
        finish(ax)
    axes[0].set_ylabel("Validation macro-F1 (day 8)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Training curves - validation macro-F1 per epoch (one line per seed; dot = kept checkpoint)",
                 x=0.0, ha="left", fontweight="bold")
    save(fig, "training_curves.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    s = summarize(runs, load_baselines())
    write_tables(s)
    horizon_lines(s)
    horizon_bars(s)
    confusion(runs)
    training_curves(runs)
    cols = ["model", "horizon", "macro_f1_mean", "macro_f1_std", "mcc_mean", "accuracy_mean", "roc_auc_ovr_mean"]
    print(s[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
