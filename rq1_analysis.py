"""
Research question 1 from the saved results of OFI + LR, the MLP and the CNN (no training).

RQ1: Which LOB levels and history lengths materially contribute to predictive performance, and how does a
learned representation compare with hand-crafted order-flow imbalance (OFI) features?

Inputs (read only; nothing is retrained):
  <root>/ofi_results/metrics_pooled_*.csv, confusion/, ig/       OFI + LR (deterministic, no seeds)
  <root>/mlp_results/metrics_*.csv, confusion/, ig/              MLP (3 seeds)
  <root>/cnn_results/<run>/metrics.json + predictions.npz, ig/   CNN, scored here from the saved test logits

Same protocol for every model: one model on all five stocks (train days 1-7, selection on day 8), tested on
days 9-10, scored on all stocks together, on each test day and on each stock, on the same windows.
Default setting: depth N = 10, history T = 100, horizon h = 10 events, class-weighted CE, train-only
normalisation (OFI: depth-scaled CKS). Last-move baseline = the class of the last mid-price change.

Metrics (report Section 3.1.3 plus the two AUCs): accuracy, macro precision, macro recall, macro-F1, MCC,
macro one-vs-rest ROC-AUC and directional AUC (actual up vs down, score P(up) - P(down)).

Outputs (in --out, default rq1_results/)
  rq1_answer.md                 the RQ1 answer written from the numbers
  rq1_default.csv               every metric, every model (mean ± std over seeds) + the last-move baseline
  rq1_per_stock.csv, rq1_per_day.csv, rq1_confusion.csv
  rq1_tests.csv                 paired comparisons for every metric (unit = test stock)
  rq1_depth.csv, rq1_history.csv, rq1_sweep_summary.csv, rq1_ig_levels.csv
  fig1_scorecard.png            all metrics x all models at the default setting
  fig2_per_stock.png            macro-F1 and MCC per test stock
  fig3_per_day.png              macro-F1 and MCC on test day 9 vs day 10
  fig4_confusion.png            row-normalised confusion matrices (directional bias)
  fig5_differences.png          paired differences between models, per stock, with the test results
  fig6_depth_sweep.png          every metric vs LOB depth N
  fig7_history_sweep.png        every metric vs history T
  fig8_integrated_gradients.png attribution share per LOB level and per look-back

Usage
  python rq1_analysis.py --root results            # folder holding ofi_results/, mlp_results/, cnn_results/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

# ================================================================ names
ACC, F1, MCC, PREC, REC = "Accuracy (%)", "Macro F1-score (%)", "MCC", "Macro Precision (%)", "Macro Recall (%)"
AUC, DAUC = "ROC-AUC (macro OvR)", "Directional ROC-AUC"
METRICS = [F1, MCC, ACC, PREC, REC, AUC, DAUC]                  # display order
SHORT = {F1: "Macro-F1 (%)", MCC: "MCC", ACC: "Accuracy (%)", PREC: "Macro precision (%)",
         REC: "Macro recall (%)", AUC: "ROC-AUC (OvR)", DAUC: "Directional AUC"}
DIGITS = {F1: 2, ACC: 2, PREC: 2, REC: 2, MCC: 3, AUC: 3, DAUC: 3}
TOLERANCE = {F1: 1.0, MCC: 0.01}                                  # "within this of the best" = enough

STOCKS = ("1", "2", "3", "4", "5")
DAYS = ("9", "10")
DEPTHS = (1, 2, 3, 5, 10)
HISTORIES = (10, 20, 50, 100)
DEFAULT = dict(levels=10, history=100, horizon=10)
MODELS = ("CNN", "MLP", "OFI-cks+obi", "OFI-cks", "OFI-obi")      # learned first, then the OFI variants
SWEEP_MODELS = ("CNN", "MLP", "OFI-cks")                          # OFI depth / history sweeps use CKS
LABELS = {"CNN": "CNN", "MLP": "MLP", "OFI-cks+obi": "CKS+OBI + LR", "OFI-cks": "CKS OFI + LR",
          "OFI-obi": "OBI + LR", "last-move": "Last-move baseline"}
KEYS = ["model", "levels", "history", "horizon", "seed", "breakdown", "stock", "days"]
COMPARISONS = (("CNN", "OFI-cks+obi"), ("CNN", "OFI-cks"), ("CNN", "MLP"), ("MLP", "OFI-cks+obi"),
               ("OFI-cks+obi", "OFI-cks"), ("OFI-cks", "OFI-obi"))

# ================================================================ chart style
# Surfaces and ink; categorical slots 1-5 (validated: lightness, chroma, CVD and normal-vision separation),
# one fixed colour and marker per model in every figure; one-hue blue ramp for heatmaps.
SURFACE, PANEL, INK, INK2, MUTED, GRID = "#fcfcfb", "#f3f2ee", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
COLOURS = {"OFI-cks": "#2a78d6", "MLP": "#eb6834", "CNN": "#1baf7a", "OFI-cks+obi": "#eda100", "OFI-obi": "#e87ba4"}
MARKERS = {"OFI-cks": "o", "MLP": "s", "CNN": "D", "OFI-cks+obi": "^", "OFI-obi": "v"}
SEQ_BLUE = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
            "#2a78d6", "#256abf", "#1c5cab", "#184f95")
DAY_COLOURS = {"9": "#86b6ef", "10": "#184f95"}                   # ordinal: two steps of the blue ramp


# ================================================================ scoring
def score(y, prob):
    """Same definitions as ofi.evaluate / cnn.score_row (classes 0 = up, 1 = stationary, 2 = down)."""
    pred = prob.argmax(1)
    out = {ACC: 100 * accuracy_score(y, pred),
           F1: 100 * f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
           MCC: matthews_corrcoef(y, pred),
           PREC: 100 * precision_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
           REC: 100 * recall_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
           AUC: np.nan, DAUC: np.nan}
    if len(np.unique(y)) == 3:
        out[AUC] = roc_auc_score(y, prob, multi_class="ovr", labels=[0, 1, 2])
        d = y != 1
        out[DAUC] = roc_auc_score(y[d] == 0, prob[d, 0] - prob[d, 2])
    return out


def from_confusion(cm):
    """Accuracy, macro precision / recall / F1 and MCC of a 3 x 3 confusion matrix (rows = actual)."""
    cm = np.asarray(cm, dtype=float)
    diag, actual, predicted, n = np.diag(cm), cm.sum(1), cm.sum(0), cm.sum()
    p = np.divide(diag, predicted, out=np.zeros(3), where=predicted > 0)
    r = np.divide(diag, actual, out=np.zeros(3), where=actual > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(3), where=(p + r) > 0)
    mcc = (diag.sum() * n - actual @ predicted) / np.sqrt((n ** 2 - predicted @ predicted) * (n ** 2 - actual @ actual))
    return {ACC: 100 * diag.sum() / n, PREC: 100 * p.mean(), REC: 100 * r.mean(), F1: 100 * f.mean(), MCC: mcc,
            AUC: np.nan, DAUC: np.nan}


# ================================================================ loading
def _latest(files):
    """Prefer the files of an `--experiment all` invocation, else every file."""
    files = sorted(files)
    return [f for f in files if "_all_" in f.name] or files


def _rows(raw, model):
    return pd.DataFrame({"model": model, "levels": raw["levels"], "history": raw["history"],
                         "horizon": raw["Horizon h"], "seed": raw["seed"], "breakdown": raw["Breakdown"],
                         "stock": raw["Test stocks"].astype(str), "days": raw["Test days"].astype(str),
                         **{m: raw[m] for m in METRICS}})


def load_ofi(root):
    files = _latest((root / "ofi_results").glob("metrics_pooled_*.csv"))
    if not files:
        return pd.DataFrame(columns=KEYS + METRICS)
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw[(raw["Train stocks"].astype(str) == "pooled") & (raw["Loss"] == "Weighted CE")
              & (raw["OFI scaling"] != "raw")]
    raw = raw.assign(levels=raw["Depth N"], history=raw["History L"], seed=0)
    df = pd.concat([_rows(g, f"OFI-{kind}") for kind, g in raw.groupby("OFI type")], ignore_index=True)
    print(f"OFI : {len(files)} file(s) in {root / 'ofi_results'}")
    return df.drop_duplicates(KEYS)


def load_mlp(root):
    files = _latest((root / "mlp_results").glob("metrics_*.csv"))
    if not files:
        return pd.DataFrame(columns=KEYS + METRICS), None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw[(raw["Train stocks"].astype(str) == "pooled") & (raw["Loss"] == "Weighted CE")
              & (raw["Normalisation"] == "train-only")]
    arch = raw["Architecture"].value_counts().index[0]
    raw = raw[raw["Architecture"] == arch]
    raw = raw.assign(levels=raw["Levels N"], history=raw["History L"], seed=raw["Seed"])
    print(f"MLP : {len(files)} file(s) in {root / 'mlp_results'} (architecture {arch})")
    return _rows(raw, "MLP").drop_duplicates(KEYS), arch


def _softmax(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def load_cnn(root):
    """CNN runs on all five stocks with the default loss / normalisation, scored from predictions.npz.
    Also returns the default runs' summed confusion matrix and the last-move baseline (from metrics.json)."""
    rows, cm, base = [], np.zeros((3, 3)), None
    for f in sorted((root / "cnn_results").glob("*/metrics.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        if (c.get("model", "cnn") != "cnn" or c.get("norm", "train") != "train" or c.get("train_stock", 0)
                or c.get("holdout_stock", 0) or not c.get("weighted_loss", True)):
            continue
        if not (f.parent / "predictions.npz").exists():
            print(f"  skipped {f.parent.name}: no predictions.npz")
            continue
        z = np.load(f.parent / "predictions.npz")
        common = dict(model="CNN", levels=c["levels"], history=c["history"], horizon=c["horizon"], seed=c["seed"])
        y = {d: z[f"y_day{d}"] for d in DAYS}
        prob = {d: _softmax(z[f"logits_day{d}"].astype(np.float64)) for d in DAYS}
        stock = {d: z[f"stock_day{d}"].astype(int) for d in DAYS}
        ya, pa, sa = (np.concatenate([v[d] for d in DAYS]) for v in (y, prob, stock))
        rows.append({**common, "breakdown": "overall", "stock": "all", "days": "9-10", **score(ya, pa)})
        rows += [{**common, "breakdown": "day", "stock": "all", "days": d, **score(y[d], prob[d])} for d in DAYS]
        rows += [{**common, "breakdown": "stock", "stock": s, "days": "9-10",
                  **score(ya[sa == int(s)], pa[sa == int(s)])} for s in STOCKS]
        if (c["levels"], c["history"], c["horizon"]) == tuple(DEFAULT.values()):
            cm += confusion_matrix(ya, pa.argmax(1), labels=[0, 1, 2])
            if base is None:
                t = r["test"]
                lm = {d: np.array(t[f"day{d}"]["last_move"]["confusion"]) for d in DAYS}
                base = {"overall": from_confusion(lm["9"] + lm["10"]), "confusion": lm["9"] + lm["10"],
                        "day": {d: from_confusion(lm[d]) for d in DAYS},
                        "stock": {s: {F1: np.mean([100 * t[f"day{d}"]["per_stock"][s]["last_move"]["macro_f1"]
                                                   for d in DAYS]),
                                      MCC: np.mean([t[f"day{d}"]["per_stock"][s]["last_move"]["mcc"] for d in DAYS])}
                                  for s in STOCKS}}
    n_runs = len({(r["levels"], r["history"], r["horizon"], r["seed"]) for r in rows})
    print(f"CNN : {n_runs} run(s) in {root / 'cnn_results'}")
    return pd.DataFrame(rows, columns=KEYS + METRICS), (cm if cm.sum() else None), base


def load_confusions(root, arch, cnn_cm, base):
    """Summed test confusion matrices (rows = actual up / stationary / down) at the default setting."""
    out = {}
    if cnn_cm is not None:
        out["CNN"] = cnn_cm
    folder = root / "mlp_results" / "confusion"
    if arch:
        files = sorted(folder.glob(f"train-pooled_test-all_N10_L100_h10_wce_train-only_{arch}_seed*_confusion.csv"))
        if files:
            out["MLP"] = sum(pd.read_csv(f, index_col=0).to_numpy() for f in files)
    for kind, scaling in (("cks+obi", "depth-scaled"), ("cks", "depth-scaled"), ("obi", "scale-free")):
        f = root / "ofi_results" / "confusion" / f"train-pooled_test-all_{kind}_N10_L100_h10_wce_{scaling}_confusion.csv"
        if f.exists():
            out[f"OFI-{kind}"] = pd.read_csv(f, index_col=0).to_numpy()
    if base is not None:
        out["last-move"] = base["confusion"]
    return out


def load_ig(root):
    """Level shares {model: Series}, cumulative look-back shares {model: Series}, OFI window shares."""
    levels, lags, windows = {}, {}, None
    ofi = sorted((root / "ofi_results" / "ig").glob("cks_N10_L100_h10_wce_*/ig_levels.csv"))
    if ofi:
        t = pd.read_csv(ofi[0])
        levels["OFI-cks"] = t[t["split"] == "test"].set_index("Level")["share"]
        if (ofi[0].parent / "ig_windows.csv").exists():
            t = pd.read_csv(ofi[0].parent / "ig_windows.csv")
            windows = t[t["split"] == "test"].set_index("Window")["share"].sort_index()
    for model, pattern in (("MLP", "mlp_results/ig/N10_L100_h10_wce_train-only_*"),
                           ("CNN", "cnn_results/ig/h10_L10_T100_wce")):
        folders = [f for f in sorted(root.glob(pattern)) if (f / "ig_levels.csv").exists()]
        if not folders:
            continue
        t = pd.read_csv(folders[0] / "ig_levels.csv")
        levels[model] = t[t["split"] == "test"].groupby("level")["share"].mean()
        if (folders[0] / "ig_lags.csv").exists():
            t = pd.read_csv(folders[0] / "ig_lags.csv")
            lags[model] = t[t["split"] == "test"].groupby("lag")["share"].mean().sort_index().cumsum()
    return levels, lags, windows


# ================================================================ analysis
def select(df, **fixed):
    for k, v in fixed.items():
        df = df[df[k] == v]
    return df


def mean_std(df, by):
    g = df.groupby(by)
    out = g[METRICS].mean().add_suffix(" mean")
    out = out.join(g[METRICS].std().add_suffix(" std"))
    out["seeds"] = g["seed"].nunique()
    return out.reset_index()


def fmt(m, s=np.nan, n=1, digits=2):
    if m is None or np.isnan(m):
        return "–"
    return f"{m:.{digits}f}" if n < 2 or np.isnan(s) else f"{m:.{digits}f} ± {s:.{digits}f}"


def default_overall(df):
    t = mean_std(select(df, breakdown="overall", **DEFAULT), ["model"])
    return t.set_index("model").reindex([m for m in MODELS if m in set(t["model"])])


def per_stock(df, model, metric=F1):
    d = select(df, model=model, breakdown="stock", **DEFAULT)
    return d.groupby("stock")[metric].mean().reindex(list(STOCKS))


def per_day(df, model, metric=F1):
    d = select(df, model=model, breakdown="day", **DEFAULT)
    return d.groupby("days")[metric].mean().reindex(list(DAYS))


def overall_by_seed(df, model, metric=F1):
    return select(df, model=model, breakdown="overall", **DEFAULT).set_index("seed")[metric]


def paired_tests(df, present):
    rows = []
    for metric in METRICS:
        for a, b in COMPARISONS:
            if a not in present or b not in present:
                continue
            fa, fb = per_stock(df, a, metric), per_stock(df, b, metric)
            if fa.isna().any() or fb.isna().any():
                continue
            d = fa - fb
            sa, sb = overall_by_seed(df, a, metric), overall_by_seed(df, b, metric)
            rows.append({"Metric": SHORT[metric], "Model A": a, "Model B": b, "A (all stocks)": sa.mean(),
                         "B (all stocks)": sb.mean(), "Gap A-B (all stocks)": sa.mean() - sb.mean(),
                         "Mean per-stock gap": d.mean(), "Min per-stock gap": d.min(), "Max per-stock gap": d.max(),
                         "A wins (of 5 stocks)": int((d > 0).sum()),
                         "Paired t p": stats.ttest_rel(fa, fb).pvalue,
                         "Wilcoxon p": stats.wilcoxon(d).pvalue if (d != 0).any() else np.nan,
                         "Welch t p (seeds)": (stats.ttest_ind(sa, sb, equal_var=False).pvalue
                                               if len(sa) > 1 and len(sb) > 1 else np.nan)})
    return pd.DataFrame(rows)


def sweep(df, axis, values):
    fixed = {k: v for k, v in DEFAULT.items() if k != axis}
    d = select(df, breakdown="overall", **fixed)
    d = d[d["model"].isin(SWEEP_MODELS) & d[axis].isin(values)]
    return mean_std(d, ["model", axis])


def saturation(table, axis, metric):
    rows = []
    tol = TOLERANCE[metric]
    for model in SWEEP_MODELS:
        t = table[table["model"] == model].sort_values(axis)
        if t.empty:
            continue
        f = t.set_index(axis)[f"{metric} mean"]
        rows.append({"metric": SHORT[metric], "model": model, "sweep": axis, "best at": f.idxmax(), "best": f.max(),
                     "first": f.iloc[0], "last": f.iloc[-1], "change first->last": f.iloc[-1] - f.iloc[0],
                     "smallest within tolerance": f[f >= f.max() - tol].index.min(), "tolerance": tol,
                     **{f"step {a}->{b}": f[b] - f[a] for a, b in zip(f.index[:-1], f.index[1:])},
                     "seeds": int(t["seeds"].min())})
    return rows


# ================================================================ figure helpers
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK,
                         "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
                         "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
                         "legend.labelcolor": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE})
    return plt


def _style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _bare(ax):
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def _save(fig, plt, out, name, title, subtitle=""):
    from matplotlib.transforms import offset_copy
    top = fig.transFigure
    fig.text(0.0, 1.0, title, transform=offset_copy(top, fig=fig, y=26 if subtitle else 8, units="points"),
             fontsize=14, fontweight="bold", color=INK, va="bottom", ha="left")
    if subtitle:
        fig.text(0.0, 1.0, subtitle, transform=offset_copy(top, fig=fig, y=8, units="points"),
                 fontsize=10, color=INK2, va="bottom", ha="left")
    fig.savefig(out / name, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  {out / name}")


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    cmap.set_bad(PANEL)
    return cmap


def _heatmap(ax, shade, texts, rows, cols, subtexts=None, row_sep=None):
    """Cells coloured by `shade` (0..1, NaN = neutral panel), labelled with `texts` (and smaller `subtexts`),
    separated by a 2-px surface gap."""
    shade = np.ma.masked_invalid(np.asarray(shade, dtype=float))
    ax.imshow(shade, cmap=_cmap(), vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = shade[i, j]
            dark = v is not np.ma.masked and v > 0.62
            colour = "white" if dark else (INK if v is not np.ma.masked else INK2)
            dy = -0.13 if subtexts is not None and subtexts[i][j] else 0
            ax.text(j, i + dy, texts[i][j], ha="center", va="center", color=colour, fontsize=10.5,
                    fontweight="bold" if v is not np.ma.masked else "normal")
            if subtexts is not None and subtexts[i][j]:
                ax.text(j, i + 0.2, subtexts[i][j], ha="center", va="center", fontsize=8,
                        color="white" if dark else INK2)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.tick_params(which="both", length=0)
    if row_sep is not None:
        ax.axhline(row_sep - 0.5, color=INK2, linewidth=1)
    for side in ax.spines.values():
        side.set_visible(False)


def _scale(values, axis=None):
    v = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(v, axis=axis, keepdims=True), np.nanmax(v, axis=axis, keepdims=True)
    return 0.08 + 0.84 * np.where(hi > lo, (v - lo) / np.where(hi > lo, hi - lo, 1), 0.5)


def _end_labels(ax, items, gap=0.06):
    """Direct labels at the line ends, pushed apart so they never overlap. items: [(x, y, text)]."""
    from matplotlib.transforms import offset_copy
    lo, hi = ax.get_ylim()
    shifted = offset_copy(ax.transData, fig=ax.figure, x=7, y=0, units="points")
    last = None
    for x, y, text in sorted(items, key=lambda i: i[1]):
        y_text = y if last is None else max(y, last + gap * (hi - lo))
        last = y_text
        ax.text(x, y_text, text, transform=shifted, va="center", ha="left", color=INK2, fontsize=9.5)


# ================================================================ figures
def fig_scorecard(table, base, out, plt):
    models = list(table.index)
    rows = [LABELS[m] for m in models] + (["Last-move baseline"] if base else [])
    means = np.array([[table.loc[m, f"{k} mean"] for k in METRICS] for m in models])
    stds = np.array([[table.loc[m, f"{k} std"] for k in METRICS] for m in models])
    seeds = [int(table.loc[m, "seeds"]) for m in models]
    shade = _scale(means, axis=0)
    texts = [[fmt(means[i, j], digits=DIGITS[k]) for j, k in enumerate(METRICS)] for i in range(len(models))]
    sub = [[f"± {stds[i, j]:.{DIGITS[k]}f}" if seeds[i] > 1 and not np.isnan(stds[i, j]) else ""
            for j, k in enumerate(METRICS)] for i in range(len(models))]
    if base:
        shade = np.vstack([shade, np.full(len(METRICS), np.nan)])
        texts.append([fmt(base["overall"][k], digits=DIGITS[k]) for k in METRICS])
        sub.append([""] * len(METRICS))
    fig, ax = plt.subplots(figsize=(13, 0.75 * len(rows) + 1.2), layout="constrained")
    _heatmap(ax, shade, texts, rows, [SHORT[k].replace(" (", "\n(") for k in METRICS], sub,
             row_sep=len(models) if base else None)
    _save(fig, plt, out, "fig1_scorecard.png", "Every metric at the default setting",
          "N = 10 levels, T = 100 snapshots, h = 10 events; test days 9-10, all five stocks. Darker = better "
          "within each column; ± = std over 3 seeds (OFI is deterministic). The baseline has no probabilities, "
          "so no AUC.")


def fig_per_stock(df, present, base, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.62 * (len(present) + 1) + 1.6), layout="constrained")
    for ax, metric in zip(axes, (F1, MCC)):
        values = np.array([per_stock(df, m, metric).to_numpy() for m in present])
        shade = (values - np.nanmin(values)) / (np.nanmax(values) - np.nanmin(values)) * 0.84 + 0.08
        texts = [[fmt(v, digits=DIGITS[metric]) for v in row] for row in values]
        rows = [LABELS[m] for m in present]
        if base:
            shade = np.vstack([shade, np.full(len(STOCKS), np.nan)])
            texts.append([fmt(base["stock"][s][metric], digits=DIGITS[metric]) for s in STOCKS])
            rows.append("Last-move baseline")
        _heatmap(ax, shade, texts, rows, [f"Stock {s}" for s in STOCKS], row_sep=len(present) if base else None)
        ax.set_title(SHORT[metric], pad=28)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    _save(fig, plt, out, "fig2_per_stock.png", "Performance on each test stock",
          "Default setting; one model trained on all five stocks, scored on each stock (days 9-10, mean over "
          "seeds). Darker = better within the panel.")


def fig_per_day(df, present, base, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * (len(present) + 1) + 1.6), layout="constrained")
    rows = list(present) + (["last-move"] if base else [])
    for ax, metric in zip(axes, (F1, MCC)):
        _style(ax, grid="x")
        for i, m in enumerate(rows):
            y = len(rows) - 1 - i
            if m == "last-move":
                v = [base["day"][d][metric] for d in DAYS]
            else:
                v = per_day(df, m, metric).to_list()
            offsets = {"9": 0.14, "10": -0.14}       # day 9 just above, day 10 just below the row
            ax.plot(v, [y + offsets[d] for d in DAYS], color=GRID, linewidth=2, zorder=1)
            for d, x in zip(DAYS, v):
                ax.plot(x, y + offsets[d], "o", markersize=9, color=DAY_COLOURS[d], markeredgecolor=SURFACE,
                        markeredgewidth=1.5, zorder=3, label=f"Test day {d}" if i == 0 else None)
                ax.annotate(fmt(x, digits=DIGITS[metric]), (x, y + offsets[d]), xytext=(9, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.set_yticks(range(len(rows)), [LABELS[m] for m in reversed(rows)])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(SHORT[metric])
        ax.margins(x=0.08)
    axes[0].legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.02, 1, 0.1), borderaxespad=0, handletextpad=0.3)
    axes[0].set_title(SHORT[F1], pad=30)
    axes[1].set_title(SHORT[MCC], pad=30)
    _save(fig, plt, out, "fig3_per_day.png", "Test day 9 vs test day 10",
          "Default setting, all five stocks; mean over seeds. A short bar = the result is stable across days.")


def fig_confusion(conf, out, plt):
    order = [m for m in (*MODELS, "last-move") if m in conf]
    if not order:
        return
    cols = 3
    rows_n = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(13, 3.9 * rows_n), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.15, w_pad=0.15)
    axes = np.atleast_2d(axes)
    names = ["Up", "Stationary", "Down"]
    for ax, m in zip(axes.flat, order):
        cm = np.asarray(conf[m], dtype=float)
        rate = cm / cm.sum(1, keepdims=True)
        texts = [[f"{100 * v:.0f}%" for v in row] for row in rate]
        _heatmap(ax, 0.06 + 0.86 * rate, texts, names, names)
        ax.set_ylabel("Actual", color=INK2)
        ax.set_xlabel("Predicted", color=INK2)
        ax.xaxis.set_label_position("top")
        ax.set_title(LABELS[m], pad=8)
    for ax in list(axes.flat)[len(order):]:
        ax.set_visible(False)
    _save(fig, plt, out, "fig4_confusion.png", "Where each model's predictions go",
          "Row-normalised confusion matrices at the default setting (test days 9-10, all stocks, summed over "
          "seeds). Diagonal = recall of that class; up predicted as down (and vice versa) is the costly error.")


def fig_differences(df, tests, out, plt):
    if tests.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    for ax, metric in zip(axes, (F1, MCC)):
        t = tests[tests["Metric"] == SHORT[metric]].reset_index(drop=True)
        _style(ax, grid="x")
        n = len(t)
        for i, r in t.iterrows():
            y = n - 1 - i
            d = (per_stock(df, r["Model A"], metric) - per_stock(df, r["Model B"], metric)).to_numpy()
            ax.plot([d.min(), d.max()], [y, y], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
            ax.scatter(d, np.full(len(d), y), s=26, color=MUTED, zorder=2, linewidths=0,
                       label="one test stock" if i == 0 else None)
            gap = r["Gap A-B (all stocks)"]
            ax.scatter([gap], [y], s=80, marker="D", color="#2a78d6", edgecolors=SURFACE, linewidths=1.5, zorder=3,
                       label="all five stocks" if i == 0 else None)
            p = r["Wilcoxon p"]
            ax.annotate(f"{gap:+.{DIGITS[metric]}f}   wins {r['A wins (of 5 stocks)']}/5, p = {p:.2f}",
                        (max(d.max(), gap), y), xytext=(10, 0), textcoords="offset points", va="center",
                        color=INK2, fontsize=9)
        ax.axvline(0, color=INK2, linewidth=1, zorder=1)
        ax.set_yticks(range(n), [f"{LABELS[a]}  −  {LABELS[b]}" for a, b in
                                 zip(t["Model A"][::-1], t["Model B"][::-1])])
        ax.set_ylim(-0.6, n - 0.4)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.55 * (hi - lo))
        ax.set_title(f"{SHORT[metric]} difference")
    axes[1].set_yticklabels([])
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0, 1, 0.1), ncol=2, borderaxespad=0)
    axes[0].set_title(f"{SHORT[F1]} difference", pad=26)
    axes[1].set_title(f"{SHORT[MCC]} difference", pad=26)
    _save(fig, plt, out, "fig5_differences.png", "How large and how consistent are the differences?",
          "Model A − model B at the default setting. Grey = each test stock, blue = all stocks together; right of "
          "0 = A is better. p = Wilcoxon signed-rank over the 5 stocks (smallest possible p = 0.0625).")


def fig_sweep(table, axis, values, base, out, plt, name, xlabel, title):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.08)
    for ax, metric in zip(axes.flat, METRICS):
        _style(ax)
        ends = []
        for model in SWEEP_MODELS:
            t = table[table["model"] == model].sort_values(axis)
            if t.empty:
                continue
            x, y = t[axis].to_numpy(), t[f"{metric} mean"].to_numpy()
            s = t[f"{metric} std"].fillna(0).to_numpy()
            if (s > 0).any():
                ax.fill_between(x, y - s, y + s, color=COLOURS[model], alpha=0.14, linewidth=0, zorder=2)
            ax.plot(x, y, color=COLOURS[model], linewidth=2, marker=MARKERS[model], markersize=6.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=3,
                    label=LABELS[model] + (" (mean of 3 seeds, band = ±1 std)" if t["seeds"].min() > 1 else
                                           " (1 seed)" if model == "CNN" else " (deterministic)"))
            ends.append((x[-1], y[-1], LABELS[model]))
        if base and not np.isnan(base["overall"][metric]):
            ax.axhline(base["overall"][metric], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1,
                       label="Last-move baseline")
        if axis == "history":
            ax.set_xscale("log")
        ax.set_xticks(values, [str(v) for v in values])
        ax.minorticks_off()
        span = np.log(values[-1] / values[0]) if axis == "history" else values[-1] - values[0]
        if axis == "history":
            ax.set_xlim(values[0] / np.exp(0.06 * span), values[-1] * np.exp(0.35 * span))
        else:
            ax.set_xlim(values[0] - 0.06 * span, values[-1] + 0.35 * span)
        ax.set_title(SHORT[metric])
        _end_labels(ax, ends, gap=0.075)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center left", fontsize=10, handlelength=2.5, labelspacing=1.1)
    fig.supxlabel(xlabel, color=INK2, fontsize=10.5)
    _save(fig, plt, out, name, title,
          "One factor varied, everything else at the default (h = 10, all five stocks, test days 9-10). Higher "
          "is better in every panel.")


def fig_ig(levels, lags, windows, out, plt):
    if not levels:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), layout="constrained")
    ax = axes[0]
    _style(ax)
    ends = []
    for m in SWEEP_MODELS:
        if m not in levels:
            continue
        s = 100 * levels[m].sort_index()
        ax.plot(s.index, s.values, color=COLOURS[m], linewidth=2, marker=MARKERS[m], markersize=6.5,
                markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=3, label=LABELS[m])
        ends.append((s.index[-1], s.values[-1], LABELS[m]))
    ax.axhline(10, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("equal share (10%)", (1, 10), xytext=(0, 4), textcoords="offset points", color=INK2, fontsize=8.5)
    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.6, 12.4)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("LOB level (1 = best bid / ask)")
    ax.set_ylabel("Share of |attribution| (%)")
    ax.set_title("Which levels the model uses")
    _end_labels(ax, ends)

    ax = axes[1]
    _style(ax)
    ax.set_ylim(0, 105)
    ends = []
    for m in SWEEP_MODELS:
        if m in lags:
            c = 100 * lags[m]
            t = np.arange(1, len(c) + 1)
            ax.plot(t, c.to_numpy(), color=COLOURS[m], linewidth=2, zorder=3, label=LABELS[m])
            ends.append((t[-1], c.iloc[-1], LABELS[m]))
    if windows is not None:
        c = 100 * windows.cumsum()
        ax.plot(c.index, c.values, color=COLOURS["OFI-cks"], linewidth=2, marker=MARKERS["OFI-cks"],
                markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.3, drawstyle="steps-post", zorder=3,
                label=f"{LABELS['OFI-cks']} (OFI windows of the last t steps)")
    ax.set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Newest t snapshots")
    ax.set_ylabel("Cumulative share of |attribution| (%)")
    ax.set_title("How far back the model looks")
    ax.legend(loc="upper left", fontsize=9)
    missing = [LABELS[m] for m in SWEEP_MODELS if m not in levels]
    note = (f" Not yet available: {', '.join(missing)} (written by the server's final combine + IG step)."
            if missing else "")
    _save(fig, plt, out, "fig8_integrated_gradients.png", "Integrated Gradients at the default setting",
          "Share of the mean |attribution| on test days 9-10 (MLP / CNN: mean over seeds; OFI + LR: exact, "
          f"attribution = feature × weight).{note}")


# ================================================================ the answer
def write_answer(table, tests, sat, levels, lags, windows, base, out):
    present = list(table.index)
    L = ["# RQ1 - answer from the saved results", "",
         "Setting: one model on all five stocks, test days 9-10, h = 10 events, class-weighted CE, train-only "
         "normalisation. Mean ± std over seeds (CNN and MLP: 3 seeds; OFI: deterministic).", "",
         "## 1. Learned representation vs hand-crafted OFI", "",
         "| Model | Macro-F1 (%) | MCC | Accuracy (%) | ROC-AUC | Directional AUC |", "|---|---|---|---|---|---|"]
    for m in present:
        r, n = table.loc[m], int(table.loc[m, "seeds"])
        L.append(f"| {LABELS[m]} | " + " | ".join(fmt(r[f'{k} mean'], r[f'{k} std'], n, DIGITS[k])
                                                  for k in (F1, MCC, ACC, AUC, DAUC)) + " |")
    if base:
        L.append(f"| Last-move baseline | {fmt(base['overall'][F1])} | {fmt(base['overall'][MCC], digits=3)} | "
                 f"{fmt(base['overall'][ACC])} | – | – |")
    L.append("")
    ofi = [m for m in present if m.startswith("OFI")]
    if ofi and not tests.empty:
        best = max(ofi, key=lambda m: table.loc[m, f"{F1} mean"])
        for m in ("CNN", "MLP"):
            parts = []
            for k in (F1, MCC, DAUC, AUC):
                r = tests[(tests["Metric"] == SHORT[k]) & (tests["Model A"] == m) & (tests["Model B"] == best)]
                if len(r):
                    r = r.iloc[0]
                    parts.append(f"{SHORT[k]} {r['Gap A-B (all stocks)']:+.{DIGITS[k]}f} "
                                 f"(better on {r['A wins (of 5 stocks)']}/5 stocks, Wilcoxon p = {r['Wilcoxon p']:.2f})")
            if parts:
                L.append(f"- {LABELS[m]} vs the best OFI model ({LABELS[best]}): " + "; ".join(parts) + ".")
        if base:
            top = max(present, key=lambda m: table.loc[m, f"{F1} mean"])
            L.append(f"- No model reaches the last-move baseline on macro-F1 ({base['overall'][F1]:.2f}; best model "
                     f"{LABELS[top]} {table.loc[top, f'{F1} mean']:.2f}): the released labels largely repeat the "
                     "latest mid-price move.")
    L += ["", "Five test stocks allow at most p = 0.0625 (Wilcoxon) - read gaps, stock wins and seed spread "
          "together. Full table: rq1_tests.csv.", ""]

    def sat_lines(axis, name):
        lines = []
        for r in sat:
            if r["sweep"] != axis:
                continue
            k = F1 if r["metric"] == SHORT[F1] else MCC
            d = DIGITS[k]
            lines.append(f"- {LABELS[r['model']]}, {r['metric']}: best at {name} = {r['best at']} ({r['best']:.{d}f}); "
                         f"{name} {r_first(axis)} -> {r_last(axis)} changes it by {r['change first->last']:+.{d}f}; "
                         f"smallest {name} within {r['tolerance']:g} of the best: {r['smallest within tolerance']}"
                         f"{' (1 seed)' if r['seeds'] == 1 and r['model'] == 'CNN' else ''}.")
        return lines

    def r_first(axis):
        return (DEPTHS if axis == "levels" else HISTORIES)[0]

    def r_last(axis):
        return (DEPTHS if axis == "levels" else HISTORIES)[-1]

    L += ["## 2. Which LOB levels matter", ""] + sat_lines("levels", "N") + [""]
    for m, s in levels.items():
        L.append(f"- Integrated Gradients, {LABELS[m]}: level 1 {100 * s.get(1, np.nan):.1f}%, levels 1-3 "
                 f"{100 * s.reindex(range(1, 4)).sum():.1f}%, levels 6-10 {100 * s.reindex(range(6, 11)).sum():.1f}%.")
    L += ["", "## 3. Which history lengths matter", ""] + sat_lines("history", "T") + [""]
    for m, c in lags.items():
        L.append(f"- Integrated Gradients, {LABELS[m]}: share on the newest snapshots - " +
                 ", ".join(f"last {t}: {100 * c.iloc[t - 1]:.1f}%" for t in (1, 5, 10, 20, 50) if t <= len(c)) + ".")
    if windows is not None:
        L.append(f"- Integrated Gradients, {LABELS['OFI-cks']}: share per OFI window - " +
                 ", ".join(f"last {int(w)}: {100 * v:.1f}%" for w, v in windows.items()) + ".")
    if "CNN" not in levels:
        L.append("- CNN Integrated Gradients: not computed yet (the server's final combine + IG step).")
    L += ["", "Notes: CNN depth / history points are seed 0 only; MLP points are the mean of 3 seeds; the OFI "
          "sweeps use the CKS features. The per-stock last-move values are the mean of days 9 and 10."]
    text = "\n".join(L) + "\n"
    (out / "rq1_answer.md").write_text(text, encoding="utf-8")
    return text


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description="RQ1 analysis of the saved OFI / MLP / CNN results.")
    ap.add_argument("--root", type=Path, default=None,
                    help="folder with ofi_results/, mlp_results/, cnn_results/ (default: results/, "
                         "server_results/ or the current folder)")
    ap.add_argument("--out", type=Path, default=Path("rq1_results"))
    a = ap.parse_args()
    root = a.root or next((p for p in (Path("results"), Path("server_results")) if p.exists()), Path("."))
    a.out.mkdir(parents=True, exist_ok=True)

    cnn, cnn_cm, base = load_cnn(root)
    mlp, arch = load_mlp(root)
    df = pd.concat([d for d in (load_ofi(root), mlp, cnn) if len(d)], ignore_index=True)
    if df.empty:
        raise SystemExit(f"No results found under {root.resolve()}")
    for c in ("levels", "history", "horizon", "seed"):
        df[c] = df[c].astype(int)
    df.to_csv(a.out / "rq1_all_rows.csv", index=False)

    # tables
    table = default_overall(df)
    present = list(table.index)
    out = pd.DataFrame({"Model": [LABELS[m] for m in present], "Seeds": table["seeds"].to_numpy()})
    for k in METRICS:
        out[SHORT[k]] = [fmt(table.loc[m, f"{k} mean"], table.loc[m, f"{k} std"], int(table.loc[m, "seeds"]),
                             DIGITS[k]) for m in present]
    if base:
        out.loc[len(out)] = ["Last-move baseline", 1, *[fmt(base["overall"][k], digits=DIGITS[k]) for k in METRICS]]
    out.to_csv(a.out / "rq1_default.csv", index=False, encoding="utf-8-sig")
    pd.concat([pd.DataFrame({"Model": LABELS[m], "Metric": SHORT[k], **{f"Stock {s}": [v] for s, v in
                                                                        per_stock(df, m, k).items()}})
               for m in present for k in METRICS]).to_csv(a.out / "rq1_per_stock.csv", index=False,
                                                          float_format="%.4f")
    pd.concat([pd.DataFrame({"Model": LABELS[m], "Metric": SHORT[k], **{f"Day {d}": [v] for d, v in
                                                                        per_day(df, m, k).items()}})
               for m in present for k in METRICS]).to_csv(a.out / "rq1_per_day.csv", index=False,
                                                          float_format="%.4f")
    conf = load_confusions(root, arch, cnn_cm, base)
    pd.concat([pd.DataFrame(np.asarray(c, dtype=int), index=["actual up", "actual stationary", "actual down"],
                            columns=["pred. up", "pred. stationary", "pred. down"]).assign(Model=LABELS[m])
               for m, c in conf.items()]).to_csv(a.out / "rq1_confusion.csv")
    tests = paired_tests(df, present)
    tests.to_csv(a.out / "rq1_tests.csv", index=False, float_format="%.4f")
    depth, history = sweep(df, "levels", DEPTHS), sweep(df, "history", HISTORIES)
    depth.to_csv(a.out / "rq1_depth.csv", index=False, float_format="%.4f")
    history.to_csv(a.out / "rq1_history.csv", index=False, float_format="%.4f")
    sat = [r for t, ax in ((depth, "levels"), (history, "history")) for k in (F1, MCC) for r in saturation(t, ax, k)]
    pd.DataFrame(sat).to_csv(a.out / "rq1_sweep_summary.csv", index=False, float_format="%.4f")
    levels, lags, windows = load_ig(root)
    if levels:
        pd.DataFrame({LABELS[m]: 100 * s for m, s in levels.items()}).rename_axis("Level").to_csv(
            a.out / "rq1_ig_levels.csv", float_format="%.2f")

    # figures
    print("\nFigures")
    plt = _plt()
    fig_scorecard(table, base, a.out, plt)
    fig_per_stock(df, present, base, a.out, plt)
    fig_per_day(df, present, base, a.out, plt)
    fig_confusion(conf, a.out, plt)
    fig_differences(df, tests, a.out, plt)
    fig_sweep(depth, "levels", DEPTHS, base, a.out, plt, "fig6_depth_sweep.png",
              "LOB levels N (history T = 100)", "How many LOB levels are needed?")
    fig_sweep(history, "history", HISTORIES, base, a.out, plt, "fig7_history_sweep.png",
              "History T, snapshots (N = 10 levels)", "How much history is needed?")
    fig_ig(levels, lags, windows, a.out, plt)

    text = write_answer(table, tests, sat, levels, lags, windows, base, a.out)
    print("\n" + text)
    print(f"Saved to {a.out.resolve()}")


if __name__ == "__main__":
    main()
