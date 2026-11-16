"""
Research question 3 from the saved results of OFI + LR, the MLP and the CNN (no training).

RQ3: How robust are the conclusions to the normalisation, label-horizon and class-imbalance choices?

Every run here is one model trained on all five stocks (N = 10 levels, T = 100 snapshots), tested on days 9-10,
scored on all stocks together and on each stock. One factor is changed at a time around the default
(h = 10 events, class-weighted CE, train-only normalisation; OFI + LR uses the CKS features):
  horizon         h = 10, 20, 30, 50, 100 events (labels are the released FI-2010 labels of that horizon)
  imbalance       class-weighted CE (Eq. 5) vs plain CE
  normalisation   CNN: train-only z-score (default), released z-score, one global z-score, released min-max, none
                  MLP: train-only z-score (default), released z-score
                  OFI: depth-scaled OFI (default), raw OFI (the book is not an input; its features are
                       standardised on the training days in every run)
The conclusions under test (from RQ1) are the model comparisons CNN vs OFI, CNN vs MLP, MLP vs OFI and each
model vs the last-move baseline; for every setting the script recomputes each gap, how many of the 5 stocks agree
and a Wilcoxon signed-rank test, and checks whether the sign matches the default setting.

Outputs (in --out, default rq3_results/)
  rq3_answer.md, rq3_all_rows.csv, rq3_effects.csv (each setting vs the model's default),
  rq3_robustness.csv (each conclusion under each setting), rq3_class_recall.csv, rq3_label_balance.csv
  fig1_horizon_sweep.png      every metric vs horizon, with the last-move baseline of each horizon
  fig2_label_balance.png      class shares of the test labels per horizon
  fig3_imbalance.png          weighted vs plain cross-entropy: overall metrics and the recall of each class
  fig4_normalisation.png      macro-F1 and MCC under each normalisation, per model
  fig5_robustness.png         do the RQ1 conclusions keep their sign under every setting?

Usage
  python rq3_analysis.py --root results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix

import rq1_analysis as r1
from rq1_analysis import (ACC, AUC, COLOURS, DAUC, DIGITS, F1, GRID, INK, INK2, LABELS, MARKERS, MCC, METRICS,
                          MUTED, PANEL, PREC, REC, SEQ_BLUE, SHORT, STOCKS, SURFACE, _latest, _save, _softmax,
                          _style, fmt, from_confusion, score)

MODELS = ("CNN", "MLP", "OFI-cks")
HORIZONS = (10, 20, 30, 50, 100)
DEF = (10, True, "default")                       # (horizon, class-weighted, normalisation)
KEYS = ["model", "horizon", "weighted", "norm", "seed", "breakdown", "stock"]
NORM_LABEL = {"default": "train-only z-score (default)", "released": "released z-score",
              "train_global": "one global z-score", "released_minmax": "released min-max",
              "none": "no normalisation", "ofi-raw": "raw OFI (no depth scaling)"}
OFI_DEFAULT_LABEL = "depth-scaled OFI (default)"
RECALLS = ("Recall up (%)", "Recall stationary (%)", "Recall down (%)")
CLASS_COLOURS = {"Up": "#2a78d6", "Stationary": "#d6d5cf", "Down": "#eb6834"}
SETTING_COLOURS = {"default": SEQ_BLUE[9], "other": SEQ_BLUE[3]}

SETTINGS = ([("h = 10 (default)", {m: DEF for m in MODELS})]
            + [(f"h = {h}", {m: (h, True, "default") for m in MODELS}) for h in HORIZONS[1:]]
            + [("Plain CE (unweighted)", {m: (10, False, "default") for m in MODELS}),
               ("Released z-score (CNN, MLP)", {"CNN": (10, True, "released"), "MLP": (10, True, "released"),
                                                "OFI-cks": DEF}),
               ("Raw OFI (OFI only)", {"CNN": DEF, "MLP": DEF, "OFI-cks": (10, True, "ofi-raw")}),
               ("One global z-score (CNN only)", {"CNN": (10, True, "train_global"), "MLP": DEF, "OFI-cks": DEF}),
               ("Released min-max (CNN only)", {"CNN": (10, True, "released_minmax"), "MLP": DEF, "OFI-cks": DEF}),
               ("No normalisation (CNN only)", {"CNN": (10, True, "none"), "MLP": DEF, "OFI-cks": DEF})])
BLOCKS = (5, 6)                                    # row separators in the summary: after horizons, after imbalance
COMPARISONS = (("CNN", "OFI-cks"), ("CNN", "MLP"), ("MLP", "OFI-cks"), ("CNN", "last-move"),
               ("OFI-cks", "last-move"))


# ================================================================ loading
def _rows(model, raw, weighted, norm, seed):
    return pd.DataFrame({"model": model, "horizon": raw["Horizon h"].to_numpy(), "weighted": weighted,
                         "norm": norm, "seed": seed, "breakdown": raw["Breakdown"].to_numpy(),
                         "stock": raw["Test stocks"].astype(str).to_numpy(), **{m: raw[m].to_numpy() for m in METRICS}})


def recall_row(model, cfg, seed, cm):
    cm = np.asarray(cm, dtype=float)
    r = np.diag(cm) / cm.sum(1)
    return {"model": model, "horizon": cfg[0], "weighted": cfg[1], "norm": cfg[2], "seed": seed,
            **{k: 100 * v for k, v in zip(RECALLS, r)}}


def load_ofi(root):
    files = _latest((root / "ofi_results").glob("metrics_pooled_*.csv"))
    if not files:
        return pd.DataFrame(), []
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw[(raw["OFI type"] == "cks") & (raw["Train stocks"].astype(str) == "pooled") & (raw["Depth N"] == 10)
              & (raw["History L"] == 100) & raw["Breakdown"].isin(("overall", "stock"))]
    df = _rows("OFI-cks", raw, (raw["Loss"] == "Weighted CE").to_numpy(),
               raw["OFI scaling"].map({"depth-scaled": "default", "raw": "ofi-raw"}).to_numpy(), 0)
    recalls = []
    for w, tag in ((True, "wce"), (False, "ce")):
        f = root / "ofi_results" / "confusion" / f"train-pooled_test-all_cks_N10_L100_h10_{tag}_depth-scaled_confusion.csv"
        if f.exists():
            recalls.append(recall_row("OFI-cks", (10, w, "default"), 0, pd.read_csv(f, index_col=0).to_numpy()))
    return df.drop_duplicates(KEYS), recalls


def load_mlp(root):
    files = _latest((root / "mlp_results").glob("metrics_*.csv"))
    if not files:
        return pd.DataFrame(), []
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw[(raw["Train stocks"].astype(str) == "pooled") & (raw["Levels N"] == 10) & (raw["History L"] == 100)
              & raw["Breakdown"].isin(("overall", "stock"))]
    arch = raw["Architecture"].value_counts().index[0]
    raw = raw[raw["Architecture"] == arch]
    df = _rows("MLP", raw, (raw["Loss"] == "Weighted CE").to_numpy(),
               raw["Normalisation"].map({"train-only": "default", "released": "released"}).to_numpy(),
               raw["Seed"].to_numpy())
    recalls = []
    for w, tag in ((True, "wce"), (False, "ce")):
        for f in sorted((root / "mlp_results" / "confusion").glob(
                f"train-pooled_test-all_N10_L100_h10_{tag}_train-only_{arch}_seed*_confusion.csv")):
            seed = int(f.name.split("_seed")[1].split("_")[0])
            recalls.append(recall_row("MLP", (10, w, "default"), seed, pd.read_csv(f, index_col=0).to_numpy()))
    return df.drop_duplicates(KEYS), recalls


def load_cnn(root):
    """CNN rows (overall + per stock), class recalls, the last-move baseline and the test-label shares per horizon."""
    rows, recalls, base, shares = [], [], {}, {}
    for f in sorted((root / "cnn_results").glob("*/metrics.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        if (c.get("model", "cnn") != "cnn" or c.get("train_stock", 0) or c.get("holdout_stock", 0)
                or c["levels"] != 10 or c["history"] != 100 or not (f.parent / "predictions.npz").exists()):
            continue
        norm = "default" if c.get("norm", "train") == "train" else c["norm"]
        cfg = (c["horizon"], bool(c.get("weighted_loss", True)), norm)
        z = np.load(f.parent / "predictions.npz")
        y = np.concatenate([z["y_day9"], z["y_day10"]])
        prob = _softmax(np.concatenate([z["logits_day9"], z["logits_day10"]]).astype(np.float64))
        stock = np.concatenate([z["stock_day9"], z["stock_day10"]]).astype(int)
        common = dict(model="CNN", horizon=cfg[0], weighted=cfg[1], norm=cfg[2], seed=c["seed"])
        rows.append({**common, "breakdown": "overall", "stock": "all", **score(y, prob)})
        rows += [{**common, "breakdown": "stock", "stock": s, **score(y[stock == int(s)], prob[stock == int(s)])}
                 for s in STOCKS]
        recalls.append(recall_row("CNN", cfg, c["seed"], confusion_matrix(y, prob.argmax(1), labels=[0, 1, 2])))
        if cfg[1:] == (True, "default") and cfg[0] not in base:
            t = r["test"]
            lm = sum(np.array(t[f"day{d}"]["last_move"]["confusion"]) for d in ("9", "10"))
            base[cfg[0]] = {"overall": from_confusion(lm),
                            "stock": {s: {F1: np.mean([100 * t[f"day{d}"]["per_stock"][s]["last_move"]["macro_f1"]
                                                       for d in ("9", "10")]),
                                          MCC: np.mean([t[f"day{d}"]["per_stock"][s]["last_move"]["mcc"]
                                                        for d in ("9", "10")])} for s in STOCKS}}
            shares[cfg[0]] = np.bincount(y, minlength=3) / len(y)
    return pd.DataFrame(rows), recalls, base, shares


# ================================================================ helpers
def pick(df, model, cfg, breakdown="overall", seeds=None):
    d = df[(df["model"] == model) & (df["horizon"] == cfg[0]) & (df["weighted"] == cfg[1]) & (df["norm"] == cfg[2])
           & (df["breakdown"] == breakdown)]
    return d if seeds is None else d[d["seed"].isin(seeds)]


def seeds_of(df, model, cfg):
    return set(pick(df, model, cfg)["seed"])


def overall(df, model, cfg, metric, seeds=None):
    d = pick(df, model, cfg, seeds=seeds)
    return float(d[metric].mean()) if len(d) else np.nan


def overall_std(df, model, cfg, metric):
    d = pick(df, model, cfg)
    return float(d[metric].std()) if len(d) > 1 else np.nan


def per_stock(df, model, cfg, metric, seeds=None):
    d = pick(df, model, cfg, "stock", seeds)
    return d.groupby("stock")[metric].mean().reindex(list(STOCKS))


def wilcoxon(d):
    d = d[~np.isnan(d)]
    return stats.wilcoxon(d).pvalue if len(d) > 1 and (d != 0).any() else np.nan


def baseline_value(base, h, metric, stock=None):
    if h not in base or metric not in (F1, MCC, ACC, PREC, REC):
        return np.nan
    if stock is None:
        return base[h]["overall"][metric]
    return base[h]["stock"][stock].get(metric, np.nan)


def side(df, base, name, cfg, metric):
    """(overall value, per-stock Series) of a model or of the last-move baseline under one setting."""
    if name == "last-move":
        return (baseline_value(base, cfg[0], metric),
                pd.Series({s: baseline_value(base, cfg[0], metric, s) for s in STOCKS}))
    return overall(df, name, cfg, metric), per_stock(df, name, cfg, metric)


# ================================================================ analysis
def effects(df):
    """Each model's non-default settings vs its default (seed-matched), every metric."""
    rows = []
    cfgs = df[["model", "horizon", "weighted", "norm"]].drop_duplicates()
    for _, c in cfgs.iterrows():
        cfg = (int(c["horizon"]), bool(c["weighted"]), c["norm"])
        if cfg == DEF:
            continue
        m = c["model"]
        seeds = sorted(seeds_of(df, m, cfg) & seeds_of(df, m, DEF))
        if not seeds:
            continue
        for k in METRICS:
            d = (per_stock(df, m, cfg, k, seeds) - per_stock(df, m, DEF, k, seeds)).to_numpy()
            rows.append({"model": m, "horizon": cfg[0], "weighted": cfg[1], "norm": cfg[2], "metric": SHORT[k],
                         "default": overall(df, m, DEF, k, seeds), "setting": overall(df, m, cfg, k, seeds),
                         "change": overall(df, m, cfg, k, seeds) - overall(df, m, DEF, k, seeds),
                         "stocks up": int((d > 0).sum()), "Wilcoxon p": wilcoxon(d), "seeds": len(seeds)})
    return pd.DataFrame(rows)


def robustness(df, base):
    rows = []
    for k in (F1, MCC, ACC, DAUC, AUC):
        for name, cfgs in SETTINGS:
            for a, b in COMPARISONS:
                if "last-move" in (a, b) and k in (AUC, DAUC):
                    continue
                cfg_a, cfg_b = cfgs.get(a, cfgs["CNN"]), cfgs.get(b, cfgs["CNN"])
                va, sa = side(df, base, a, cfg_a, k)
                vb, sb = side(df, base, b, cfg_b, k)
                d = (sa - sb).to_numpy()
                rows.append({"metric": SHORT[k], "setting": name, "comparison": f"{LABELS[a]} − {LABELS[b]}",
                             "A": a, "B": b, "gap": va - vb, "A wins (stocks)": int(np.nansum(d > 0)),
                             "stocks": int((~np.isnan(d)).sum()), "Wilcoxon p": wilcoxon(d)})
    t = pd.DataFrame(rows)
    ref = t[t["setting"] == SETTINGS[0][0]].set_index(["metric", "comparison"])["gap"]
    t["same sign as default"] = [np.sign(g) == np.sign(ref.get((m, c), np.nan)) if not np.isnan(g) else np.nan
                                 for m, c, g in zip(t["metric"], t["comparison"], t["gap"])]
    return t


# ================================================================ figures
def fig_horizon(df, base, out, plt):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.08)
    for ax, k in zip(axes.flat, METRICS):
        _style(ax)
        ends = []
        for m in MODELS:
            x = np.array([h for h in HORIZONS if len(pick(df, m, (h, True, "default")))])
            if not len(x):
                continue
            y = np.array([overall(df, m, (h, True, "default"), k) for h in x])
            s = np.nan_to_num(np.array([overall_std(df, m, (h, True, "default"), k) for h in x]))
            if (s > 0).any():
                ax.fill_between(x, y - s, y + s, color=COLOURS[m], alpha=0.14, linewidth=0, zorder=2)
            n = len(seeds_of(df, m, DEF))
            ax.plot(x, y, color=COLOURS[m], linewidth=2, marker=MARKERS[m], markersize=6.5, markeredgecolor=SURFACE,
                    markeredgewidth=1.3, zorder=3,
                    label=LABELS[m] + (f" (mean of {n} seeds, band = ±1 std)" if n > 1 else " (deterministic)"))
            ends.append((x[-1], y[-1], LABELS[m]))
        bx = [h for h in HORIZONS if h in base]
        by = [baseline_value(base, h, k) for h in bx]
        if bx and not np.isnan(by).all():
            ax.plot(bx, by, color=MUTED, linewidth=1.3, linestyle=(0, (4, 3)), marker="o", markersize=3.5, zorder=1,
                    label="Last-move baseline (of each horizon)")
            ends.append((bx[-1], by[-1], "last move"))
        ax.set_xscale("log")
        ax.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
        ax.minorticks_off()
        ax.set_xlim(8.5, 230)
        ax.set_title(SHORT[k])
        r1._end_labels(ax, ends, gap=0.075)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center left", fontsize=10, handlelength=2.5, labelspacing=1.1)
    fig.supxlabel("Label horizon h (events)", color=INK2, fontsize=10.5)
    _save(fig, plt, out, "fig1_horizon_sweep.png", "How the results change with the label horizon",
          "N = 10, T = 100, class-weighted CE, train-only normalisation; all five stocks, test days 9-10. "
          "Each horizon has its own labels, so the last-move baseline is recomputed per horizon.")


def fig_balance(shares, out, plt):
    if not shares:
        return
    hs = [h for h in HORIZONS if h in shares]
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(hs) + 1.6), layout="constrained")
    _style(ax, grid=None)
    for i, h in enumerate(hs):
        y, left = len(hs) - 1 - i, 0.0
        for name, share in zip(("Up", "Stationary", "Down"), shares[h]):
            ax.barh(y, 100 * share, left=left, color=CLASS_COLOURS[name], edgecolor=SURFACE, linewidth=2, height=0.7,
                    label=name if i == 0 else None)
            if share > 0.04:
                ax.text(left + 50 * share, y, f"{100 * share:.0f}%", ha="center", va="center", fontsize=9.5,
                        color="white" if name != "Stationary" else INK)
            left += 100 * share
    ax.set_yticks(range(len(hs)), [f"h = {h}" for h in reversed(hs)])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of test windows (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    _save(fig, plt, out, "fig2_label_balance.png", "Class balance of the labels at each horizon",
          "Test days 9-10, all five stocks. Short horizons are dominated by 'stationary', which is what the class "
          "weights (Eq. 5) correct for.")


def fig_imbalance(df, rec, out, plt):
    rows = [ACC, F1, PREC, REC, *RECALLS, "MCC × 100"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained", sharex=True)
    for ax, m in zip(axes, MODELS):
        _style(ax, grid="x")
        cfg_w, cfg_u = (10, True, "default"), (10, False, "default")
        seeds = sorted(seeds_of(df, m, cfg_w) & seeds_of(df, m, cfg_u))
        if not seeds:
            ax.set_title(f"{LABELS[m]} (no unweighted run)")
            continue
        vals = {}
        for key, cfg in (("weighted", cfg_w), ("plain", cfg_u)):
            r = rec[(rec["model"] == m) & (rec["horizon"] == 10) & (rec["weighted"] == cfg[1])
                    & (rec["norm"] == "default") & rec["seed"].isin(seeds)]
            vals[key] = [overall(df, m, cfg, k, seeds) for k in (ACC, F1, PREC, REC)] + \
                        [r[c].mean() if len(r) else np.nan for c in RECALLS] + [100 * overall(df, m, cfg, MCC, seeds)]
        for i, name in enumerate(rows):
            y = len(rows) - 1 - i
            a, b = vals["weighted"][i], vals["plain"][i]
            ax.plot([a, b], [y + 0.13, y - 0.13], color=GRID, linewidth=2, zorder=1)
            ax.plot(a, y + 0.13, "o", markersize=8.5, color=SEQ_BLUE[9], markeredgecolor=SURFACE, markeredgewidth=1.3,
                    zorder=3, label="class-weighted CE (default)" if i == 0 else None)
            ax.plot(b, y - 0.13, "s", markersize=8, color=SEQ_BLUE[3], markeredgecolor=SURFACE, markeredgewidth=1.3,
                    zorder=3, label="plain CE" if i == 0 else None)
            for v, dy in ((a, 0.13), (b, -0.13)):
                ax.annotate(f"{v:.1f}", (v, y + dy), xytext=(7, 0), textcoords="offset points", va="center",
                            fontsize=8, color=INK2)
        ax.set_yticks(range(len(rows)), [r.replace(" (%)", "") for r in reversed(rows)])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        note = "deterministic" if m.startswith("OFI") else f"seed {seeds[0]}" if len(seeds) == 1 else f"{len(seeds)} seeds"
        ax.set_title(f"{LABELS[m]}  ({note})")
        if m != MODELS[0]:
            ax.set_yticklabels([])
        ax.axhline(len(rows) - 4.5, color=GRID, linewidth=1)
        ax.axhline(0.5, color=GRID, linewidth=1)
    axes[-1].set_xlim(right=axes[-1].get_xlim()[1] + 6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    _save(fig, plt, out, "fig3_imbalance.png", "Class-weighted vs plain cross-entropy",
          "h = 10, train-only normalisation, all five stocks, test days 9-10 (percent; MCC × 100). Plain CE trades "
          "recall of the up / down classes for 'stationary' and accuracy.")


def fig_norm(df, out, plt):
    options = {m: [n for n in ("default", "released", "train_global", "released_minmax", "none", "ofi-raw")
                   if len(pick(df, m, (10, True, n)))] for m in MODELS}
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(2, 3, figsize=(16, 6.6), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.15)
    for r, k in enumerate((F1, MCC)):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            _style(ax, grid="x")
            opts = options[m]
            d0 = overall(df, m, DEF, k)
            for i, n in enumerate(opts):
                y = len(opts) - 1 - i
                v = overall(df, m, (10, True, n), k)
                default = n == "default"
                ax.plot([d0, v], [y, y], color=GRID, linewidth=2, zorder=1)
                ax.plot(v, y, "o", markersize=9, color=SETTING_COLOURS["default" if default else "other"],
                        markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=3)
                ax.annotate(fmt(v, digits=DIGITS[k]) + ("" if default else f"  ({v - d0:+.{DIGITS[k]}f})"), (v, y),
                            xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK2)
            ax.axvline(d0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
            labels = [OFI_DEFAULT_LABEL if (m == "OFI-cks" and n == "default") else NORM_LABEL[n] for n in opts]
            ax.set_yticks(range(len(opts)), list(reversed(labels)), fontsize=9)
            ax.set_ylim(-0.6, len(opts) - 0.4)
            vals = [overall(df, m, (10, True, n), k) for n in opts]
            spread = max(max(vals) - min(vals), 0.02 * abs(d0) + (1.0 if k == F1 else 0.01))
            ax.set_xlim(min(vals) - 0.35 * spread, max(vals) + 0.9 * spread)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.set_title(f"{LABELS[m]} · {SHORT[k]}", fontsize=10.5)
    _save(fig, plt, out, "fig4_normalisation.png", "Effect of the normalisation choice",
          "h = 10, class-weighted CE, all five stocks, test days 9-10. Dark = the default, dashed line = its value, "
          "brackets = change from the default; each panel has its own x-scale. CNN options other than the default "
          "are seed 0.")


def _div_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_red", ["#e34948", "#f0efec", "#2a78d6"])
    cmap.set_bad(PANEL)
    return cmap


def fig_robust(rob, out, plt):
    comps = [f"{LABELS[a]} − {LABELS[b]}" for a, b in COMPARISONS]
    settings = [s for s, _ in SETTINGS]
    fig, axes = plt.subplots(1, 2, figsize=(16, 0.52 * len(settings) + 2.4), layout="constrained")
    for ax, k in zip(axes, (F1, MCC)):
        t = rob[rob["metric"] == SHORT[k]].set_index(["setting", "comparison"])
        gap = np.array([[t["gap"].get((s, c), np.nan) for c in comps] for s in settings])
        wins = [[t["A wins (stocks)"].get((s, c), 0) for c in comps] for s in settings]
        scale = np.nanmax(np.abs(gap), axis=0, keepdims=True)
        shade = np.ma.masked_invalid(0.5 + 0.5 * gap / scale)
        ax.imshow(shade, cmap=_div_cmap(), vmin=0, vmax=1, aspect="auto")
        for i in range(len(settings)):
            for j in range(len(comps)):
                if np.isnan(gap[i, j]):
                    ax.text(j, i, "–", ha="center", va="center", color=INK2)
                    continue
                strong = abs(shade[i, j] - 0.5) > 0.3
                ax.text(j, i - 0.12, f"{gap[i, j]:+.{DIGITS[k]}f}", ha="center", va="center", fontsize=10,
                        fontweight="bold", color="white" if strong else INK)
                ax.text(j, i + 0.24, f"{wins[i][j]}/5 stocks", ha="center", va="center", fontsize=7.5,
                        color="white" if strong else INK2)
        short = {"Last-move baseline": "last move", "CKS OFI + LR": "CKS OFI"}
        ax.set_xticks(range(len(comps)), [f"{short.get(LABELS[a], LABELS[a])}\n− {short.get(LABELS[b], LABELS[b])}"
                                          for a, b in COMPARISONS], fontsize=9.5)
        ax.set_yticks(range(len(settings)), settings if ax is axes[0] else [""] * len(settings))
        ax.xaxis.tick_top()
        ax.set_xticks(np.arange(-0.5, len(comps)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(settings)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=3)
        ax.tick_params(which="both", length=0)
        for b in BLOCKS:
            ax.axhline(b - 0.5, color=INK2, linewidth=1)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{SHORT[k]} gap (A − B)", pad=12)
    _save(fig, plt, out, "fig5_robustness.png", "Do the RQ1 conclusions survive every setting?",
          "Each cell: A − B for all five stocks together, and on how many stocks A is ahead. Blue = A ahead, red = B "
          "ahead (colour scaled per column); a column that keeps one colour = a robust conclusion.")


# ================================================================ the answer
def write_answer(df, eff, rob, rec, shares, base, out):
    L = ["# RQ3 - answer from the saved results", "",
         "One model on all five stocks, N = 10, T = 100; one factor changed at a time around h = 10, class-weighted "
         "CE, train-only normalisation. Test days 9-10. CNN: 3 seeds for the horizons, seed 0 for the imbalance and "
         "normalisation runs; MLP: 3 seeds everywhere; OFI (CKS features): deterministic.", "",
         "## 1. Label horizon", "", "| h | " + " | ".join(f"{LABELS[m]} F1 / MCC" for m in MODELS) +
         " | Last-move F1 / MCC | Stationary share |", "|---|" + "---|" * (len(MODELS) + 2)]
    for h in HORIZONS:
        cells = [f"{fmt(overall(df, m, (h, True, 'default'), F1))} / "
                 f"{fmt(overall(df, m, (h, True, 'default'), MCC), digits=3)}" for m in MODELS]
        L.append(f"| {h} | " + " | ".join(cells) + f" | {fmt(baseline_value(base, h, F1))} / "
                 f"{fmt(baseline_value(base, h, MCC), digits=3)} | "
                 f"{fmt(100 * shares[h][1], digits=0) + '%' if h in shares else '–'} |")
    L += ["", "## 2. Class imbalance (plain CE − class-weighted CE, h = 10)", ""]
    for m in MODELS:
        e = eff[(eff["model"] == m) & (eff["horizon"] == 10) & (~eff["weighted"]) & (eff["norm"] == "default")]
        if e.empty:
            continue
        parts = [f"{r['metric']} {r['change']:+.{3 if r['metric'] in ('MCC', 'ROC-AUC (OvR)', 'Directional AUC') else 2}f}"
                 for _, r in e.iterrows() if r["metric"] in (SHORT[ACC], SHORT[F1], SHORT[MCC], SHORT[DAUC])]
        r = rec[(rec["model"] == m) & (rec["horizon"] == 10) & (rec["norm"] == "default")]
        w, u = r[r["weighted"]], r[~r["weighted"]]
        common = sorted(set(w["seed"]) & set(u["seed"]))
        if common:
            dw, du = w[w["seed"].isin(common)][list(RECALLS)].mean(), u[u["seed"].isin(common)][list(RECALLS)].mean()
            parts.append("recall up / stationary / down " + " / ".join(f"{du[c] - dw[c]:+.1f}" for c in RECALLS))
        L.append(f"- {LABELS[m]}: " + "; ".join(parts) + f" (seeds: {int(e['seeds'].iloc[0])}).")
    L += ["", "## 3. Normalisation (change from each model's default, h = 10)", ""]
    for m in MODELS:
        e = eff[(eff["model"] == m) & (eff["horizon"] == 10) & (eff["weighted"]) & (eff["norm"] != "default")]
        for n in e["norm"].unique():
            x = e[e["norm"] == n].set_index("metric")
            L.append(f"- {LABELS[m]}, {NORM_LABEL[n]}: macro-F1 {x.loc[SHORT[F1], 'change']:+.2f} "
                     f"({x.loc[SHORT[F1], 'stocks up']}/5 stocks up), MCC {x.loc[SHORT[MCC], 'change']:+.3f}, "
                     f"directional AUC {x.loc[SHORT[DAUC], 'change']:+.3f}.")
    L += ["", "## 4. Are the RQ1 conclusions robust?", "",
          "Sign of each gap at the default setting, and in how many of the other settings it is the same:", ""]
    for k in (F1, MCC):
        t = rob[rob["metric"] == SHORT[k]]
        for c in t["comparison"].unique():
            x = t[t["comparison"] == c]
            ref = x[x["setting"] == SETTINGS[0][0]]["gap"].iloc[0]
            other = x[x["setting"] != SETTINGS[0][0]].dropna(subset=["gap"])
            flips = other[other["same sign as default"] == False]["setting"].tolist()  # noqa: E712
            L.append(f"- {SHORT[k]}, {c}: {ref:+.{DIGITS[k]}f} at the default; same sign in "
                     f"{len(other) - len(flips)}/{len(other)} other settings"
                     + (f" (flips: {', '.join(flips)})" if flips else "") + ".")
        L.append("")
    L += ["Full tables: rq3_effects.csv (each setting vs the default, all metrics, per-stock counts and Wilcoxon p), "
          "rq3_robustness.csv (every conclusion under every setting)."]
    text = "\n".join(L) + "\n"
    (out / "rq3_answer.md").write_text(text, encoding="utf-8")
    return text


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description="RQ3 (robustness to normalisation, horizon and imbalance).")
    ap.add_argument("--root", type=Path, default=None,
                    help="folder with ofi_results/, mlp_results/, cnn_results/ (default: results/, server_results/ "
                         "or the current folder)")
    ap.add_argument("--out", type=Path, default=Path("rq3_results"))
    a = ap.parse_args()
    root = a.root or next((p for p in (Path("results"), Path("server_results")) if p.exists()), Path("."))
    a.out.mkdir(parents=True, exist_ok=True)

    ofi, rec_o = load_ofi(root)
    mlp, rec_m = load_mlp(root)
    cnn, rec_c, base, shares = load_cnn(root)
    df = pd.concat([d for d in (ofi, mlp, cnn) if len(d)], ignore_index=True)
    if df.empty:
        raise SystemExit(f"No results found under {root.resolve()}")
    df["horizon"] = df["horizon"].astype(int)
    df["weighted"] = df["weighted"].astype(bool)
    df.to_csv(a.out / "rq3_all_rows.csv", index=False)
    rec = pd.DataFrame(rec_o + rec_m + rec_c)
    rec.to_csv(a.out / "rq3_class_recall.csv", index=False, float_format="%.3f")
    pd.DataFrame({f"h = {h}": dict(zip(("Up", "Stationary", "Down"), 100 * v)) for h, v in shares.items()}).T.to_csv(
        a.out / "rq3_label_balance.csv", float_format="%.2f")

    eff = effects(df)
    eff.to_csv(a.out / "rq3_effects.csv", index=False, float_format="%.4f")
    rob = robustness(df, base)
    rob.to_csv(a.out / "rq3_robustness.csv", index=False, float_format="%.4f")

    print("\nFigures")
    plt = r1._plt()
    fig_horizon(df, base, a.out, plt)
    fig_balance(shares, a.out, plt)
    fig_imbalance(df, rec, a.out, plt)
    fig_norm(df, a.out, plt)
    fig_robust(rob, a.out, plt)
    text = write_answer(df, eff, rob, rec, shares, base, a.out)
    print("\n" + text)
    print(f"Saved to {a.out.resolve()}")


if __name__ == "__main__":
    main()
