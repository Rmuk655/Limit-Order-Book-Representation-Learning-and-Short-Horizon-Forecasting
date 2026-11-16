"""
Research question 2 from the saved results of OFI + LR, the MLP and the CNN (no training).

RQ2: Do learned representations transfer to unseen instruments, or do they only memorise instrument-specific
microstructure?

Evidence (default setting N = 10, T = 100, h = 10, class-weighted CE, train-only normalisation fitted on the
training stocks only; test days 9-10, scored on every test stock):
  pooled    one model trained on all five stocks                       -> every test stock is SEEN
  transfer  one model per stock, trained on that stock only            -> diagonal SEEN, off-diagonal UNSEEN
  loso      leave one stock out: trained on the other four stocks      -> the held-out stock is UNSEEN
OFI + LR uses the CKS features (the base type of its transfer / LOSO runs).

For every model, metric and test stock j the script compares four conditions:
  own     trained on stock j only                    (1 training stock, seen)
  cross   trained on one other stock (mean of 4)     (1 training stock, unseen)
  loso    trained on the four other stocks           (4 training stocks, unseen)
  pooled  trained on all five stocks                 (5 training stocks, seen)
"pooled - loso" is the cost of never having seen the stock (with the most data); "own - cross" the cost for a
single training stock; "loso - own" says whether four other stocks can replace the stock's own data.
Tests: paired over the 5 test stocks (paired t-test, Wilcoxon signed-rank, wins out of 5), within each model
and between models (is one model's transfer cost larger than another's?).

Outputs (in --out, default rq2_results/)
  rq2_answer.md, rq2_conditions.csv, rq2_matrices.csv, rq2_tests.csv
  fig1_transfer_matrices.png   train stock x test stock (+ LOSO and pooled rows), macro-F1 and MCC
  fig2_conditions.png          the four conditions per model (mean over test stocks), four metrics
  fig3_loso_per_stock.png      seen (pooled) vs unseen (LOSO) on each stock
  fig4_transfer_costs.png      paired differences with the tests

Usage
  python rq2_analysis.py --root results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import rq1_analysis as r1
from rq1_analysis import (AUC, DAUC, DIGITS, F1, GRID, INK, INK2, LABELS, MCC, METRICS, MUTED, SEQ_BLUE, SHORT,
                          STOCKS, SURFACE, _latest, _save, _softmax, _style, fmt, score)

MODELS = ("CNN", "MLP", "OFI-cks")
DEFAULT = dict(levels=10, history=100, horizon=10)
CONDITIONS = ("own", "cross", "loso", "loso_seen", "pooled")
COND_LABEL = {"own": "trained on that stock only (seen)", "cross": "trained on one other stock (unseen)",
              "loso": "trained on the four others (unseen)", "loso_seen": "trained on four including it (seen)",
              "pooled": "trained on all five (seen)"}
# Encoding: shade = number of training stocks (light = 1, dark = 4-5); filled = seen, hollow = unseen.
COND_STYLE = {"own": dict(color=SEQ_BLUE[3], marker="o", filled=True),
              "cross": dict(color=SEQ_BLUE[3], marker="o", filled=False),
              "loso": dict(color=SEQ_BLUE[9], marker="s", filled=False),
              "loso_seen": dict(color=SEQ_BLUE[9], marker="D", filled=True),
              "pooled": dict(color=SEQ_BLUE[9], marker="s", filled=True)}
FIG_METRICS = (F1, MCC, AUC, DAUC)


def others(stock):
    return "+".join(s for s in STOCKS if s != str(stock))


def kind_of(train):
    t = str(train)
    if t == "pooled":
        return "pooled"
    return {1: "transfer", 4: "loso"}.get(len(t.split("+")))


# ================================================================ loading (default setting, per test stock)
def _frame(model, train, seed, stock, raw):
    return pd.DataFrame({"model": model, "train": train.astype(str), "seed": seed, "stock": stock.astype(str),
                         **{m: raw[m].to_numpy() for m in METRICS}})


def load_ofi(root):
    files = _latest((root / "ofi_results").glob("metrics_pooled_*.csv"))
    if not files:
        return pd.DataFrame()
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw[(raw["OFI type"] == "cks") & (raw["Loss"] == "Weighted CE") & (raw["OFI scaling"] == "depth-scaled")
              & (raw["Depth N"] == 10) & (raw["History L"] == 100) & (raw["Horizon h"] == 10)
              & (raw["Breakdown"] == "stock")]
    return _frame("OFI-cks", raw["Train stocks"], 0, raw["Test stocks"], raw)


def load_mlp(root):
    files = _latest((root / "mlp_results").glob("metrics_*.csv"))
    if not files:
        return pd.DataFrame()
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw[(raw["Loss"] == "Weighted CE") & (raw["Normalisation"] == "train-only") & (raw["Levels N"] == 10)
              & (raw["History L"] == 100) & (raw["Horizon h"] == 10) & (raw["Breakdown"] == "stock")]
    raw = raw[raw["Architecture"] == raw["Architecture"].value_counts().index[0]]
    return _frame("MLP", raw["Train stocks"], raw["Seed"].to_numpy(), raw["Test stocks"], raw)


def load_cnn(root):
    rows = []
    for f in sorted((root / "cnn_results").glob("*/metrics.json")):
        c = json.loads(f.read_text())["config"]
        if (c.get("model", "cnn") != "cnn" or c.get("norm", "train") != "train" or not c.get("weighted_loss", True)
                or (c["levels"], c["history"], c["horizon"]) != tuple(DEFAULT.values())
                or not (f.parent / "predictions.npz").exists()):
            continue
        train = (str(c["train_stock"]) if c.get("train_stock") else
                 others(c["holdout_stock"]) if c.get("holdout_stock") else "pooled")
        z = np.load(f.parent / "predictions.npz")
        y = np.concatenate([z["y_day9"], z["y_day10"]])
        prob = _softmax(np.concatenate([z["logits_day9"], z["logits_day10"]]).astype(np.float64))
        stock = np.concatenate([z["stock_day9"], z["stock_day10"]]).astype(int)
        rows += [{"model": "CNN", "train": train, "seed": c["seed"], "stock": s,
                  **score(y[stock == int(s)], prob[stock == int(s)])} for s in STOCKS]
    return pd.DataFrame(rows)


# ================================================================ analysis
def seed_means(df):
    g = df.groupby(["model", "train", "stock"])
    out = g[METRICS].mean()
    out["seeds"] = g["seed"].nunique()
    return out.reset_index()


def value(t, model, train, stock, metric):
    r = t[(t["model"] == model) & (t["train"] == str(train)) & (t["stock"] == str(stock))]
    return float(r[metric].iloc[0]) if len(r) else np.nan


def conditions(t):
    rows = []
    for m in MODELS:
        for k in METRICS:
            for j in STOCKS:
                rest = [i for i in STOCKS if i != j]
                vals = {"own": value(t, m, j, j, k),
                        "cross": np.nanmean([value(t, m, i, j, k) for i in rest]),
                        "loso": value(t, m, others(j), j, k),
                        "loso_seen": np.nanmean([value(t, m, others(i), j, k) for i in rest]),
                        "pooled": value(t, m, "pooled", j, k)}
                rows += [{"model": m, "metric": k, "stock": j, "condition": c, "value": v} for c, v in vals.items()]
    return pd.DataFrame(rows)


def cond_series(cond, model, metric, condition):
    c = cond[(cond["model"] == model) & (cond["metric"] == metric) & (cond["condition"] == condition)]
    return c.set_index("stock")["value"].reindex(list(STOCKS))


def matrices(t):
    """Train x test matrices: rows 1-5 = trained on that stock, 'LOSO' = trained on the other four (each cell
    is the held-out stock itself), 'pooled' = trained on all five."""
    rows = []
    for m in MODELS:
        for k in METRICS:
            for train in (*STOCKS, "LOSO", "pooled"):
                cells = {}
                for j in STOCKS:
                    tr = others(j) if train == "LOSO" else train
                    cells[f"Test stock {j}"] = value(t, m, tr, j, k)
                rows.append({"model": m, "metric": SHORT[k], "trained on": train, **cells})
    return pd.DataFrame(rows)


def _test(a, b):
    d = (a - b).to_numpy()
    ok = ~np.isnan(d)
    d = d[ok]
    if len(d) < 2:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, wins=0, n=len(d), t_p=np.nan, w_p=np.nan, diffs=d)
    return dict(mean=d.mean(), lo=d.min(), hi=d.max(), wins=int((d > 0).sum()), n=len(d),
                t_p=stats.ttest_rel(a.to_numpy()[ok], b.to_numpy()[ok]).pvalue,
                w_p=stats.wilcoxon(d).pvalue if (d != 0).any() else np.nan, diffs=d)


WITHIN = (("loso_seen", "loso", "seen − unseen, 4 training stocks",
           "cost of never seeing the stock at equal training data (cleanest test)"),
          ("pooled", "loso", "all five − other four", "cost of never seeing the stock (5 vs 4 training stocks)"),
          ("own", "cross", "own stock − one other stock", "cost of never seeing the stock (1 training stock)"),
          ("loso", "own", "other four − own stock only", "can four other stocks replace the stock's own data?"))
BETWEEN = (("CNN", "OFI-cks"), ("MLP", "OFI-cks"), ("CNN", "MLP"))


def tests(cond):
    rows = []
    for k in METRICS:
        for m in MODELS:
            for a, b, name, meaning in WITHIN:
                r = _test(cond_series(cond, m, k, a), cond_series(cond, m, k, b))
                rows.append({"metric": SHORT[k], "comparison": f"{LABELS[m]}: {name}", "meaning": meaning,
                             "kind": "within", "model": m, **{x: r[x] for x in r if x != "diffs"}})
        for m1, m2 in BETWEEN:
            drop = {m: cond_series(cond, m, k, "loso_seen") - cond_series(cond, m, k, "loso") for m in (m1, m2)}
            r = _test(drop[m1], drop[m2])
            rows.append({"metric": SHORT[k], "comparison": f"transfer cost {LABELS[m1]} − {LABELS[m2]}",
                         "meaning": f"does {LABELS[m1]} lose more than {LABELS[m2]} on an unseen stock? (> 0 = yes)",
                         "kind": "between", "model": f"{m1}-{m2}", **{x: r[x] for x in r if x != "diffs"}})
    return pd.DataFrame(rows)


def test_diffs(cond, row, metric):
    if row["kind"] == "within":
        a, b = next((a, b) for a, b, n, _ in WITHIN if row["comparison"].endswith(n))
        return (cond_series(cond, row["model"], metric, a) - cond_series(cond, row["model"], metric, b)).to_numpy()
    m1, m2 = row["model"].split("-", 1)
    d = {m: cond_series(cond, m, metric, "loso_seen") - cond_series(cond, m, metric, "loso") for m in (m1, m2)}
    return (d[m1] - d[m2]).to_numpy()


# ================================================================ figures
def fig_matrices(mat, base, out, plt):
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.2, w_pad=0.1)
    rows = [f"Stock {s}" for s in STOCKS] + ["Other four (LOSO)", "All five (pooled)"]
    for r, k in enumerate((F1, MCC)):
        block = mat[mat["metric"] == SHORT[k]]
        values = {m: block[block["model"] == m].iloc[:, 3:].to_numpy(dtype=float) for m in MODELS}
        lo = np.nanmin([np.nanmin(v) for v in values.values()])
        hi = np.nanmax([np.nanmax(v) for v in values.values()])
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            v = values[m]
            shade = 0.08 + 0.84 * (v - lo) / (hi - lo)
            texts = [[fmt(x, digits=DIGITS[k]) for x in row] for row in v]
            r1._heatmap(ax, shade, texts, rows, [f"Stock {s}" for s in STOCKS], row_sep=5)
            for i in range(5):              # seen cells: the diagonal of the single-stock block
                ax.add_patch(Rectangle((i - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor=INK, linewidth=1.6))
            ax.set_title(f"{LABELS[m]} · {SHORT[k]}", pad=8)
            ax.set_xlabel("Test stock", color=INK2)
            ax.xaxis.set_label_position("top")
            if c == 0:
                ax.set_ylabel("Trained on", color=INK2)
            else:
                ax.set_yticklabels([])
    _save(fig, plt, out, "fig1_transfer_matrices.png", "Train on one set of stocks, test on each stock",
          "Rows 1-5: trained on that stock only (outlined diagonal = seen, the rest = unseen). LOSO row: trained on "
          "the other four, tested on the held-out stock (unseen). Pooled row: trained on all five (seen). "
          "Same colour scale across models; darker = better.")


def _cond_marker(ax, x, y, c, size=8.5, label=None):
    s = COND_STYLE[c]
    ax.plot(x, y, s["marker"], markersize=size, color=s["color"], markerfacecolor=s["color"] if s["filled"] else SURFACE,
            markeredgewidth=2, zorder=3, linestyle="none", label=label)


def fig_conditions(cond, base, out, plt):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.15)
    offsets = dict(zip(CONDITIONS, (0.3, 0.15, 0.0, -0.15, -0.3)))
    for ax, k in zip(axes.flat, FIG_METRICS):
        _style(ax, grid="x")
        for i, m in enumerate(MODELS):
            y = len(MODELS) - 1 - i
            means = {c: cond_series(cond, m, k, c).mean() for c in CONDITIONS}
            ax.plot([min(means.values()), max(means.values())], [y, y], color=GRID, linewidth=2, zorder=1)
            for c in CONDITIONS:
                _cond_marker(ax, means[c], y + offsets[c], c, label=COND_LABEL[c] if i == 0 else None)
                ax.annotate(fmt(means[c], digits=DIGITS[k]), (means[c], y + offsets[c]), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK2)
        if base and k in (F1, MCC):
            ref = np.mean([base["stock"][s][k] for s in STOCKS])
            ax.axvline(ref, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
            ax.annotate("last-move baseline\n(needs no training)", (ref, len(MODELS) - 0.55), ha="right",
                        xytext=(-4, 0), textcoords="offset points", fontsize=8, color=INK2, va="top")
        ax.set_yticks(range(len(MODELS)), [LABELS[m] for m in reversed(MODELS)])
        ax.set_ylim(-0.55, len(MODELS) - 0.45)
        ax.margins(x=0.12)
        ax.set_title(SHORT[k])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9.5, handletextpad=0.4)
    _save(fig, plt, out, "fig2_conditions.png", "What changes when the test stock was never seen?",
          "Mean over the five test stocks (and over seeds). Light = one training stock, dark = four or five; "
          "filled = the test stock was in training, hollow = it was not.")


def fig_loso(cond, out, plt):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), layout="constrained", sharex="row")
    fig.get_layout_engine().set(h_pad=0.2)
    offsets = {"loso_seen": 0.14, "loso": -0.14}
    for r, k in enumerate((F1, MCC)):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            _style(ax, grid="x")
            seen, unseen = cond_series(cond, m, k, "loso_seen"), cond_series(cond, m, k, "loso")
            for i, s in enumerate(STOCKS):
                y = len(STOCKS) - 1 - i
                ax.plot([seen[s], unseen[s]], [y + offsets["loso_seen"], y + offsets["loso"]], color=GRID,
                        linewidth=2, zorder=1)
                for cname, v in (("loso_seen", seen[s]), ("loso", unseen[s])):
                    _cond_marker(ax, v, y + offsets[cname], cname, size=8,
                                 label=COND_LABEL[cname] if (i == 0 and r == 0 and c == 0) else None)
                    ax.annotate(fmt(v, digits=DIGITS[k]), (v, y + offsets[cname]), xytext=(8, 0),
                                textcoords="offset points", va="center", fontsize=8, color=INK2)
            ax.set_yticks(range(len(STOCKS)), [f"Stock {s}" for s in reversed(STOCKS)])
            ax.set_ylim(-0.55, len(STOCKS) - 0.45)
            ax.margins(x=0.14)
            d = (seen - unseen).mean()
            ax.set_title(f"{LABELS[m]} · {SHORT[k]}   (mean drop {d:+.{DIGITS[k]}f})", fontsize=10.5)
            if c:
                ax.set_yticklabels([])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=9.5)
    _save(fig, plt, out, "fig3_loso_per_stock.png", "Seen vs unseen, stock by stock",
          "Same amount of training data (four stocks): each stock scored by the LOSO models that trained on it "
          "(filled, mean of the four) and by the one that held it out (hollow). A short link = it transfers.")


def fig_costs(cond, tst, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.6), layout="constrained")
    for ax, k in zip(axes, (F1, MCC)):
        t = tst[tst["metric"] == SHORT[k]].reset_index(drop=True)
        _style(ax, grid="x")
        n = len(t)
        for i, r in t.iterrows():
            y = n - 1 - i
            d = test_diffs(cond, r, k)
            d = d[~np.isnan(d)]
            ax.plot([d.min(), d.max()], [y, y], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
            ax.scatter(d, np.full(len(d), y), s=24, color=MUTED, zorder=2, linewidths=0,
                       label="one test stock" if i == 0 else None)
            ax.scatter([r["mean"]], [y], s=75, marker="D", color="#2a78d6", edgecolors=SURFACE, linewidths=1.5,
                       zorder=3, label="mean over the 5 stocks" if i == 0 else None)
            ax.annotate(f"{r['mean']:+.{DIGITS[k]}f}   {r['wins']}/5 > 0, p = {r['w_p']:.2f}",
                        (max(d.max(), r["mean"]), y), xytext=(10, 0), textcoords="offset points", va="center",
                        color=INK2, fontsize=8.5)
        for b in range(1, len(MODELS) + 1):
            ax.axhline(n - len(WITHIN) * b - 0.5, color=GRID, linewidth=1)
        ax.axvline(0, color=INK2, linewidth=1, zorder=1)
        ax.set_yticks(range(n), list(t["comparison"][::-1]), fontsize=9)
        ax.set_ylim(-0.6, n - 0.4)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.6 * (hi - lo))
        ax.set_title(f"{SHORT[k]} difference", pad=26)
    axes[1].set_yticklabels([])
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0, 1, 0.1), ncol=2, borderaxespad=0)
    _save(fig, plt, out, "fig4_transfer_costs.png", "How much does an unseen stock cost each model?",
          "Right of 0 = the first term is larger. Grey = each test stock, blue = mean; p = Wilcoxon signed-rank over "
          "the 5 stocks (smallest possible p = 0.0625). Bottom block: one model's cost minus another's.")


# ================================================================ the answer
def write_answer(cond, tst, seeds, base, out):
    L = ["# RQ2 - answer from the saved results", "",
         "Default setting (N = 10, T = 100, h = 10, class-weighted CE, normalisation fitted on the training stocks "
         "only), test days 9-10, scored on each test stock; values are means over the 5 test stocks and over seeds. "
         f"Seeds - {seeds}. OFI + LR uses the CKS features.", "",
         "## 1. Seen vs unseen stocks", "",
         "| Model | Metric | Own stock only (seen) | One other stock (unseen) | Four others (unseen) | "
         "Four incl. it (seen) | All five (seen) |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for k in (F1, MCC, DAUC):
            L.append(f"| {LABELS[m]} | {SHORT[k]} | " + " | ".join(
                fmt(cond_series(cond, m, k, c).mean(), digits=DIGITS[k]) for c in CONDITIONS) + " |")
    if base:
        L.append(f"| Last-move baseline (no training) | {SHORT[F1]} | " +
                 " | ".join([fmt(np.mean([base['stock'][s][F1] for s in STOCKS]))] * 5) + " |")
    L += ["", "## 2. The cost of an unseen stock (paired over the 5 test stocks)", ""]
    for k in (F1, MCC):
        for _, r in tst[(tst["metric"] == SHORT[k])].iterrows():
            L.append(f"- {SHORT[k]}, {r['comparison']}: {r['mean']:+.{DIGITS[k]}f} (range {r['lo']:+.{DIGITS[k]}f} "
                     f"to {r['hi']:+.{DIGITS[k]}f}; > 0 on {r['wins']}/5 stocks; Wilcoxon p = {r['w_p']:.3f}, "
                     f"paired t p = {r['t_p']:.3f}) - {r['meaning']}.")
        L.append("")
    for m in MODELS:
        seen, unseen = cond_series(cond, m, F1, "loso_seen"), cond_series(cond, m, F1, "loso")
        worst = (unseen / seen).idxmin()
        L.append(f"- {LABELS[m]} keeps {100 * (unseen / seen).mean():.1f}% of its seen-stock macro-F1 on an unseen "
                 f"stock at equal training data (worst: stock {worst}, {100 * (unseen / seen).min():.1f}%).")
        own_mcc = cond_series(cond, m, MCC, "own").mean()
        if own_mcc < 0.05:
            L.append(f"  - Caution: {LABELS[m]} trained on a single stock did not learn (MCC {own_mcc:.3f} even on its "
                     "own stock), so its single-stock rows (own / one other stock) say nothing about transfer.")
    L += ["", "Five test stocks allow at most p = 0.0625 (Wilcoxon); read the size, the stock wins and the range "
          "together. CNN single-stock transfer runs are seed 0 only. Full tables: rq2_conditions.csv, "
          "rq2_matrices.csv, rq2_tests.csv."]
    text = "\n".join(L) + "\n"
    (out / "rq2_answer.md").write_text(text, encoding="utf-8")
    return text


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description="RQ2 (transfer to unseen stocks) from the saved results.")
    ap.add_argument("--root", type=Path, default=None,
                    help="folder with ofi_results/, mlp_results/, cnn_results/ (default: results/, server_results/ "
                         "or the current folder)")
    ap.add_argument("--out", type=Path, default=Path("rq2_results"))
    a = ap.parse_args()
    root = a.root or next((p for p in (Path("results"), Path("server_results")) if p.exists()), Path("."))
    a.out.mkdir(parents=True, exist_ok=True)

    df = pd.concat([d for d in (load_ofi(root), load_mlp(root), load_cnn(root)) if len(d)], ignore_index=True)
    if df.empty:
        raise SystemExit(f"No results found under {root.resolve()}")
    df["kind"] = df["train"].map(kind_of)
    df = df[df["kind"].notna()]
    t = seed_means(df)
    seeds = "; ".join(f"{LABELS[m]}: " + ", ".join(
        f"{kind} {int(t[(t['model'] == m) & (t['train'].map(kind_of) == kind)]['seeds'].min())}"
        for kind in ("pooled", "transfer", "loso") if len(t[(t['model'] == m) & (t['train'].map(kind_of) == kind)]))
        for m in MODELS if m in set(t["model"]))
    print("Runs per model (seeds):", seeds)

    cond = conditions(t)
    cond.assign(metric=cond["metric"].map(SHORT)).to_csv(a.out / "rq2_conditions.csv", index=False, float_format="%.4f")
    mat = matrices(t)
    mat.to_csv(a.out / "rq2_matrices.csv", index=False, float_format="%.4f")
    tst = tests(cond)
    tst.to_csv(a.out / "rq2_tests.csv", index=False, float_format="%.4f")

    _, _, base = r1.load_cnn(root)          # last-move baseline per stock (needs no training)
    print("\nFigures")
    plt = r1._plt()
    fig_matrices(mat, base, a.out, plt)
    fig_conditions(cond, base, a.out, plt)
    fig_loso(cond, a.out, plt)
    fig_costs(cond, tst, a.out, plt)
    text = write_answer(cond, tst, seeds, base, a.out)
    print("\n" + text)
    print(f"Saved to {a.out.resolve()}")


if __name__ == "__main__":
    main()
