"""Build the report tables for the DeepLOB sensitivity grid and the leave-one-stock-out runs.

Reads results/grid_backup_<date>/ (66 grid runs, weighted vs plain loss, 3 seeds) and results/loso_backup_<date>/
(5 held-out stocks x 3 seeds) and writes CSV + Markdown into results/tables/.

    python scripts/build_grid_tables.py --grid results/grid_backup_2026-11-08 --loso results/loso_backup_2026-11-08

If a tag has two finished runs (it ran on both machines), the first one in sorted order is used.
Metrics are pooled over the day-9 and day-10 test splits (sum of the two confusion matrices, same as aggregate_grid.py),
mean +- std over seeds.
"""
import argparse
import csv
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAG = re.compile(r"h(\d+)_L(\d+)_T(\d+)_(weighted|plain)_s(\d+)$")


def pooled(d):
    """Accuracy, macro-F1 and multi-class MCC from the summed day-9 and day-10 confusion matrices."""
    C = np.array(d["test"]["day9"]["confusion"], float) + np.array(d["test"]["day10"]["confusion"], float)
    tp = np.diag(C)
    rec = tp / C.sum(1)
    pre = tp / np.maximum(C.sum(0), 1)
    f1 = np.where(pre + rec > 0, 2 * pre * rec / np.maximum(pre + rec, 1e-12), 0.0)
    n = C.sum()
    num = tp.sum() * n - (C.sum(0) * C.sum(1)).sum()
    den = np.sqrt((n ** 2 - (C.sum(0) ** 2).sum()) * (n ** 2 - (C.sum(1) ** 2).sum()))
    return tp.sum() / n, f1.mean(), num / den


def ms(v):
    return f"{st.mean(v):.3f} ± {st.pstdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def load_grid(grid_dir):
    runs = []
    for tag_dir in sorted(p for p in grid_dir.iterdir() if p.is_dir() and TAG.match(p.name)):
        files = sorted(tag_dir.glob("*/metrics.json"))
        if not files:
            continue
        d = json.loads(files[0].read_text())
        h, L, T, loss, seed = TAG.match(tag_dir.name).groups()
        hist = d["history"]
        best = max(hist, key=lambda x: x["val_macro_f1"])["epoch"]
        acc, f1, mcc = pooled(d)
        runs.append({"tag": tag_dir.name, "horizon": int(h), "levels": int(L), "window": int(T), "loss": loss,
                     "seed": int(seed), "epochs_run": len(hist), "best_epoch": best, "hit_epoch_cap": len(hist) >= d["config"]["epochs"],
                     "accuracy": acc, "macro_f1": f1, "mcc": mcc})
    return runs


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--loso", required=True)
    ap.add_argument("--loso-norm", default=None, help="per-stock normalised LOSO folder (run_loso_norm.py output)")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    runs = load_grid(ROOT / a.grid)
    write_csv(out / "grid_runs.csv", runs)
    by = defaultdict(list)
    for r in runs:
        by[(r["horizon"], r["levels"], r["window"], r["loss"])].append(r)

    summary = []
    for (h, L, T, loss), v in sorted(by.items()):
        summary.append({"horizon": h, "levels": L, "window": T, "loss": loss, "n_seeds": len(v),
                        "macro_f1": ms([x["macro_f1"] for x in v]), "accuracy": ms([x["accuracy"] for x in v]),
                        "mcc": ms([x["mcc"] for x in v]), "epochs_run_mean": round(st.mean(x["epochs_run"] for x in v), 1),
                        "best_epoch_mean": round(st.mean(x["best_epoch"] for x in v), 1),
                        "runs_at_epoch_cap": sum(x["hit_epoch_cap"] for x in v)})
    write_csv(out / "grid_summary.csv", summary)

    def pivot(title, keyfn, label, filt):
        rows = []
        keys = sorted({keyfn(k) for k in by if filt(k)})
        for key in keys:
            cells = []
            for loss in ("weighted", "plain"):
                v = [x for k, vs in by.items() if filt(k) and keyfn(k) == key and k[3] == loss for x in vs]
                cells.append(ms([x["macro_f1"] for x in v]) + f" (n={len(v)})" if v else "-")
            rows.append([key] + cells)
        return f"### {title}\n\n" + md_table([label, "Weighted CE, macro-F1", "Plain CE, macro-F1"], rows)

    md = ["# DeepLOB sensitivity grid (day 9 + day 10 test pooled, mean ± std over seeds)\n",
          "Protocol: released z-score files, batch 64, lr 1e-4, up to 20 epochs, patience 5 on validation macro-F1.\n",
          pivot("Depth (levels), h=10, T=100", lambda k: k[1], "Levels", lambda k: k[0] == 10 and k[2] == 100),
          pivot("History window T, h=10, L=10", lambda k: k[2], "T", lambda k: k[0] == 10 and k[1] == 10),
          pivot("Horizon h, L=10, T=100", lambda k: k[0], "Horizon (events)", lambda k: k[1] == 10 and k[2] == 100)]
    (out / "grid_summary.md").write_text("\n\n".join(md) + "\n")

    loso = []
    for f in sorted((ROOT / a.loso).glob("fold*/result.json")):
        d = json.loads(f.read_text())
        loso.append({k: d[k] for k in ("held_out_stock", "seed", "n_train", "n_test", "accuracy", "balanced_accuracy", "macro_f1",
                                       "nll", "best_epoch", "minutes")})
    write_csv(out / "loso_runs.csv", loso)
    lb = defaultdict(list)
    for r in loso:
        lb[r["held_out_stock"]].append(r)
    rows = [[s, len(v), ms([x["accuracy"] for x in v]), ms([x["balanced_accuracy"] for x in v]), ms([x["macro_f1"] for x in v]),
             ms([x["nll"] for x in v])] for s, v in sorted(lb.items())]
    allv = [r for v in lb.values() for r in v]
    rows.append(["all", len(allv), ms([x["accuracy"] for x in allv]), ms([x["balanced_accuracy"] for x in allv]),
                 ms([x["macro_f1"] for x in allv]), ms([x["nll"] for x in allv])])
    (out / "loso_summary.md").write_text("# Leave-one-stock-out (train and validate on 4 stocks, test on the 5th)\n\n" +
                                         md_table(["Held-out stock", "Seeds", "Accuracy", "Balanced acc.", "Macro-F1", "NLL"], rows) + "\n")
    if a.loso_norm:
        def per_stock(d):
            g = defaultdict(list)
            for f in sorted((ROOT / d).glob("fold*/result.json")):
                r = json.loads(f.read_text())
                g[r["held_out_stock"]].append(r)
            return g
        old, new = per_stock(a.loso), per_stock(a.loso_norm)
        rows = [[s, ms([x["accuracy"] for x in old[s]]), ms([x["accuracy"] for x in new[s]]),
                 ms([x["macro_f1"] for x in old[s]]), ms([x["macro_f1"] for x in new[s]])] for s in sorted(new)]
        (out / "loso_norm_comparison.md").write_text(
            "# LOSO: DecPre inputs vs per-stock normalised inputs (mean ± std over seeds)\n\n" +
            md_table(["Held-out stock", "Acc. original", "Acc. per-stock norm", "Macro-F1 original", "Macro-F1 per-stock norm"], rows) + "\n")
    diag = sorted((ROOT / "results/loso_diag").glob("fold*/diagnose.json"))
    if diag:
        rows = []
        for f in diag:
            d = json.loads(f.read_text())
            t, v, fs = d["test_heldout"], d["val_train_stocks"], d["feature_shift"]
            rows.append([d["fold"], d["seed"], f"{t['accuracy']:.3f}", t["true_fraction"], t["predicted_fraction"], t["recall_per_class"],
                         f"{v['accuracy']:.3f}", f"{fs['mean_abs_shift_in_train_std']:.2f}", f"{fs['std_ratio_test_over_train_median']:.2f}"])
        (out / "loso_diagnostics.md").write_text(
            "# LOSO diagnostics (retrained folds, classes: down / flat / up)\n\n" +
            md_table(["Held-out stock", "Seed", "Test acc.", "True mix", "Predicted mix", "Recall per class", "Val acc. (4 train stocks)",
                      "Mean feature shift (train std)", "Test/train std ratio"], rows) + "\n")
    print(f"grid runs {len(runs)}, settings {len(summary)}, loso runs {len(loso)} -> {out}")


if __name__ == "__main__":
    main()
