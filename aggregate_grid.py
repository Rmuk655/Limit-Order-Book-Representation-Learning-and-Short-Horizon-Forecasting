"""Aggregate the DeepLOB grid: pooled day9+day10 test metrics per setting x loss, mean/std over seeds.

    python aggregate_grid.py [results/grid_backup_2026-11-08]

Pooled metrics come from the sum of the day9 and day10 confusion matrices. If a tag has two run folders
(ran on both machines), the first by folder name is used. Writes grid_summary.csv, grid_runs.csv and prints a table.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/grid_backup_2026-11-08")


def pooled(test):
    cm = np.array(test["day9"]["confusion"], float) + np.array(test["day10"]["confusion"], float)
    n = cm.sum()
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    t, p = cm.sum(1), cm.sum(0)
    mcc = (tp.sum() * n - (t * p).sum()) / np.sqrt((n**2 - (p**2).sum()) * (n**2 - (t**2).sum()))
    return dict(acc=tp.sum() / n, macro_f1=f1.mean(), mcc=mcc)


rows = []
for tagdir in sorted(p for p in root.iterdir() if p.is_dir()):
    ms = sorted(tagdir.glob("*/metrics.json"))
    if not ms:
        continue
    d = json.load(open(ms[0]))
    c = d["config"]
    rows.append(dict(tag=tagdir.name, h=c["horizon"], L=c["levels"], T=c["window"], loss="weighted" if c["class_weighted_loss"] else "plain",
                     seed=c["seed"], best_val_f1=max(e["val_macro_f1"] for e in d["history"]), epochs=len(d["history"]), **pooled(d["test"])))
df = pd.DataFrame(rows)
df.to_csv(root.parent / "grid_runs.csv", index=False)
g = df.groupby(["h", "L", "T", "loss"])[["acc", "macro_f1", "mcc"]].agg(["mean", "std"]).round(4)
g["n"] = df.groupby(["h", "L", "T", "loss"]).size()
g.to_csv(root.parent / "grid_summary.csv")
print(len(df), "runs")
pd.set_option("display.width", 200)
print(g.to_string())
