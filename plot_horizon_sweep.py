#!/usr/bin/env python3
"""Plot test macro-F1 and MCC vs forecast horizon h for the all-past label with k=10.

Reads each horizon's summary.csv (row k==10) and writes results/rq3_horizon_sweep_k10/{horizon_sweep_k10.csv,.png}.
Defaults point at the existing h=50 run and the new h=10/20/100 runs from run_rq3_horizon_local.py.
    python plot_horizon_sweep.py
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
K = 10
SOURCES = {10: RES / "rq3_horizon_h10_k10_local", 20: RES / "rq3_horizon_h20_k10_local",
           50: RES / "rq3_horizon_local", 100: RES / "rq3_horizon_h100_k10_local"}

rows = []
for h, d in SOURCES.items():
    f = d / "summary.csv"
    if not f.exists():
        raise SystemExit(f"missing {f} (run h={h} first)")
    df = pd.read_csv(f)
    r = df[(df["k"] == K) & (df["h"] == h)]
    if len(r) != 1:
        raise SystemExit(f"{f}: expected exactly one row with k={K}, h={h}, got {len(r)}")
    r = r.iloc[0]
    rows.append({"h": h, "k": K, "test_macro_f1": r["test_macro_f1"], "test_mcc": r["test_mcc"],
                 "best_epoch": r["best_epoch"], "seed": r["seed"], "source": str(d.relative_to(ROOT))})
out = pd.DataFrame(rows)
if out["seed"].nunique() != 1:
    print("WARNING: seeds differ across runs:", out["seed"].tolist())
dest = RES / "rq3_horizon_sweep_k10"
dest.mkdir(exist_ok=True)
out.to_csv(dest / "horizon_sweep_k10.csv", index=False)

fig, a = plt.subplots(figsize=(6.5, 4.5))
for col, label, c in (("test_macro_f1", "Test macro-F1", "tab:blue"), ("test_mcc", "Test MCC", "tab:orange")):
    a.plot(out["h"], out[col], marker="o", color=c, label=label)
    for x, y in zip(out["h"], out[col]):
        a.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=c)
a.set(title="Test macro-F1 and MCC vs horizon (all-past, k=q=10)", xlabel="forecast horizon h (rows ahead)",
      ylabel="score")
a.set_xticks(list(out["h"])); a.grid(alpha=0.25); a.legend()
fig.tight_layout(); fig.savefig(dest / "horizon_sweep_k10.png", dpi=170)
print(out.to_string(index=False)); print("saved", dest)
