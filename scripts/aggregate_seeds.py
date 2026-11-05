"""Aggregate per-seed results into mean +/- std tables (sample std, ddof=1).

Run from the project root:  python scripts/aggregate_seeds.py
Reads the original runs (results/, deeplob_captum_bundle/) and the multi-seed server runs
(results/seeds_server/). Writes results/tables/seed_aggregate/*.csv and a combined seed_aggregate.md.
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SRV = [R / "seeds_server" / "seeds", R / "seeds_server" / "seeds_extra"]
OUT = R / "tables" / "seed_aggregate"
OUT.mkdir(parents=True, exist_ok=True)


def seed_of(path):
    m = re.search(r"_s(\d+)(?:_h\d+)?$", path.name)
    return int(m.group(1)) if m else None


def srv_dirs(prefix):
    return sorted(d for base in SRV for d in base.glob(prefix + "*") if d.is_dir())


def load(files):
    """files: list of (csv path, fallback seed). Adds a 'seed' column when missing."""
    frames = []
    for p, s in files:
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if "seed" not in d.columns:
            d["seed"] = s
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def agg(df, keys, metrics, name):
    if df.empty:
        print(f"[skip] {name}: no data")
        return None
    metrics = [m for m in metrics if m in df.columns]
    g = df.groupby(keys, dropna=False)
    out = g[metrics].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "n_seeds", g["seed"].nunique())
    out.insert(1, "seeds", g["seed"].apply(lambda s: ",".join(str(int(x)) for x in sorted(s.unique()))))
    out = out.reset_index()
    out.to_csv(OUT / f"{name}.csv", index=False)
    print(f"[ok] {name}: {len(out)} rows")
    return out


tables = {}

# 1. Setup 2 (DeepLOB, FI-2010): per-horizon. Per-horizon dirs hold one row each (merged dirs are overwritten).
files = [(ROOT / "deeplob_captum_bundle/setup2_results/setup2_results.csv", 123)]
files += [(d / "setup2_results.csv", seed_of(d)) for d in srv_dirs("setup2_s") if re.search(r"_h\d+$", d.name)]
df = load(files).rename(columns={"horizon_ticks": "horizon"})
tables["setup2"] = agg(df, ["horizon"], ["accuracy", "f1_macro", "balanced_accuracy", "cross_entropy_loss"], "setup2_deeplob")

# 2. Leave-one-stock-out (Q2): per seed split into same-stock vs cross-stock means, then over seeds.
files = [(ROOT / "deeplob_captum_bundle/q2_fi2010_results/pairwise_transfer_long.csv", 123)]
files += [(d / "pairwise_transfer_long.csv", seed_of(d)) for d in srv_dirs("q2_fi2010_s")]
df = load(files)
if not df.empty:
    df["kind"] = df["is_same_stock"].map({True: "same_stock", False: "cross_stock"})
    per_seed = df.groupby(["seed", "kind"])[["accuracy", "balanced_accuracy", "macro_f1", "nll"]].mean().reset_index()
    tables["q2"] = agg(per_seed, ["kind"], ["accuracy", "balanced_accuracy", "macro_f1", "nll"], "q2_loso_same_vs_cross")

# 3. LOBSTER transfer (summary rows are already means over tickers). The original seed-42 run predates the
# input_scaling column (different protocol), so only the server seeds 43-45 are aggregated.
files = [(d / "lobster_transfer_combined_summary.csv", None) for d in srv_dirs("lobster_s")]
frames = []
for p, s in files:
    if p.exists():
        d = pd.read_csv(p)
        d["seed"] = s if s is not None else int(re.search(r"lobster_s(\d+)", str(p)).group(1))
        frames.append(d)
df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
tables["lobster"] = agg(
    df, ["experiment", "input_scaling", "label_protocol", "horizon", "model"],
    ["accuracy_mean", "macro_f1_mean", "mcc_mean", "balanced_accuracy_mean"], "lobster_transfer")

# 4. RQ3 threshold q (train-norm and released-norm h=10), 5. horizon k, 6. class balance, 7. released horizon.
def rq3(orig, prefix, fname):
    return load([(R / orig / fname, 1234)] + [(d / fname, seed_of(d)) for d in srv_dirs(prefix)])


M = ["test_accuracy", "test_macro_f1", "test_mcc"]
df = rq3("rq3_local", "threshold_q_s", "summary.csv")
tables["q"] = agg(df, ["q", "q_interpretation"], M, "rq3_threshold_q_train_norm")
df = rq3("rq3_q_h10_released_local", "threshold_q_h10_released_s", "summary.csv")
tables["q_rel"] = agg(df, ["q", "q_interpretation"], M, "rq3_threshold_q_h10_released_norm")
df = rq3("rq3_horizon_local", "horizon_k_s", "summary.csv")
tables["k"] = agg(df, ["k", "h"], M, "rq3_horizon_k")
df = rq3("rq3_released_horizon_local", "released_horizon_s", "summary.csv")
tables["rel"] = agg(df, ["horizon_events"], M, "rq3_released_horizon")
df = rq3("class_balance_sensitivity", "class_balance_s", "comparison.csv")
tables["cb"] = agg(df, ["condition"], ["macro_f1", "mcc", "balanced_accuracy", "accuracy"], "class_balance")


def md(df, name):
    cols = [c for c in df.columns if c.endswith("_mean")]
    lines = [f"### {name}", ""]
    key = [c for c in df.columns if c not in ("seeds",) and not c.endswith(("_mean", "_std")) and c != "n_seeds"]
    head = key + ["n_seeds"] + [c[:-5] for c in cols]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        cells = [str(r[k]) for k in key] + [str(int(r["n_seeds"]))]
        cells += [f"{r[c]:.4f} ± {r[c[:-5] + '_std']:.4f}" if pd.notna(r[c[:-5] + "_std"]) else f"{r[c]:.4f}" for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


with open(OUT / "seed_aggregate.md", "w", encoding="utf-8") as f:
    f.write("# Multi-seed aggregate (mean ± sample std over seeds)\n\n")
    for name, t in tables.items():
        if t is not None:
            f.write(md(t, name) + "\n")
print("wrote", OUT)
