"""Permutation occlusion on the trained CNN checkpoints (no training): python scripts/occlusion_cnn.py

Which LOB levels and which part of the lookback window does each trained full-input model (10 levels, T = 100)
rely on, per horizon? For every checkpoint in results/cnn_aiganesh/h*_L10_T100_wce_s*/ and every evaluation
split, a group of input cells is replaced by the same cells of *another, randomly drawn window* of the same split
(permutation importance: the replaced values keep their real distribution and their within-window time
structure). The drop in macro-F1 / MCC / accuracy against the unperturbed model is the group's importance.

Groups (levels are 1-based, lag 0 = the newest snapshot of the window):
  level_k        the 4 columns of level k                       (marginal importance of one level)
  levels_top_k   levels k+1..10 perturbed, i.e. only top k kept (what a k-level model could see)
  side_ask/bid, field_price/volume                               (all levels)
  lag_a-b        the snapshots with lag a..b                    (marginal importance of one time block)
  history_last_t snapshots with lag >= t perturbed, i.e. only the last t kept (what a T = t model could see)

Splits: val (day 8) is the one to choose cutoffs on; day9 / day10 (test) are reported, never used to choose.
Every group of one repeat uses the same donor windows, so differences between groups are not donor noise.

Writes results/cnn_occlusion/occlusion_raw.csv (one row per checkpoint, split, repeat, group),
occlusion_summary.csv (mean and std over seeds and repeats, test = days 9 and 10 averaged) and figures.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.cnn import LOBCNN  # noqa: E402
from lobrl.data import get_fi2010  # noqa: E402
from lobrl.metrics import classification_scores  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "cnn_aiganesh"
OUT = ROOT / "results" / "cnn_occlusion"
LEVELS, T = 10, 100
FIELDS = ("ask_price", "ask_volume", "bid_price", "bid_volume")   # column order inside a level
METRICS = ("macro_f1", "mcc", "accuracy")


def groups():
    """{name: (T, 4L) bool mask of the cells to perturb}."""
    def cols(levels=range(1, LEVELS + 1), fields=FIELDS):
        m = torch.zeros(T, 4 * LEVELS, dtype=torch.bool)
        for lv in levels:
            for f in fields:
                m[:, 4 * (lv - 1) + FIELDS.index(f)] = True
        return m

    def lags(lo, hi):                       # lags lo..hi inclusive; row T-1 is lag 0
        m = torch.zeros(T, 4 * LEVELS, dtype=torch.bool)
        m[T - 1 - hi:T - lo] = True
        return m

    g = {f"level_{k}": cols([k]) for k in range(1, LEVELS + 1)}           # (dict.update: server has Python 3.8)
    g.update({f"levels_top_{k}": cols(range(k + 1, LEVELS + 1)) for k in (1, 2, 3, 5, 7)})
    g.update({"side_ask": cols(fields=FIELDS[:2]), "side_bid": cols(fields=FIELDS[2:]),
              "field_price": cols(fields=FIELDS[0::2]), "field_volume": cols(fields=FIELDS[1::2])})
    g.update({f"lag_{a}-{a + 9}": lags(a, a + 9) for a in range(0, T, 10)})
    g.update({f"history_last_{t}": lags(t, T - 1) for t in (1, 5, 10, 20, 50)})
    g["all"] = torch.ones(T, 4 * LEVELS, dtype=torch.bool)   # sanity check: should fall to ~chance
    return g


HEAT_LAGS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 14), (15, 19), (20, 29), (30, 49), (50, 99))


def heatmap_groups():
    """{cell_L<k>_lag<a>-<b>: mask} - one level x one lag block per group (10 x 10 = 100 groups), for the
    level x lookback importance heatmap; lag blocks are finer near the prediction time."""
    g = {}
    for lv in range(1, LEVELS + 1):
        for a, b in HEAT_LAGS:
            m = torch.zeros(T, 4 * LEVELS, dtype=torch.bool)
            m[T - 1 - b:T - a, 4 * (lv - 1):4 * lv] = True
            g[f"cell_L{lv}_lag{a}-{b}"] = m
    g["all"] = torch.ones(T, 4 * LEVELS, dtype=torch.bool)
    return g


def load_model(run_dir, device):
    """Model from run_dir/best.pt + metrics.json (works with the server's lobrl, which has no load_checkpoint)."""
    c = json.loads((run_dir / "metrics.json").read_text())["config"]
    assert (c["levels"], c["history"], c.get("norm", "train")) == (LEVELS, T, "train"), run_dir
    model = LOBCNN(c["levels"], c.get("pad_time", False), c["channels"]).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def occlude(model, ds, masks, repeats, seed, device, batch=2048):
    """{(repeat, group): logits argmax} for one split; group 'none' is the unperturbed model."""
    x, y = ds.x.to(device), ds.y.numpy()
    ends = torch.as_tensor(ds.ends, device=device)
    offsets = torch.arange(-T + 1, 1, device=device)
    names = list(masks)
    stack = torch.stack([masks[n] for n in names]).to(device)            # (G, T, F)
    y_true = y[ds.ends]
    preds = {}
    clean = []
    for i in range(0, len(ends), batch):
        clean.append(model(x[ends[i:i + batch, None] + offsets].unsqueeze(1)).argmax(1).cpu())
    preds[(0, "none")] = torch.cat(clean).numpy()
    for r in range(repeats):
        gen = torch.Generator(device="cpu").manual_seed(seed + r)
        donor_idx = torch.randperm(len(ends), generator=gen).to(device)
        out = {n: [] for n in names}
        for i in range(0, len(ends), batch):
            xb = x[ends[i:i + batch, None] + offsets]                     # (B, T, F)
            db = x[ends[donor_idx[i:i + batch], None] + offsets]
            for g, n in enumerate(names):
                xp = torch.where(stack[g], db, xb)
                out[n].append(model(xp.unsqueeze(1)).argmax(1).cpu())
        for n in names:
            preds[(r, n)] = torch.cat(out[n]).numpy()
    return y_true, preds


def checkpoints(runs):
    pat = re.compile(rf"h(\d+)_L{LEVELS}_T{T}_wce_s(\d+)$")
    found = []
    for d in sorted(runs.iterdir()):
        m = pat.match(d.name)
        if m and (d / "best.pt").exists():
            found.append((int(m.group(1)), int(m.group(2)), d))
    return sorted(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--splits", nargs="+", default=["val", "day9", "day10"])
    ap.add_argument("--horizons", type=int, nargs="+", help="only these horizons")
    ap.add_argument("--limit", type=int, help="only the first N checkpoints (timing test)")
    ap.add_argument("--heatmap", action="store_true",
                    help="level x lag-block cells instead of the main groups (use another --out)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    masks = heatmap_groups() if args.heatmap else groups()

    ckpts = checkpoints(args.runs)
    if args.horizons:
        ckpts = [c for c in ckpts if c[0] in args.horizons]
    ckpts = ckpts[:args.limit]
    print(f"{len(ckpts)} checkpoints, {len(masks)} groups, {args.repeats} repeats, splits {args.splits}, {device}")

    raw_path = args.out / "occlusion_raw.csv"
    done = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    data_h = None
    for h, seed, d in ckpts:
        if len(done) and ((done.horizon == h) & (done.seed == seed)).any():
            print(f"skip h{h} s{seed} (already in {raw_path.name})")
            continue
        if data_h is None or data_h[0] != h:
            data_h = (h, get_fi2010(h, LEVELS, T, norm="train"))
        model = load_model(d, device)
        for split in args.splits:
            start = time.perf_counter()
            y, preds = occlude(model, data_h[1][split].dataset, masks, args.repeats, 1000 * seed + h, device)
            base = classification_scores(y, preds[(0, "none")])
            rows.append(dict(horizon=h, seed=seed, split=split, repeat=0, group="none",
                             **{m: base[m] for m in METRICS}, **{f"drop_{m}": 0.0 for m in METRICS}))
            for (r, g), p in preds.items():
                if g == "none":
                    continue
                s = classification_scores(y, p)
                rows.append(dict(horizon=h, seed=seed, split=split, repeat=r, group=g,
                                 **{m: s[m] for m in METRICS}, **{f"drop_{m}": base[m] - s[m] for m in METRICS}))
            print(f"h{h} s{seed} {split}: base F1 {base['macro_f1']:.4f}  ({time.perf_counter() - start:.0f}s)",
                  flush=True)
        pd.DataFrame(rows).to_csv(raw_path, index=False)      # checkpoint-level resume

    raw = pd.DataFrame(rows)
    summarize(raw, args.out)
    from plot_occlusion import plot_all, plot_heatmap   # noqa: E402  (same folder)
    plot_heatmap(args.out) if args.heatmap else plot_all(args.out)


def summarize(raw, out):
    """Mean/std over seeds x repeats; 'test' = days 9 and 10 averaged per (seed, repeat) first."""
    raw = raw.copy()
    test = raw[raw.split.isin(["day9", "day10"])].groupby(["horizon", "seed", "repeat", "group"], as_index=False) \
        .mean(numeric_only=True).assign(split="test")
    both = pd.concat([raw[raw.split == "val"], test])
    cols = list(METRICS) + [f"drop_{m}" for m in METRICS]
    s = both.groupby(["split", "horizon", "group"])[cols].agg(["mean", "std", "count"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().to_csv(out / "occlusion_summary.csv", index=False, float_format="%.5f")
    print("saved", out / "occlusion_summary.csv")
    (out / "groups.json").write_text(json.dumps({"levels": LEVELS, "T": T, "fields": FIELDS}, indent=1))


if __name__ == "__main__":
    main()
