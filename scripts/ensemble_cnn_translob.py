"""CNN + TransLOB probability ensemble (no training): python scripts/ensemble_cnn_translob.py

For each horizon and seed s, the CNN run h*_L10_T100_wce_s<s> (results/cnn_aiganesh) is paired with the TransLOB run
translob_h*_L10_T100_wce_s<s> (results/translob). Ensemble probability:  p = (1 - w) * p_CNN + w * p_TransLOB.
  equal   : w = 0.5, nothing tuned
  tuned   : w in {0, 0.1, ..., 1} chosen on the validation day (day 8) macro-F1 of that seed pair; the test days
            are never looked at when choosing w
Test scores are computed per test day (9, 10) and averaged, exactly as for the single models; the single models are
re-scored here as a check against their metrics.json. DeepLOB (results/tables/grid_summary.md on main, same split and
test days, weighted CE) is included for reference.
Writes results/tables/ensemble_cnn_translob.csv and .md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lobrl.cnn import _on_device, _predict, load_checkpoint, scores  # noqa: E402
from lobrl.data import get_fi2010  # noqa: E402

RES = ROOT / "results"
HORIZONS, SEEDS = (10, 20, 30, 50, 100), (0, 1, 2)
SPLITS = ("val", "day9", "day10")
WEIGHTS = np.round(np.linspace(0, 1, 11), 1)
METRICS = ("macro_f1", "mcc", "accuracy", "roc_auc_ovr")
# DeepLOB, weighted CE, macro-F1 mean +- std over 3 seeds (results/tables/grid_summary.md on main, commit 91557c3)
DEEPLOB = {10: (0.704, 0.008), 20: (0.621, 0.004), 30: (0.693, 0.004), 50: (0.743, 0.002), 100: (0.745, 0.006)}
TABLES = RES / "tables"


def probabilities(run_dir, sets, device):
    model, _ = load_checkpoint(run_dir, device)
    return {k: torch.softmax(torch.as_tensor(_predict(model, sets[k])), 1).numpy() for k in SPLITS}


def test_scores(y, p):
    """Mean over the two test days, as in lobrl.cnn.run."""
    per_day = [scores(y[d], np.log(np.clip(p[d], 1e-12, 1))) for d in ("day9", "day10")]
    return {m: float(np.mean([s[m] for s in per_day])) for m in METRICS}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for h in HORIZONS:
        data = get_fi2010(h, 10, 100, batch_size=1024)
        sets = {k: _on_device(data[k].dataset, device) for k in SPLITS}
        y = {k: sets[k][1][sets[k][2]].cpu().numpy() for k in SPLITS}
        for s in SEEDS:
            cnn_dir = RES / "cnn_aiganesh" / f"h{h}_L10_T100_wce_s{s}"
            tl_dir = RES / "translob" / f"translob_h{h}_L10_T100_wce_s{s}"
            p_cnn, p_tl = probabilities(cnn_dir, sets, device), probabilities(tl_dir, sets, device)
            for name, run_dir, p in (("CNN", cnn_dir, p_cnn), ("TransLOB", tl_dir, p_tl)):
                sc = test_scores(y, p)
                saved = json.loads((run_dir / "metrics.json").read_text())["test"]
                ref = np.mean([saved[d]["cnn"]["macro_f1"] for d in ("day9", "day10")])
                assert abs(sc["macro_f1"] - ref) < 1e-3, f"{run_dir.name}: re-scored {sc['macro_f1']:.4f} vs saved {ref:.4f}"
                rows.append(dict(horizon=h, seed=s, model=name, weight_translob=np.nan, **sc))
            mix = {w: {k: (1 - w) * p_cnn[k] + w * p_tl[k] for k in SPLITS} for w in WEIGHTS}
            val_f1 = {w: scores(y["val"], np.log(np.clip(mix[w]["val"], 1e-12, 1)))["macro_f1"] for w in WEIGHTS}
            w_best = max(WEIGHTS, key=lambda w: (round(val_f1[w], 6), -abs(w - 0.5)))
            rows.append(dict(horizon=h, seed=s, model="Ensemble (w = 0.5)", weight_translob=0.5,
                             **test_scores(y, mix[0.5])))
            rows.append(dict(horizon=h, seed=s, model="Ensemble (w tuned on day 8)", weight_translob=w_best,
                             **test_scores(y, mix[w_best])))
            print(f"h={h} seed={s}: chosen w={w_best}  " + "  ".join(
                f"{r['model']} {r['macro_f1']:.4f}" for r in rows[-4:]), flush=True)
    runs = pd.DataFrame(rows)
    order = ["CNN", "TransLOB", "Ensemble (w = 0.5)", "Ensemble (w tuned on day 8)"]
    summ = runs.groupby(["horizon", "model"])[list(METRICS) + ["weight_translob"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ["model"] = pd.Categorical(summ["model"], order)
    summ = summ.sort_values(["horizon", "model"])
    TABLES.mkdir(parents=True, exist_ok=True)
    runs.to_csv(TABLES / "ensemble_cnn_translob_runs.csv", index=False, float_format="%.4f")
    summ.to_csv(TABLES / "ensemble_cnn_translob.csv", index=False, float_format="%.4f")

    def cell(h, model, m):
        r = summ[(summ.horizon == h) & (summ.model == model)].iloc[0]
        return f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f}"

    lines = ["# CNN + TransLOB ensemble", "",
             "p = (1 - w) p_CNN + w p_TransLOB, same-seed pairs (3 per horizon), mean ± std. Test days 9-10, each day "
             "scored separately and averaged. The tuned w is chosen on day 8 only. DeepLOB: weighted CE, same split "
             "(results/tables/grid_summary.md on main).", ""]
    for m, title in (("macro_f1", "Macro-F1"), ("mcc", "MCC"), ("accuracy", "Accuracy"),
                     ("roc_auc_ovr", "ROC-AUC (one-vs-rest)")):
        dl = m == "macro_f1"
        lines += [f"## {title}", "", "| h | " + ("DeepLOB | " if dl else "") + " | ".join(order) + " |",
                  "|---|" + ("---|" if dl else "") + "---|" * len(order)]
        for h in HORIZONS:
            lines.append(f"| {h} | " + (f"{DEEPLOB[h][0]:.3f} ± {DEEPLOB[h][1]:.3f} | " if dl else "")
                         + " | ".join(cell(h, o, m) for o in order) + " |")
        lines.append("")
    w = summ[summ.model == "Ensemble (w tuned on day 8)"]
    lines += ["Chosen TransLOB weight per horizon (mean over seeds): "
              + ", ".join(f"h={int(r.horizon)}: {r.weight_translob_mean:.2f}" for r in w.itertuples()), ""]
    (TABLES / "ensemble_cnn_translob.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((TABLES / "ensemble_cnn_translob.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
