"""Non-deep baselines on FI-2010 (midterm split: days 1-7 train, day 8 validation, days 9-10 test):
  majority      always the most frequent training class
  last_move     sign of the last mid-price change, m_t - m_{t-1} (no learning; uses the last two rows only)
  logreg_ofi    class-weighted logistic regression on hand-crafted order-flow features (multi-level OFI,
                spread, micro-price, volume imbalance)
Features use raw DecPre prices/volumes and restart at every (stock, day); they are scaled with training-day
statistics. Rows are those a 100-row window model can use, with the label horizon inside the same stock-day.
Run on the released labels and, as a separate diagnostic, on labels shifted by one row (see
lobrl.data.get_fi2010). Both variants are scored on exactly the same rows (the label horizon plus the largest
shift stays inside the stock-day) and with the same metrics, so they are directly comparable. No baseline uses
rows after t: features and last_move use rows <= t, the scaler and class weights use training rows only.
Writes results/tables/baselines.json.

    python scripts/baselines.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lobrl.data import FI_HORIZONS, fi2010_arrays, window_ends
from lobrl.features import handcrafted_features, last_move
from lobrl.metrics import classification_scores

ROOT = Path(__file__).resolve().parents[1]
HISTORY = 100  # score the rows a DeepLOB window of 100 can predict, so numbers are comparable
SHIFTS = (0, 1)  # 0 = released labels (the result); 1 = diagnostic

data = {}
for name, (x, y, stock, day) in fi2010_arrays("none").items():
    x, seg = x.astype(np.float64), stock.astype(int) * 100 + day
    data[name] = (handcrafted_features(x, segment=seg), last_move(x, seg), y, seg)

results = {}
for shift in SHIFTS:
    prefix = "" if shift == 0 else "shift1/"
    for k, h in enumerate(FI_HORIZONS):
        def rows(split):
            f, last, y, seg = data[split]
            keep = window_ends(seg, HISTORY, h // 10 + max(SHIFTS))  # same rows for every shift
            return f[keep], last[keep], np.roll(y[:, k].astype(int), -shift)[keep]

        f_tr, _, y_tr = rows("train")
        majority = int(np.bincount(y_tr).argmax())
        # class_weight="balanced" is w_c = n / (3 n_c), the midterm's weighted cross-entropy
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit(f_tr, y_tr)
        for split in ("val", "day9", "day10"):
            f, last, y = rows(split)
            for model, pred in (("majority", np.full(len(y), majority)), ("last_move", last), ("logreg_ofi", clf.predict(f))):
                results[f"{prefix}h{h}/{model}/{split}"] = classification_scores(y, pred)
        print(f"{prefix or 'released/':9s}h={h:3d}", {key.split("/")[-2] + "/" + key.split("/")[-1]: round(v["macro_f1"], 3)
              for key, v in results.items() if key.startswith(f"{prefix}h{h}/")})

out = ROOT / "results" / "tables" / "baselines.json"
out.write_text(json.dumps(results, indent=2, default=float))
print("saved", out.relative_to(ROOT))
