"""Non-deep baselines on FI-2010: majority class and logistic regression on hand-crafted
order-flow features (no history window). Writes results/tables/baselines.json.

    python scripts/baselines.py
"""
import json
import sys
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lobrl.data import load_fi2010  # noqa: E402
from lobrl.features import handcrafted_features  # noqa: E402


def scores(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"), "mcc": matthews_corrcoef(y, p)}


results = {}
for h in (10, 50, 100):
    data = load_fi2010(h)
    x_tr, y_tr = data["train"]
    f_tr = handcrafted_features(x_tr.astype("float64"))
    majority = int(__import__("numpy").bincount(y_tr).argmax())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf.fit(f_tr, y_tr)
    for day in ("day8", "day9", "day10"):
        x, y = data[day]
        results[f"h{h}/majority/{day}"] = scores(y, [majority] * len(y))
        results[f"h{h}/logreg_ofi/{day}"] = scores(y, clf.predict(handcrafted_features(x.astype("float64"))))
    print(h, {k: round(v["macro_f1"], 4) for k, v in results.items() if k.startswith(f"h{h}/")})

out = ROOT / "results" / "tables" / "baselines.json"
out.write_text(json.dumps(results, indent=2))
print("saved", out.relative_to(ROOT))
