"""TransLOB architecture / hyperparameter screening (lobrl.translob_tuned). Selection uses validation day 8 only;
test days 9-10 are written by the pipeline but must not be used to pick a variant.

    python scripts/tune_translob.py --list
    python scripts/tune_translob.py --exp recipe prenorm --horizons 50 10
    python scripts/tune_translob.py --report            # val (and test) macro-F1 per variant and horizon

Runs go to results/translob_tuning/<tag>_h<h>_s<seed>/ and finished runs are skipped.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.cnn import OUT, run  # noqa: E402
from lobrl.translob_tuned import TunedConfig, build, fit  # noqa: E402

RESULTS = OUT.parent / "translob_tuning"
SCREEN = dict(epochs=8, patience=8)    # short screening budget: compare variants, not converge them

# Each variant changes one thing relative to the one it is built from (noted in the comment).
EXPERIMENTS = {
    "recipe":    dict(),                                                    # paper arch, bs 256, AdamW 1e-3, warm-up+cosine
    "prenorm":   dict(norm_first=True),                                     # recipe + pre-norm
    "deltas":    dict(norm_first=True, deltas=True),                        # prenorm + first differences
    "lastmean":  dict(norm_first=True, pool="lastmean"),                    # prenorm + pooled head
    "drop":      dict(norm_first=True, dropout=0.1),                        # prenorm + dropout 0.1
    "wide":      dict(norm_first=True, channels=32, d_model=64, heads=4),   # prenorm + wider (d = 64)
    "lr3e-4":    dict(norm_first=True, lrs=(3e-4,)),                        # prenorm, lower lr
    "lr3e-3":    dict(norm_first=True, lrs=(3e-3,)),                        # prenorm, higher lr
    # round 2: the pooled head won round 1 by a wide margin, so everything below builds on `lastmean`
    "lm_deltas": dict(norm_first=True, pool="lastmean", deltas=True),       # lastmean + first differences
    "lm_last":   dict(norm_first=True, pool="last"),                        # last step only
    "lm_wide":   dict(norm_first=True, pool="lastmean", channels=32, d_model=64, heads=4),
    "lm_dwide":  dict(norm_first=True, pool="lastmean", deltas=True, channels=32, d_model=64, heads=4),
    "lm_lr3e-3": dict(norm_first=True, pool="lastmean", lrs=(3e-3,)),
}


def config(tag, horizon, seed=0, **extra):
    return TunedConfig(**{**SCREEN, **EXPERIMENTS[tag], **extra}, tag=tag, horizon=horizon, seed=seed)


def report():
    rows = []
    for f in sorted(RESULTS.glob("*/metrics.json")):
        r = json.loads(f.read_text())
        c, t = r["config"], r["test"]
        rows.append(dict(tag=c["tag"], h=c["horizon"], seed=c["seed"], val_f1=r["val"]["macro_f1"],
                         test_f1=sum(t[d]["cnn"]["macro_f1"] for d in t) / len(t), epoch=r["best_epoch"],
                         params=r["parameters"]))
    import pandas as pd
    df = pd.DataFrame(rows)
    print(df.pivot_table(index="tag", columns="h", values="val_f1").round(4).to_string())
    print(df.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--horizons", nargs="*", type=int, default=[50, 10])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    runs = [config(e, h, s) for s in a.seeds for e in a.exp for h in a.horizons]
    for i, cfg in enumerate(runs):
        if a.list:
            print(i, cfg.name, {k: v for k, v in EXPERIMENTS[cfg.tag].items()})
            continue
        print(f"[run {i}/{len(runs) - 1}]", end=" ")
        run(cfg, RESULTS, build=build, fit=fit)


if __name__ == "__main__":
    main()
