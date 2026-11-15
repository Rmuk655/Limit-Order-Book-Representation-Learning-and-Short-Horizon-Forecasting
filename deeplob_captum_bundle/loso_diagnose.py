"""Diagnose one leave-one-stock-out fold: retrain it exactly like run_loso.py, then save what result.json does not hold.

result.json only stores accuracy / macro-F1 / NLL and the TRUE class fractions. This also saves, for the held-out stock's
test set and for the validation set of the 4 training stocks: the confusion matrix, the predicted class fractions, and how far
the input features of the held-out stock sit from the training stocks (per-feature mean shift in training std units).

    python loso_diagnose.py --data-dir ../data/processed --out-dir ../results/loso_diag --fold 4 --seed 124
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def predict(model, loader, device):
    import numpy as np
    import torch
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device=device, dtype=torch.float32))
            ps.append(out.argmax(1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def feature_stats(loader):
    """Per-feature mean/std over all windows and time steps (inputs are [B, 1, T, 40])."""
    import numpy as np
    n, s, s2 = 0, np.zeros(40), np.zeros(40)
    for x, _ in loader:
        a = x.numpy().astype("float64").reshape(-1, 40)
        n += len(a)
        s += a.sum(0)
        s2 += (a ** 2).sum(0)
    mean = s / n
    return mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))


def summarise(y, p):
    import numpy as np
    from sklearn.metrics import confusion_matrix
    C = confusion_matrix(y, p, labels=[0, 1, 2])
    return {"confusion": C.tolist(), "true_fraction": (C.sum(1) / C.sum()).round(4).tolist(),
            "predicted_fraction": (C.sum(0) / C.sum()).round(4).tolist(),
            "recall_per_class": (np.diag(C) / np.maximum(C.sum(1), 1)).round(4).tolist(),
            "accuracy": float(np.diag(C).sum() / C.sum())}


def main():
    import numpy as np
    import torch
    from torch.utils.data import ConcatDataset, DataLoader
    from pairwise_transfer import _train_one_source
    from run_q2_fi2010 import DeepLOB, build_loaders, set_seed

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out-dir", default="loso_diag")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=124)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--horizon-index", type=int, default=4)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    out = Path(args.out_dir) / f"fold{args.fold}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    loaders = build_loaders(Path(args.data_dir), [0, 1, 2, 3, 4], args.T, args.horizon_index, args.batch_size, 0,
                            args.val_fraction, args.seed, out)
    others = [f"stock_{i}" for i in range(5) if i != args.fold]
    pin = torch.cuda.is_available()
    train = DataLoader(ConcatDataset([loaders[s]["train"].dataset for s in others]), batch_size=args.batch_size,
                       shuffle=True, pin_memory=pin, generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(ConcatDataset([loaders[s]["val"].dataset for s in others]), batch_size=args.batch_size, pin_memory=pin)
    test = loaders[f"stock_{args.fold}"]["test"]
    device = torch.device("cuda" if pin else "cpu")
    t0 = time.time()
    model, best_epoch, best_val = _train_one_source(DeepLOB(3).to(device), train, val, device, args.epochs, args.patience,
                                                    args.lr, 0.0, False, None)
    res = {"fold": args.fold, "seed": args.seed, "best_epoch": best_epoch, "best_val_loss": best_val,
           "minutes": (time.time() - t0) / 60}
    res["test_heldout"] = summarise(*predict(model, test, device))
    res["val_train_stocks"] = summarise(*predict(model, val, device))
    mt, st_ = feature_stats(train)
    me, se = feature_stats(test)
    shift = (me - mt) / st_
    res["feature_shift"] = {"mean_abs_shift_in_train_std": float(np.abs(shift).mean()), "max_abs_shift": float(np.abs(shift).max()),
                            "worst_features": [int(i) for i in np.argsort(-np.abs(shift))[:5]],
                            "std_ratio_test_over_train_median": float(np.median(se / st_))}
    (out / "diagnose.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
