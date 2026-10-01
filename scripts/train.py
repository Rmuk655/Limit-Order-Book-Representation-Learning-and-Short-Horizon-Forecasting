"""Train/evaluate a LOB classifier on FI-2010.

    python scripts/train.py --config configs/fi2010_deeplob.yaml
    python scripts/train.py --config configs/fi2010_deeplob.yaml --set levels=5 window=50
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lobrl.data import fi2010  # noqa: E402
from lobrl.data.splits import chronological_split  # noqa: E402
from lobrl.data.windows import LOBWindowDataset  # noqa: E402
from lobrl.evaluation.metrics import class_weights, classification_report  # noqa: E402
from lobrl.models.baselines import build_model  # noqa: E402


def parse_overrides(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", help="override config keys, e.g. levels=5")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg.update(parse_overrides(args.set))

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_raw, tests_raw = fi2010.load_setup()
    x, _, y = fi2010.split_arrays(train_raw, cfg["horizon"])
    full = LOBWindowDataset(x, y, cfg["window"], cfg["levels"])

    # chronological train/val split with a purge gap (window + horizon)
    purge = cfg["window"] + cfg["horizon"]
    tr_idx, va_idx = chronological_split(len(full), (1 - cfg["val_fraction"], cfg["val_fraction"]), purge)
    if cfg.get("max_train_samples"):
        tr_idx = tr_idx[-cfg["max_train_samples"]:]
        va_idx = va_idx[: max(1, cfg["max_train_samples"] // 4)]
    train_ds, val_ds = Subset(full, tr_idx), Subset(full, va_idx)

    test_sets = []
    for i, d in enumerate(tests_raw):
        tx, _, ty = fi2010.split_arrays(d, cfg["horizon"])
        test_sets.append((f"day{8 + i}", LOBWindowDataset(tx, ty, cfg["window"], cfg["levels"])))

    dl = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], pin_memory=device == "cuda")
    train_loader = DataLoader(train_ds, shuffle=True, **dl)
    val_loader = DataLoader(val_ds, **dl)

    model = build_model(cfg["model"], cfg["window"], cfg["levels"], **cfg.get("model_kwargs", {})).to(device)
    weight = None
    if cfg["class_weighted_loss"]:
        y_tr = full.y[full.ends[tr_idx]].numpy()
        weight = torch.tensor(class_weights(y_tr), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    run = f"{cfg['model']}_h{cfg['horizon']}_L{cfg['levels']}_T{cfg['window']}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = ROOT / cfg["out_dir"] / run
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1, bad, history = -1.0, 0, []

    for epoch in range(cfg["epochs"]):
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        val = classification_report(*predict(model, val_loader, device))
        history.append({"epoch": epoch, "train_loss": total / len(train_ds), "val_macro_f1": val["macro_f1"],
                        "val_acc": val["accuracy"], "seconds": time.time() - t0})
        print(json.dumps(history[-1]))
        if val["macro_f1"] > best_f1:
            best_f1, bad = val["macro_f1"], 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True))
    results = {"config": cfg, "history": history, "best_val_macro_f1": best_f1, "test": {}}
    for name, ds in test_sets:
        results["test"][name] = classification_report(*predict(model, DataLoader(ds, **dl), device))
        print(name, {k: round(results["test"][name][k], 4) for k in ("accuracy", "macro_f1", "mcc")})
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"saved -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
