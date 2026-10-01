"""Train/evaluate a LOB classifier on FI-2010.

    python scripts/train.py --config configs/fi2010_deeplob.yaml
    python scripts/train.py --config configs/fi2010_deeplob.yaml --set levels=5 window=50
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lobrl.data import LOBWindows, chronological_split, load_fi2010  # noqa: E402
from lobrl.models import build_model  # noqa: E402


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = zip(*[(y, model(x.to(device)).argmax(1).cpu()) for x, y in loader])
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    # macro-F1 / MCC are the headline numbers: accuracy rewards always predicting "stationary"
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "mcc": matthews_corrcoef(y, p), "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. levels=5")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg.update({k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)})

    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T, L, h = cfg["window"], cfg["levels"], cfg["horizon"]

    data = load_fi2010(h)
    full = LOBWindows(*data["train"], T, L)
    tr, va = chronological_split(len(full), (1 - cfg["val_fraction"], cfg["val_fraction"]), purge=T + h)
    if cfg.get("max_train_samples"):
        tr, va = tr[-cfg["max_train_samples"]:], va[: cfg["max_train_samples"] // 4]
    kw = dict(batch_size=cfg["batch_size"], pin_memory=device == "cuda")
    train_loader = DataLoader(Subset(full, tr), shuffle=True, **kw)
    val_loader = DataLoader(Subset(full, va), **kw)

    model = build_model(cfg["model"], T, L).to(device)
    counts = np.bincount(full.y[full.ends[tr]].numpy(), minlength=3)
    weight = torch.tensor(len(tr) / (3 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight if cfg["class_weighted_loss"] else None)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    out = ROOT / cfg["out_dir"] / f"{cfg['model']}_h{h}_L{L}_T{T}_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    best, bad, history = -1.0, 0, []
    for epoch in range(cfg["epochs"]):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "loss": loss.item(), "val_macro_f1": val["macro_f1"]})
        print(history[-1])
        if val["macro_f1"] > best:
            best, bad = val["macro_f1"], 0
            torch.save(model.state_dict(), out / "best.pt")
        elif (bad := bad + 1) >= cfg["patience"]:
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    results = {"config": cfg, "history": history, "test": {}}
    for day in ("day8", "day9", "day10"):
        results["test"][day] = evaluate(model, DataLoader(LOBWindows(*data[day], T, L), **kw), device)
        print(day, {k: round(v, 4) for k, v in results["test"][day].items() if k != "confusion"})
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
