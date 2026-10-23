"""Train/evaluate a LOB classifier on FI-2010 (days 1-7 train, day 8 validation, days 9-10 test).

    python scripts/train.py --config configs/fi2010_deeplob.yaml
    python scripts/train.py --config configs/fi2010_deeplob.yaml --set levels=5 window=50
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch import nn

from lobrl.data import class_weights, get_fi2010
from lobrl.metrics import classification_scores
from lobrl.models import build_model

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = zip(*[(y, model(x.to(device)).argmax(1).cpu()) for x, y in loader])
    return classification_scores(torch.cat(ys).numpy(), torch.cat(ps).numpy())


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

    data = get_fi2010(h, L, T, cfg["norm"], cfg["batch_size"], label_shift=cfg["label_shift"], pin_memory=device == "cuda")
    if cfg.get("max_train_samples"):  # quick laptop runs: most recent training windows only
        n = cfg["max_train_samples"]
        data["train"].dataset.ends, data["val"].dataset.ends = data["train"].dataset.ends[-n:], data["val"].dataset.ends[: n // 4]
        data["class_weights"] = class_weights(data["train"].dataset)
    train_loader, val_loader = data["train"], data["val"]

    model = build_model(cfg["model"], T, L).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=data["class_weights"].to(device) if cfg["class_weighted_loss"] else None)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    out = ROOT / cfg["out_dir"] / f"{cfg['model']}_h{h}_L{L}_T{T}_{cfg['norm']}_s{cfg['label_shift']}_{time.strftime('%Y%m%d-%H%M%S')}"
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
    for day in ("day9", "day10"):
        results["test"][day] = evaluate(model, data[day], device)
        print(day, {k: round(v, 4) for k, v in results["test"][day].items() if not isinstance(v, list)})
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
