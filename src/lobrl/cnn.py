"""2D CNN for FI-2010: DeepLOB's convolution + inception front end with a temporal-convolution head in place
of the LSTM (the "CNN without recurrence" ablation of DeepLOB, midterm §3.1.2).

Data come from the shared leakage-safe loader `lobrl.data.get_fi2010` (train days 1-7, validation day 8, test
days 9 and 10, the 40 raw LOB columns, z-score fitted on the training days), so every number is directly
comparable with the DeepLOB and MLP runs. The loader is used read-only.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from lobrl.data import ROOT, fi2010_arrays, get_fi2010
from lobrl.features import last_move
from lobrl.metrics import classification_scores

OUT = ROOT / "results" / "cnn"
MIN_UNPADDED_HISTORY = 19  # six unpadded (4, 1) time convolutions shorten the window by 18 rows


# ---------------------------------------------------------------- model
def _conv(cin, cout, kernel, stride=1, tanh=False, padding=0):
    return [nn.Conv2d(cin, cout, kernel, stride, padding), nn.Tanh() if tanh else nn.LeakyReLU(0.01),
            nn.BatchNorm2d(cout)]


class DeepLOBFrontEnd(nn.Module):
    """DeepLOB's conv blocks (width 4L -> 2L -> L -> 1) and inception module: (B, 1, T, 4L) -> (B, 192, T').

    Same layers as DeepLOB (Zhang, Zohren & Roberts 2019), kept here so a change to the DeepLOB code cannot
    silently change the CNN. T' = T - 18; pad_time=True pads the time convolutions so T' = T (needed for T < 19).
    """

    def __init__(self, levels=10, pad_time=False):
        super().__init__()
        t = "same" if pad_time else 0
        self.convs = nn.Sequential(
            *_conv(1, 32, (1, 2), (1, 2)), *_conv(32, 32, (4, 1), padding=t), *_conv(32, 32, (4, 1), padding=t),
            *_conv(32, 32, (1, 2), (1, 2), tanh=True), *_conv(32, 32, (4, 1), tanh=True, padding=t),
            *_conv(32, 32, (4, 1), tanh=True, padding=t),
            *_conv(32, 32, (1, levels)), *_conv(32, 32, (4, 1), padding=t), *_conv(32, 32, (4, 1), padding=t),
        )
        self.inception = nn.ModuleList([
            nn.Sequential(*_conv(32, 64, (1, 1), padding="same"), *_conv(64, 64, (3, 1), padding="same")),
            nn.Sequential(*_conv(32, 64, (1, 1), padding="same"), *_conv(64, 64, (5, 1), padding="same")),
            nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)), *_conv(32, 64, (1, 1), padding="same")),
        ])

    def forward(self, x):
        x = self.convs(x)
        return torch.cat([branch(x) for branch in self.inception], 1).squeeze(-1)


class LOBCNN(nn.Module):
    """DeepLOB front end -> three dilated Conv1d layers (dilations 1, 2, 4) -> [last step, time mean] -> 3 logits.

    The temporal head has ~62k parameters, close to DeepLOB's LSTM(192 -> 64) (~66k), so the two models differ
    only in how they combine information over time, at matched size.
    """

    def __init__(self, levels=10, pad_time=False, channels=64, n_classes=3):
        super().__init__()
        self.front = DeepLOBFrontEnd(levels, pad_time)
        layers, cin = [], 192
        for d in (1, 2, 4):
            layers += [nn.Conv1d(cin, channels, 3, padding=d, dilation=d), nn.LeakyReLU(0.01), nn.BatchNorm1d(channels)]
            cin = channels
        self.temporal = nn.Sequential(*layers)
        self.fc = nn.Linear(2 * channels, n_classes)

    def encode(self, x):
        h = self.temporal(self.front(x))
        return torch.cat([h[:, :, -1], h.mean(-1)], 1)

    def forward(self, x):
        return self.fc(self.encode(x))


# ---------------------------------------------------------------- experiment
@dataclass(frozen=True)
class CNNConfig:
    """Defaults follow the team config (configs/fi2010_deeplob.yaml) so the comparison with DeepLOB is fair."""
    horizon: int = 10            # events: 10, 20, 30, 50, 100
    levels: int = 10             # LOB depth 1..10
    history: int = 100           # window length T
    weighted_loss: bool = True   # class-weighted CE (midterm Eq. 5) or plain CE
    seed: int = 0
    lrs: tuple = (1e-4,)         # several values -> best on validation macro-F1
    batch_size: int = 64
    epochs: int = 50
    patience: int = 8            # early stopping on validation macro-F1
    channels: int = 64
    norm: str = "train"          # lobrl.data.FI_NORMS
    train_stock: int = 0         # 1..5: train/validate on that stock only (test on all 5); 0 = all stocks
    model: str = "cnn"           # "cnn" (LOBCNN) or "translob" (lobrl.translob.TransLOB)
    translob_l2: float = 0.01    # TransLOB only: L2 strength on its 64-unit layer (paper gives no value)
    translob_channels: int = 14  # TransLOB only: conv features (paper: 14, so d = 15); channels + 1 must divide by 3

    @property
    def pad_time(self):
        return self.history < MIN_UNPADDED_HISTORY

    @property
    def name(self):
        """Default norm, all-stock training and the CNN model add nothing, so names of earlier runs are unchanged."""
        return ((f"{self.model}_" if self.model != "cnn" else "")
                + f"h{self.horizon}_L{self.levels}_T{self.history}_{'wce' if self.weighted_loss else 'ce'}"
                + (f"_{self.norm}" if self.norm != "train" else "")
                + (f"_tr{self.train_stock}" if self.train_stock else "")
                + (f"_l2{self.translob_l2:g}" if self.model == "translob" and self.translob_l2 != 0.01 else "")
                + (f"_c{self.translob_channels}" if self.model == "translob" and self.translob_channels != 14 else "")
                + f"_s{self.seed}")


def build_model(cfg):
    if cfg.model == "cnn":
        return LOBCNN(cfg.levels, cfg.pad_time, cfg.channels)
    if cfg.model == "translob":
        from lobrl.translob import TransLOB
        return TransLOB(cfg.levels, cfg.history, channels=cfg.translob_channels, l2=cfg.translob_l2)
    raise ValueError(f"unknown model {cfg.model!r}")


def grid(seeds=(0, 1, 2), base=CNNConfig()):
    """One-factor-at-a-time sweeps around the default (midterm §3.1.3), both losses, seed-major order so every
    condition has one seed before any condition gets a second."""
    conditions = ([replace(base, levels=v) for v in (10, 1, 2, 3, 5)]
                  + [replace(base, history=v) for v in (10, 20, 50)]
                  + [replace(base, horizon=v) for v in (20, 30, 50, 100)])
    return [replace(c, seed=s, weighted_loss=w) for s in seeds for c in conditions for w in (True, False)]


def _on_device(ds, device):
    """Windows of a shared LOBWindows dataset, gathered on the device (same windows and labels as its __getitem__)."""
    return (ds.x.to(device), ds.y.to(device), torch.as_tensor(ds.ends, device=device),
            torch.arange(-ds.window + 1, 1, device=device))


def _batches(data, batch_size, generator=None):
    x, y, ends, offsets = data
    order = torch.arange(len(ends)) if generator is None else torch.randperm(len(ends), generator=generator)
    for i in range(0, len(order), batch_size):
        t = ends[order[i:i + batch_size].to(ends.device)]
        yield x[t[:, None] + offsets].unsqueeze(1), y[t]


@torch.no_grad()
def _predict(model, data, batch_size=1024):
    model.eval()
    return torch.cat([model(x).float().cpu() for x, _ in _batches(data, batch_size)]).numpy()


def scores(y, logits):
    """classification_scores plus macro one-vs-rest ROC-AUC and directional AUC (actual up/down only,
    score P(up) - P(down)); the AUCs are NaN when a class is missing."""
    prob = torch.softmax(torch.as_tensor(logits), 1).numpy()
    out = classification_scores(y, prob.argmax(1))
    full, d = len(np.unique(y)) == 3, y != 1
    out["roc_auc_ovr"] = roc_auc_score(y, prob, multi_class="ovr", labels=[0, 1, 2]) if full else float("nan")
    out["directional_auc"] = roc_auc_score(y[d] == 0, prob[d, 0] - prob[d, 2]) if full else float("nan")
    return out


def _fit(cfg, lr, sets, weights, device):
    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(cfg.seed)
    y_val = sets["val"][1][sets["val"][2]].cpu().numpy()
    best, bad, history = None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        start, model_loss, n = time.perf_counter(), 0.0, 0
        model.train()
        for x, y in _batches(sets["train"], cfg.batch_size, gen):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, weight=weights)
            reported = loss.item()
            if hasattr(model, "regularization"):          # TransLOB's L2 on its 64-unit layer
                loss = loss + model.regularization()
            loss.backward()
            opt.step()
            model_loss, n = model_loss + reported * len(y), n + len(y)
        val = scores(y_val, _predict(model, sets["val"]))
        history.append(dict(epoch=epoch, train_loss=model_loss / n, val_macro_f1=val["macro_f1"],
                            val_accuracy=val["accuracy"], seconds=time.perf_counter() - start))
        print(f"  lr={lr:g} epoch {epoch:02d}: loss {model_loss / n:.4f}  val F1 {val['macro_f1']:.4f}  "
              f"acc {val['accuracy']:.4f}  ({history[-1]['seconds']:.0f}s)", flush=True)
        if best is None or val["macro_f1"] > best["val"]["macro_f1"]:
            best, bad = dict(lr=lr, epoch=epoch, val=val, state={k: v.detach().clone() for k, v in model.state_dict().items()}), 0
        elif (bad := bad + 1) >= cfg.patience:
            break
    return {**best, "history": history}


@torch.no_grad()
def latency_ms(model, cfg, device, runs=200):
    """Median wall time of one forward pass on a single window (batch 1), in milliseconds."""
    model.eval()
    x = torch.randn(1, 1, cfg.history, 4 * cfg.levels, device=device)
    times = []
    for i in range(runs + 20):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= 20:
            times.append(time.perf_counter() - start)
    return 1e3 * float(np.median(times))


def _short(s):
    return {k: s[k] for k in ("accuracy", "macro_f1", "mcc")}


def run(cfg=CNNConfig(), out=OUT, device=None, build=build_model, fit=None):
    """Train (one model per learning rate, best kept on day-8 macro-F1), then evaluate days 9 and 10 once.
    Writes out/<cfg.name>/metrics.json and best.pt; an existing metrics.json is returned without retraining.
    `build(cfg)` and `fit(cfg, lr, sets, weights, device)` let another model family (lobrl.translob_tuned) reuse
    the same data, selection and evaluation; the defaults are the CNN / paper-TransLOB ones."""
    fit = fit or _fit
    path = out / cfg.name
    if (path / "metrics.json").exists():
        return json.loads((path / "metrics.json").read_text())
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"{cfg.name} on {device}", flush=True)
    data = get_fi2010(cfg.horizon, cfg.levels, cfg.history, norm=cfg.norm, batch_size=cfg.batch_size,
                      train_stocks=(cfg.train_stock,) if cfg.train_stock else None)
    sets = {k: _on_device(data[k].dataset, device) for k in ("train", "val", "day9", "day10")}
    weights = data["class_weights"].to(device) if cfg.weighted_loss else None
    fits = [fit(cfg, lr, sets, weights, device) for lr in cfg.lrs]
    best = max(fits, key=lambda f: f["val"]["macro_f1"])
    model = build(cfg).to(device)
    model.load_state_dict(best["state"])

    train_ds = data["train"].dataset
    majority = int(np.bincount(train_ds.y[train_ds.ends].numpy(), minlength=3).argmax())
    raw = fi2010_arrays("none")  # same rows as the loader's splits; raw prices for the last-move baseline
    test = {}
    for day in ("day9", "day10"):
        ends = data[day].dataset.ends
        y = data[day].dataset.y[ends].numpy()
        logits = _predict(model, sets[day])
        lob, _, stock, d = raw[day]
        move = last_move(lob, stock.astype(int) * 100 + d)[ends]
        stock = stock[ends]
        test[day] = dict(
            windows=len(y), cnn=scores(y, logits), last_move=classification_scores(y, move),
            majority=classification_scores(y, np.full_like(y, majority)),
            per_stock={int(s): dict(cnn=_short(scores(y[m], logits[m])), last_move=_short(classification_scores(y[m], move[m])))
                       for s in np.unique(stock) for m in [stock == s]})
        print(f"  {day}: CNN F1 {test[day]['cnn']['macro_f1']:.4f}  MCC {test[day]['cnn']['mcc']:.4f}  | "
              f"last-move F1 {test[day]['last_move']['macro_f1']:.4f}", flush=True)

    path.mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], path / "best.pt")
    result = dict(config={**asdict(cfg), "pad_time": cfg.pad_time}, lr=best["lr"], best_epoch=best["epoch"],
                  val=best["val"], val_by_lr={f["lr"]: f["val"]["macro_f1"] for f in fits}, history=best["history"],
                  test=test, parameters=sum(p.numel() for p in model.parameters()),
                  latency_ms=latency_ms(model, cfg, device), device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu")
    (path / "metrics.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def load_checkpoint(run_dir, device="cpu"):
    """(model in eval mode, CNNConfig) from a run folder's best.pt + metrics.json, e.g. for Integrated Gradients."""
    from pathlib import Path
    run_dir = Path(run_dir)
    c = json.loads((run_dir / "metrics.json").read_text())["config"]
    c.pop("pad_time", None)
    cfg = CNNConfig(**{**c, "lrs": tuple(c["lrs"])})
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    return model.eval(), cfg


def summarize(out=OUT):
    """One row per run (test days averaged), then mean and std over seeds per condition -> out/summary.csv."""
    rows = []
    for f in sorted(out.glob("*/metrics.json")):
        r = json.loads(f.read_text())
        c, t = r["config"], r["test"]
        row = {k: c.get(k, d) for k, d in (("model", "cnn"), ("horizon", None), ("levels", None), ("history", None),
                                           ("weighted_loss", None), ("norm", "train"), ("train_stock", 0), ("seed", None))}
        for m in ("accuracy", "macro_f1", "mcc", "roc_auc_ovr", "directional_auc"):
            row[m] = np.mean([t[d]["cnn"][m] for d in t])
        for m in ("macro_f1", "mcc"):
            row[f"last_move_{m}"] = np.mean([t[d]["last_move"][m] for d in t])
        rows.append({**row, "parameters": r["parameters"], "latency_ms": r["latency_ms"], "best_epoch": r["best_epoch"]})
    if not rows:
        raise FileNotFoundError(f"No CNN runs under {out}")
    runs = pd.DataFrame(rows)
    keys = [k for k in ("model", "horizon", "levels", "history", "weighted_loss", "norm", "train_stock")
            if k in runs]
    summary = runs.drop(columns="seed").groupby(keys).agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "seeds", runs.groupby(keys).size())
    summary = summary.reset_index()
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    return summary
