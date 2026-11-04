"""FI-2010 temporal CNN experiment used by notebooks/train_cnn.ipynb.

Released labels are kept at their original alignment; see results/data_audit.md.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from lobrl.data import FI_HORIZONS, ROOT, stock_bounds, window_ends
from lobrl.metrics import classification_scores


@dataclass(frozen=True)
class CNNConfig:
    data_dir: Path = ROOT / "data/published/BenchmarkDatasets/BenchmarkDatasets/BenchmarkDatasets/NoAuction/3.NoAuction_DecPre"
    train_days: tuple = (1, 2, 3, 4, 5, 6, 7)
    val_days: tuple = (8,)
    test_days: tuple = (9, 10)
    horizon: int = 10                 # events, not sampled rows
    window: int = 100
    batch_size: int = 256
    epochs: int = 10
    patience: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    class_weight_power: float = 1.0   # 0 gives unweighted CE
    selection_metric: str = "accuracy"
    stationary_biases: tuple = tuple(float(x) / 4 for x in range(-4, 9))
    channels: int = 64
    dropout: float = 0.1
    seed: int = 42
    num_workers: int = 0              # works in Windows notebooks

    def __post_init__(self):
        groups = [set(self.train_days), set(self.val_days), set(self.test_days)]
        if any(not s or not s <= set(range(1, 11)) for s in groups):
            raise ValueError("Each split must contain days in 1..10")
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Train, validation, and test days must be disjoint")
        if not (max(groups[0]) < min(groups[1]) and max(groups[1]) < min(groups[2])):
            raise ValueError("Splits must be ordered train < validation < test")
        if self.horizon not in FI_HORIZONS or self.window < 2:
            raise ValueError("Use a supported event horizon and window >= 2")
        if min(self.epochs, self.patience, self.batch_size, self.channels) < 1:
            raise ValueError("Epochs, patience, batch size, channels must be positive")
        if self.selection_metric not in ("accuracy", "macro_f1") or not self.stationary_biases:
            raise ValueError("Choose accuracy or macro_f1 and provide a bias grid")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_day(day, cfg):
    """Read all 144 supplied features and keep the five label rows separate."""
    name = ("Train_Dst_NoAuction_DecPre_CF_1.txt" if day == 1
            else f"Test_Dst_NoAuction_DecPre_CF_{day - 1}.txt")
    folder = "NoAuction_DecPre_Training" if day == 1 else "NoAuction_DecPre_Testing"
    path = Path(cfg.data_dir) / folder / name
    rows = []
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if i < 149:
                rows.append(np.fromstring(line, sep=" ", dtype=np.float64))
    if len(rows) != 149 or len({len(r) for r in rows}) != 1:
        raise ValueError(f"Expected 149-variable FI-2010 layout: {path}")
    book, labels = np.stack(rows[:144]).T.copy(), np.stack(rows[144:]).T
    if not np.isfinite(book).all() or not np.isin(labels, [1, 2, 3]).all():
        raise ValueError(f"Non-finite features or invalid labels: {path}")
    if (book[:, :40:2] <= 0).any() or (book[:, 1:40:2] < 0).any():
        raise ValueError("Expected positive DecPre prices and nonnegative volumes")
    bounds = stock_bounds(book)
    if len(bounds) != 6:
        raise ValueError(f"Expected five stock blocks, found {len(bounds)-1}: {path}")
    segment = np.empty(len(book), dtype=np.int64)
    for stock, (start, end) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        segment[start:end] = day * 10 + stock
    return book, labels[:, FI_HORIZONS.index(cfg.horizon)].astype(np.int64) - 1, segment


def causal_features(book, segment, volume_scale):
    """72 features, each using only its current and previous in-segment row.

    Relative prices and returns reduce dependence on instrument price levels.
    Imbalances are calculated on DecPre volumes BEFORE standardization.
    """
    mid = (book[:, 0] + book[:, 2]) / 2
    prices, volumes = book[:, 0::2], book[:, 1::2]
    first = np.r_[True, segment[1:] != segment[:-1]]
    prev_mid = np.r_[mid[0], mid[:-1]]
    delta = np.vstack([np.zeros((1, 20)), np.diff(prices, axis=0)])
    delta[first] = 0
    returns = (mid / prev_mid - 1) * 1e4
    returns[first] = 0
    ask, bid = book[:, 1::4], book[:, 3::4]
    imbalance = (bid - ask) / np.maximum(bid + ask, 1e-12)
    return np.column_stack([
        (prices / mid[:, None] - 1) * 1e4,
        np.log1p(volumes / volume_scale),
        delta / prev_mid[:, None] * 1e4,
        imbalance, returns, (book[:, 0] - book[:, 2]) / mid * 1e4,
    ]).astype(np.float32)


class BookTransform:
    """Legacy 72-feature preprocessing, retained for loading previous checkpoints."""
    def fit(self, book, segment):
        book = book[:, :40]
        self.volume_scale = max(float(np.median(book[:, 1::2])), 1e-12)
        x = causal_features(book, segment, self.volume_scale)
        self.mean = x.mean(0, dtype=np.float64).astype(np.float32)
        self.std = np.maximum(x.std(0, dtype=np.float64), 1e-6).astype(np.float32)
        return self

    def transform(self, book, segment):
        book = book[:, :40]
        x = (causal_features(book, segment, self.volume_scale) - self.mean) / self.std
        if not np.isfinite(x).all():
            raise ValueError("Non-finite transformed inputs")
        return np.ascontiguousarray(x, dtype=np.float32)


class SuppliedFeatureTransform:
    """Standardize all 144 supplied features using training-day statistics only."""
    def fit(self, features, segment=None):
        if features.ndim != 2 or features.shape[1] != 144:
            raise ValueError("Expected all 144 supplied feature columns")
        self.mean = features.mean(0, dtype=np.float64)
        self.std = np.maximum(features.std(0, dtype=np.float64), 1e-8)
        return self

    def transform(self, features, segment=None):
        if features.ndim != 2 or features.shape[1] != 144:
            raise ValueError("Expected all 144 supplied feature columns")
        x = (features - self.mean) / self.std
        if not np.isfinite(x).all():
            raise ValueError("Non-finite transformed inputs")
        return np.ascontiguousarray(x, dtype=np.float32)


class CNNWindows(Dataset):
    def __init__(self, x, y, segment, cfg):
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.window = cfg.window
        self.ends = np.flatnonzero(window_ends(segment, cfg.window, cfg.horizon // 10))
        if not len(self.ends):
            raise ValueError("No windows: reduce history or check segment lengths")

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        t = self.ends[i]
        return self.x[t-self.window+1:t+1], self.y[t]


def load_days(days, cfg):
    return tuple(np.concatenate(parts) for parts in zip(*(read_day(d, cfg) for d in days)))


def make_loader(dataset, cfg, shuffle=False):
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(cfg.seed))


def prepare_training(cfg):
    # Test days are deliberately not loaded during fitting or model selection.
    train, val = load_days(cfg.train_days, cfg), load_days(cfg.val_days, cfg)
    transform = SuppliedFeatureTransform().fit(train[0], train[2])
    datasets = {name: CNNWindows(transform.transform(book, seg), y, seg, cfg)
                for name, (book, y, seg) in (("train", train), ("val", val))}
    counts = np.bincount(train[1][datasets["train"].ends], minlength=3)
    if (counts == 0).any():
        raise ValueError(f"Missing training class: {counts}")
    weights = (counts.sum() / (3 * counts)) ** cfg.class_weight_power
    print("Training target counts [up, stationary, down]:", counts.tolist())
    for name, ds in datasets.items():
        print(name, "windows:", len(ds), "class fractions:",
              np.round(np.bincount(ds.y[ds.ends].numpy(), minlength=3) / len(ds), 4))
    return datasets, transform, torch.tensor(weights, dtype=torch.float32), train, val


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(1, channels), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(1, channels), nn.GELU(),
        )

    def forward(self, x):
        return x + self.body(x)


class TemporalLOB_CNN(nn.Module):
    """No time pooling: preserve the endpoint and include a latest-input skip path."""
    def __init__(self, n_features=144, channels=64, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, channels, 1), nn.GELU(),
            *(ResidualTemporalBlock(channels, d, dropout) for d in (1, 2, 4)),
        )
        self.head = nn.Sequential(nn.Linear(2 * channels + n_features, channels),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(channels, 3))

    def forward(self, x):
        h = self.encoder(x.transpose(1, 2))
        return self.head(torch.cat([h[:, :, -1], h.mean(-1), x[:, -1]], dim=1))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(device, non_blocking=True)).cpu())
        ys.append(y)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


def choose_bias(logits, y, cfg):
    """One scalar decision calibration, chosen ONLY on validation, then frozen."""
    candidates = []
    for bias in cfg.stationary_biases:
        adjusted = logits.copy()
        adjusted[:, 1] += bias
        scores = classification_scores(y, adjusted.argmax(1))
        secondary = "macro_f1" if cfg.selection_metric == "accuracy" else "accuracy"
        candidates.append(((scores[cfg.selection_metric], scores[secondary], -abs(bias)), bias, scores))
    _, bias, scores = max(candidates, key=lambda item: item[0])
    return bias, scores


def baseline_scores(book, y, dataset, majority):
    ends = dataset.ends
    mid = (book[:, 0] + book[:, 2]) / 2
    move = mid[ends] - mid[ends - 1]
    pred = np.where(move > 1e-12, 0, np.where(move < -1e-12, 2, 1))
    return {"majority": classification_scores(y[ends], np.full(len(ends), majority)),
            "last_move": classification_scores(y[ends], pred)}


def fit_cnn(cfg=CNNConfig(), out_dir=None):
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets, transform, weights, train, val = prepare_training(cfg)
    loaders = {name: make_loader(ds, cfg, name == "train") for name, ds in datasets.items()}
    model = TemporalLOB_CNN(datasets["train"].x.shape[1], cfg.channels, cfg.dropout).to(device)
    print(f"Input: (batch, {cfg.window}, {datasets['train'].x.shape[1]}) | output: (batch, 3) | "
          f"parameters: {sum(p.numel() for p in model.parameters()):,} | "
          f"training batches/epoch: {len(loaders['train'])}")
    weights = weights.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)
    majority = int(np.bincount(train[1][datasets["train"].ends], minlength=3).argmax())
    baselines = baseline_scores(val[0], val[1], datasets["val"], majority)
    print("Device:", device, "| validation baselines:",
          {k: {m: round(v[m], 4) for m in ("accuracy", "macro_f1")} for k, v in baselines.items()})
    best_key, best_state, best_bias, best_epoch, bad = (-1., -1.), None, 0., 0, 0
    best_scores, best_raw_scores = None, None
    history = []
    for epoch in range(1, cfg.epochs + 1):
        started = perf_counter()
        model.train()
        loss_sum, denominator, correct, samples = 0., 0., 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, weight=weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            batch_weight = weights[y].sum().item()
            loss_sum += loss.item() * batch_weight
            denominator += batch_weight
            correct += (logits.argmax(1) == y).sum().item()
            samples += len(y)
        logits, y = predict(model, loaders["val"], device)
        bias, scores = choose_bias(logits, y, cfg)
        raw = classification_scores(y, logits.argmax(1))
        val_loss = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y), weight=weights.cpu()).item()
        primary = scores[cfg.selection_metric]
        secondary = scores["macro_f1" if cfg.selection_metric == "accuracy" else "accuracy"]
        scheduler.step(primary)
        row = dict(epoch=epoch, train_loss=loss_sum/denominator, train_accuracy=correct/samples,
                   val_loss=val_loss, val_accuracy=scores["accuracy"], val_macro_f1=scores["macro_f1"],
                   val_raw_accuracy=raw["accuracy"], val_raw_macro_f1=raw["macro_f1"],
                   val_recall_per_class=scores["recall_per_class"],
                   val_prediction_counts=np.bincount(
                       (logits + np.array([0., bias, 0.])).argmax(1), minlength=3).tolist(),
                   stationary_bias=bias, lr=optimizer.param_groups[0]["lr"],
                   epoch_seconds=perf_counter()-started, train_samples=samples,
                   train_batches=len(loaders["train"]))
        history.append(row)
        if (primary, secondary) > best_key:
            best_key, best_bias, best_epoch, bad = (primary, secondary), bias, epoch, 0
            best_scores, best_raw_scores = scores, raw
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"Epoch {epoch:02d}: loss={row['train_loss']:.4f}, train acc={row['train_accuracy']:.4f} | "
              f"val acc={scores['accuracy']:.4f}, F1={scores['macro_f1']:.4f}, "
              f"raw acc={raw['accuracy']:.4f}, bias={bias:+.2f}, "
              f"time={row['epoch_seconds']:.1f}s", flush=True)
        if bad >= cfg.patience:
            break
    model.load_state_dict(best_state)
    output = Path(out_dir) if out_dir else ROOT / "results/runs" / datetime.now().strftime("cnn_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, output / "best.pt")
    np.savez(output / "preprocessing.npz", mean=transform.mean, std=transform.std)
    metadata = dict(config=asdict(cfg), best_epoch=best_epoch, stationary_bias=best_bias,
                    majority_class=majority, history=history, validation_baselines=baselines,
                    validation_scores=best_scores, validation_raw_scores=best_raw_scores,
                    features=datasets["train"].x.shape[1], feature_mode="supplied_144",
                    label_alignment="released", device=str(device))
    (output / "training.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return dict(cfg=cfg, model=model, transform=transform, bias=best_bias, majority=majority,
                history=history, best_epoch=best_epoch, output=output, validation_baselines=baselines)


def load_cnn_run(output, device=None):
    """Restore architecture, weights, training-only scaling, and frozen decision rule."""
    output = Path(output)
    metadata = json.loads((output / "training.json").read_text(encoding="utf-8"))
    cfg = CNNConfig(**metadata["config"])
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if metadata["features"] not in (72, 144):
        raise ValueError("Unknown checkpoint feature layout")
    transform = BookTransform() if metadata["features"] == 72 else SuppliedFeatureTransform()
    with np.load(output / "preprocessing.npz") as z:
        transform.mean, transform.std = z["mean"].copy(), z["std"].copy()
        if metadata["features"] == 72:
            transform.volume_scale = float(z["volume_scale"])
    model = TemporalLOB_CNN(metadata["features"], cfg.channels, cfg.dropout).to(device)
    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    model.eval()
    return dict(cfg=cfg, model=model, transform=transform, bias=metadata["stationary_bias"],
                majority=metadata["majority_class"], history=metadata["history"],
                best_epoch=metadata["best_epoch"], output=output,
                validation_baselines=metadata["validation_baselines"])


def evaluate_test(run):
    """Run after model selection; all baselines use exactly the CNN's target rows."""
    cfg, model = run["cfg"], run["model"]
    device = next(model.parameters()).device
    report = {}
    for day in cfg.test_days:
        book, y, segment = read_day(day, cfg)
        ds = CNNWindows(run["transform"].transform(book, segment), y, segment, cfg)
        logits, targets = predict(model, make_loader(ds, cfg), device)
        # Preserve raw scores once for report curves without another inference pass.
        np.savez_compressed(run["output"] / f"predictions_day{day}.npz",
                            logits=logits, targets=targets, window_ends=ds.ends,
                            segment=segment[ds.ends])
        raw_scores = classification_scores(targets, logits.argmax(1))
        logits[:, 1] += run["bias"]
        scores = classification_scores(targets, logits.argmax(1))
        baselines = baseline_scores(book, y, ds, run["majority"])
        report[f"day{day}"] = dict(windows=len(ds), cnn=scores, cnn_raw=raw_scores, **baselines,
                                  accuracy_gain_over_majority=scores["accuracy"]-baselines["majority"]["accuracy"])
    (run["output"] / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
