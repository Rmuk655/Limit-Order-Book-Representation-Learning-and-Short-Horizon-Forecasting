"""Pairwise cross-instrument evaluation for DeepLOB-style PyTorch models.

Input contract
--------------
Provide one entry per instrument:
    stock_loaders = {
        "stock_0": {"train": train_loader_0,
                    "val": val_loader_0,
                    "test": test_loader_0},
        ...
    }
Each loader yields (x, y), with x shaped [B, 1, T, 40] and integer labels
0=down, 1=stationary, 2=up. Use chronological, instrument-specific splits.

The main experiment trains one model per source instrument and evaluates each
source-trained model on every target instrument. The output is an NxN matrix:
rows=training/source stock, columns=test/target stock. Diagonal entries are
same-stock future-period baselines; off-diagonal entries are transfer results.

For correct CrossEntropyLoss training, model_factory should create a model
whose forward() returns raw logits. For the original reference DeepLOB model,
change the end of forward() from softmax(fc1(x)) to return fc1(x). Set
outputs_are_probabilities=True only when you intentionally retain a model that
returns probabilities; training then uses NLL loss on log probabilities.

IMPORTANT: This module does not infer FI-2010 stock boundaries from the pooled
CF files. You must construct the five stock-specific datasets/loaders first.
"""

from __future__ import annotations

import copy
import random
import re
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from torch import nn


SPLITS = ("train", "val", "test")
CLASS_LABELS = [0, 1, 2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_scores(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    scores = model(x)
    if not isinstance(scores, torch.Tensor) or scores.ndim != 2 or scores.shape[1] != 3:
        raise ValueError("Model must return a [batch, 3] tensor for the 3 LOB classes.")
    return scores


def _probabilities(scores: torch.Tensor, outputs_are_probabilities: bool) -> torch.Tensor:
    if outputs_are_probabilities:
        p = scores.clamp_min(1e-8)
        return p / p.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return torch.softmax(scores, dim=1).clamp_min(1e-8)


def _loss(scores: torch.Tensor, y: torch.Tensor,
          outputs_are_probabilities: bool,
          class_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    if outputs_are_probabilities:
        return F.nll_loss(torch.log(scores.clamp_min(1e-8)), y, weight=class_weights)
    return F.cross_entropy(scores, y, weight=class_weights)


def _validate_loaders(stock_loaders: Mapping[str, Mapping[str, Any]]) -> None:
    if len(stock_loaders) < 2:
        raise ValueError("Need at least two instrument-specific loader sets for transfer analysis.")
    for stock, parts in stock_loaders.items():
        missing = [split for split in SPLITS if split not in parts]
        if missing:
            raise ValueError(f"{stock!r} is missing loader split(s): {missing}")
        for split in SPLITS:
            if not hasattr(parts[split], "__iter__"):
                raise TypeError(f"Loader {stock!r}/{split} is not iterable.")


def evaluate_loader(model: nn.Module, loader, device: torch.device,
                    outputs_are_probabilities: bool = False) -> Dict[str, float]:
    """Evaluate one instrument loader with class-imbalance-aware metrics."""
    model.eval()
    score_chunks, y_chunks = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float32)
            y = y.to(device=device, dtype=torch.long)
            if x.ndim != 4 or x.shape[1] != 1 or x.shape[-1] != 40:
                raise ValueError(f"Expected inputs [B,1,T,40], received {tuple(x.shape)}")
            score_chunks.append(_model_scores(model, x).detach())
            y_chunks.append(y.detach())
    if not score_chunks:
        raise ValueError("Evaluation loader returned no batches.")

    scores = torch.cat(score_chunks, dim=0)
    y_true = torch.cat(y_chunks, dim=0).cpu().numpy()
    probs = _probabilities(scores, outputs_are_probabilities).cpu().numpy()
    y_pred = probs.argmax(axis=1)
    return {
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "nll": float(log_loss(y_true, probs, labels=CLASS_LABELS)),
        "class_0_fraction": float(np.mean(y_true == 0)),
        "class_1_fraction": float(np.mean(y_true == 1)),
        "class_2_fraction": float(np.mean(y_true == 2)),
    }


def _train_one_source(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    outputs_are_probabilities: bool,
    class_weights: Optional[torch.Tensor],
) -> Tuple[nn.Module, int, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device=device, dtype=torch.float32)
            y = y.to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            scores = _model_scores(model, x)
            loss = _loss(scores, y, outputs_are_probabilities, class_weights)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device=device, dtype=torch.float32)
                y = y.to(device=device, dtype=torch.long)
                scores = _model_scores(model, x)
                val_losses.append(float(_loss(
                    scores, y, outputs_are_probabilities, class_weights
                ).item()))
        if not val_losses:
            raise ValueError("Validation loader returned no batches.")
        val_loss = float(np.mean(val_losses))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, best_val_loss


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "stock"


def run_pairwise_transfer(
    stock_loaders: Mapping[str, Mapping[str, Any]],
    model_factory: Callable[[], nn.Module],
    out_dir: str = "pairwise_transfer_results",
    device: Optional[torch.device] = None,
    epochs: int = 30,
    patience: int = 5,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.0,
    seed: int = 123,
    outputs_are_probabilities: bool = False,
    class_weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Train one source-only model per instrument, then test every target.

    Returns a dictionary with:
      - pairwise: long-form source-target metrics DataFrame
      - matrices: metric name -> wide source x target DataFrame
      - models: each trained source-stock model
      - training: best epoch/validation loss by source stock

    Preprocessing must be fixed before this call. Apply each source model's
    training-fitted normalization parameters to its target data, or use a
    documented dataset-wide transformation. Do not fit on target test data.
    """
    _validate_loaders(stock_loaders)
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive.")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = list(stock_loaders.keys())

    cw = None
    if class_weights is not None:
        cw = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        if cw.shape != (3,):
            raise ValueError("class_weights must contain exactly 3 weights.")

    models: Dict[str, nn.Module] = {}
    training_rows = []
    metric_rows = []

    for source_idx, source in enumerate(names):
        set_seed(seed + source_idx)
        model = model_factory().to(device)
        model, best_epoch, best_val_loss = _train_one_source(
            model=model,
            train_loader=stock_loaders[source]["train"],
            val_loader=stock_loaders[source]["val"],
            device=device,
            epochs=epochs,
            patience=patience,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            outputs_are_probabilities=outputs_are_probabilities,
            class_weights=cw,
        )
        models[source] = model
        checkpoint_path = out / f"model_trained_on_{_slug(source)}.pt"
        torch.save(model.state_dict(), checkpoint_path)
        training_rows.append({
            "source_stock": source,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "checkpoint": checkpoint_path.name,
            "n_train": len(stock_loaders[source]["train"].dataset),
            "n_val": len(stock_loaders[source]["val"].dataset),
        })

        for target in names:
            metrics = evaluate_loader(
                model,
                stock_loaders[target]["test"],
                device=device,
                outputs_are_probabilities=outputs_are_probabilities,
            )
            metric_rows.append({
                "source_stock": source,
                "target_stock": target,
                "is_same_stock": bool(source == target),
                **metrics,
            })

    pairwise = pd.DataFrame(metric_rows)
    training = pd.DataFrame(training_rows)
    pairwise.to_csv(out / "pairwise_transfer_long.csv", index=False)
    training.to_csv(out / "source_training_summary.csv", index=False)

    matrices: Dict[str, pd.DataFrame] = {}
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "nll"):
        matrix = pairwise.pivot(index="source_stock", columns="target_stock", values=metric)
        matrix = matrix.reindex(index=names, columns=names)
        matrices[metric] = matrix
        matrix.to_csv(out / f"matrix_{metric}.csv")

    return {"pairwise": pairwise, "matrices": matrices,
            "models": models, "training": training}
