"""Captum analysis helpers for the PyTorch DeepLOB reference notebook.

Expected input: float tensor [B, 1, T, 40]. Expected labels: class IDs 0, 1, 2.
This module is an add-on: it does not change the model or data preprocessing.

Install: pip install captum pandas scikit-learn
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from captum.attr import IntegratedGradients, Occlusion
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss


# IMPORTANT: adjust this list if your local dataset's 40-column order differs.
# This assumes four consecutive columns per LOB level: ask price, ask size,
# bid price, bid size. Verify it against the exact dataset/preprocessing first.
LOB_FEATURE_NAMES = [
    name
    for level in range(1, 11)
    for name in (
        f"ask_price_L{level}", f"ask_size_L{level}",
        f"bid_price_L{level}", f"bid_size_L{level}",
    )
]


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def validate_lob_batch(x: torch.Tensor) -> None:
    if x.ndim != 4 or x.shape[1] != 1 or x.shape[-1] != 40:
        raise ValueError(f"Expected input [B, 1, T, 40], received {tuple(x.shape)}")


def _scores(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return model outputs as scores suitable for attribution.

    The original notebook's model returns softmax probabilities. For a model
    changed to return logits, the same API still works, but users should be
    consistent about the chosen target score across experiments.
    """
    return model(x)


def predicted_targets(model: nn.Module, x: torch.Tensor) -> list[int]:
    model.eval()
    with torch.no_grad():
        return _scores(model, x).argmax(dim=1).detach().cpu().tolist()


def collect_examples(loader, max_examples: int = 512,
                     device: Optional[torch.device] = None):
    """Collect a capped batch from a non-shuffled validation/test loader."""
    xs, ys, n = [], [], 0
    for x, y in loader:
        take = min(len(x), max_examples - n)
        if take <= 0:
            break
        if device is not None:
            x, y = x.to(device), y.to(device)
        xs.append(x[:take].float())
        ys.append(y[:take].long())
        n += take
        if n >= max_examples:
            break
    if not xs:
        raise ValueError("The loader returned no examples.")
    return torch.cat(xs), torch.cat(ys)


def integrated_gradients(model: nn.Module, x: torch.Tensor,
                         target: Optional[int] = None,
                         baseline: Optional[torch.Tensor] = None,
                         n_steps: int = 32) -> torch.Tensor:
    """Return signed Integrated Gradients attributions shaped like x.

    target=None explains each example's predicted class; target=0/1/2 explains
    that same class for every example. Baselines are in model-input space.
    Start with zeros only as a reference and compare against other meaningful
    baselines because a zero LOB state may be unrealistic.
    """
    model.eval()
    device = model_device(model)
    x = x.to(device).float()
    validate_lob_batch(x)
    if baseline is None:
        baseline = torch.zeros_like(x)
    else:
        baseline = baseline.to(device).float()
        if baseline.shape not in (x.shape, (1, 1, x.shape[2], 40), (1, 1, 1, 40)):
            raise ValueError("baseline must have shape x, [1,1,T,40], or [1,1,1,40]")

    chosen_target = predicted_targets(model, x) if target is None else int(target)
    explainer = IntegratedGradients(lambda inp: _scores(model, inp))
    # Captum supports a list of target IDs for per-example targets.
    attr = explainer.attribute(
        x, baselines=baseline, target=chosen_target,
        n_steps=n_steps, internal_batch_size=max(1, len(x)),
    )
    return attr


def summarize_attributions(attr: torch.Tensor,
                            feature_names: Sequence[str] = LOB_FEATURE_NAMES):
    """Return feature-level and time-step-level mean absolute attributions."""
    if attr.ndim != 4 or attr.shape[1] != 1 or attr.shape[-1] != 40:
        raise ValueError("attr must have shape [B,1,T,40]")
    if len(feature_names) != 40:
        raise ValueError("feature_names must contain 40 names")
    # mean over examples, channel, and time for each input column
    by_feature = attr.detach().abs().mean(dim=(0, 1, 2)).cpu().numpy()
    feature_df = pd.DataFrame({
        "feature_index": np.arange(40),
        "feature": list(feature_names),
        "mean_abs_attribution": by_feature,
    }).sort_values("mean_abs_attribution", ascending=False, ignore_index=True)

    # time index 0 = oldest row in the window; T-1 = most recent row
    by_time = attr.detach().abs().mean(dim=(0, 1, 3)).cpu().numpy()
    T = len(by_time)
    time_df = pd.DataFrame({
        "time_index_oldest_to_newest": np.arange(T),
        "steps_ago": np.arange(T - 1, -1, -1),
        "mean_abs_attribution": by_time,
    })
    return feature_df, time_df


def lob_level_summary(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate columns 4*i:4*i+4 into levels (requires verified column order)."""
    ordered = feature_df.set_index("feature_index").sort_index()
    rows = []
    for level in range(1, 11):
        start = (level - 1) * 4
        vals = ordered.loc[list(range(start, start + 4)), "mean_abs_attribution"].to_numpy()
        rows.append({
            "level": level,
            "mean_abs_attribution": float(vals.mean()),
            "sum_abs_attribution": float(vals.sum()),
        })
    return pd.DataFrame(rows)


def _batched_scores(model: nn.Module, x: torch.Tensor, batch_size: int = 128):
    chunks = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            chunks.append(_scores(model, x[start:start + batch_size]))
    return torch.cat(chunks, dim=0)


def metrics_from_scores(scores: torch.Tensor, y: torch.Tensor,
                        outputs_are_probabilities: bool = True) -> dict:
    """Compute imbalance-aware metrics. Set outputs_are_probabilities=False
    if your model returns logits rather than probabilities.
    """
    if outputs_are_probabilities:
        probs = scores.clamp(1e-8, 1.0)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        probs = torch.softmax(scores, dim=1).clamp(1e-8, 1.0)
    yt = y.detach().cpu().numpy()
    pn = probs.detach().cpu().numpy()
    pred = pn.argmax(axis=1)
    return {
        "n": int(len(yt)),
        "accuracy": float(accuracy_score(yt, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
        "macro_f1": float(f1_score(yt, pred, average="macro", zero_division=0)),
        "nll": float(log_loss(yt, pn, labels=[0, 1, 2])),
        "class_0_fraction": float(np.mean(yt == 0)),
        "class_1_fraction": float(np.mean(yt == 1)),
        "class_2_fraction": float(np.mean(yt == 2)),
    }


def evaluate_loader(model: nn.Module, loader,
                    device: Optional[torch.device] = None,
                    outputs_are_probabilities: bool = True) -> dict:
    """Evaluate a chronological test loader; set False if model returns logits."""
    model.eval()
    device = device or model_device(model)
    scores_all, labels_all = [], []
    with torch.no_grad():
        for x, y in loader:
            scores_all.append(_scores(model, x.to(device).float()).cpu())
            labels_all.append(y.to(device).long().cpu())
    if not scores_all:
        raise ValueError("Loader returned no batches")
    return metrics_from_scores(torch.cat(scores_all), torch.cat(labels_all),
                               outputs_are_probabilities=outputs_are_probabilities)


def feature_ablation(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                     baseline: Optional[torch.Tensor] = None,
                     feature_names: Sequence[str] = LOB_FEATURE_NAMES,
                     batch_size: int = 128,
                     outputs_are_probabilities: bool = True) -> pd.DataFrame:
    """Replace each input column across the full history with baseline and
    report the change in balanced accuracy and NLL. This is a perturbation test,
    not a causal effect; correlated features can substitute for one another.
    """
    model.eval()
    device = model_device(model)
    x, y = x.to(device).float(), y.to(device).long()
    validate_lob_batch(x)
    if len(feature_names) != 40:
        raise ValueError("feature_names must have 40 entries")
    if baseline is None:
        baseline = torch.zeros((1, 1, 1, 40), device=device)
    else:
        baseline = baseline.to(device).float()
    base_scores = _batched_scores(model, x, batch_size)
    base = metrics_from_scores(base_scores, y, outputs_are_probabilities=outputs_are_probabilities)
    rows = []
    for j, name in enumerate(feature_names):
        z = x.clone()
        z[..., j] = baseline[..., j]
        scores = _batched_scores(model, z, batch_size)
        changed = metrics_from_scores(scores, y, outputs_are_probabilities=outputs_are_probabilities)
        rows.append({
            "feature_index": j,
            "feature": name,
            "balanced_accuracy_drop": base["balanced_accuracy"] - changed["balanced_accuracy"],
            "macro_f1_drop": base["macro_f1"] - changed["macro_f1"],
            "nll_increase": changed["nll"] - base["nll"],
        })
    return pd.DataFrame(rows).sort_values("balanced_accuracy_drop", ascending=False)


def ablate_groups(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                  groups: Mapping[str, Sequence[int]],
                  baseline: Optional[torch.Tensor] = None,
                  batch_size: int = 128,
                  outputs_are_probabilities: bool = True) -> pd.DataFrame:
    """Group ablation for book levels, prices/sizes, or other named features."""
    model.eval()
    device = model_device(model)
    x, y = x.to(device).float(), y.to(device).long()
    if baseline is None:
        baseline = torch.zeros((1, 1, 1, 40), device=device)
    else:
        baseline = baseline.to(device).float()
    p0 = _batched_scores(model, x, batch_size)
    m0 = metrics_from_scores(p0, y, outputs_are_probabilities=outputs_are_probabilities)
    rows = []
    for name, cols in groups.items():
        cols = list(cols)
        if not cols or any(c < 0 or c >= 40 for c in cols):
            raise ValueError(f"Invalid columns in group {name}: {cols}")
        z = x.clone()
        z[..., cols] = baseline[..., cols]
        p = _batched_scores(model, z, batch_size)
        m = metrics_from_scores(p, y, outputs_are_probabilities=outputs_are_probabilities)
        rows.append({
            "group": name,
            "balanced_accuracy_drop": m0["balanced_accuracy"] - m["balanced_accuracy"],
            "macro_f1_drop": m0["macro_f1"] - m["macro_f1"],
            "nll_increase": m["nll"] - m0["nll"],
        })
    return pd.DataFrame(rows).sort_values("balanced_accuracy_drop", ascending=False)


def default_lob_groups() -> Dict[str, list[int]]:
    """Grouping assumes four consecutive columns per level; verify first."""
    groups = {f"level_{level}": list(range((level - 1) * 4, level * 4))
              for level in range(1, 11)}
    groups.update({
        "top_1_level": list(range(4)),
        "top_3_levels": list(range(12)),
        "levels_4_to_10": list(range(12, 40)),
        "even_columns": list(range(0, 40, 2)),
        "odd_columns": list(range(1, 40, 2)),
    })
    return groups


def history_occlusion(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                      widths: Sequence[int] = (1, 5, 10, 20, 50),
                      baseline_value: float = 0.0,
                      stride: Optional[int] = None,
                      batch_size: int = 128) -> pd.DataFrame:
    """Use Captum Occlusion to measure the effect of hiding temporal windows.

    The occlusion window spans the selected number of historical rows and all
    40 features. Averages importance over window positions and examples.
    """
    model.eval()
    device = model_device(model)
    x, y = x.to(device).float(), y.to(device).long()
    validate_lob_batch(x)
    rows = []
    for width in widths:
        if width < 1 or width > x.shape[2]:
            continue
        temporal_stride = stride or max(1, width // 2)
        occ = Occlusion(lambda inp: _scores(model, inp))
        targets = predicted_targets(model, x)
        attr = occ.attribute(
            x,
            sliding_window_shapes=(1, width, 40),
            strides=(1, temporal_stride, 40),
            baselines=baseline_value,
            target=targets,
        )
        # Captum returns attributions on input shape. Sum the importance across
        # all windows as a descriptive score; overlapping windows are correlated.
        rows.append({
            "window_length": int(width),
            "mean_abs_occlusion_attribution": float(attr.detach().abs().mean().cpu()),
            "mean_signed_attribution": float(attr.detach().mean().cpu()),
        })
    return pd.DataFrame(rows)



def history_window_ablation(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                            widths: Sequence[int] = (5, 10, 20, 50),
                            baseline_value: float = 0.0, stride: Optional[int] = None,
                            batch_size: int = 128,
                            outputs_are_probabilities: bool = True) -> pd.DataFrame:
    """Mask a contiguous historical window across all 40 features and measure
    the predictive-metric drop. Larger average drops indicate that the masked
    intervals carried more predictive information. Repeated overlapping windows
    are correlated, so treat this as a diagnostic rather than a significance test.
    """
    model.eval()
    device = model_device(model)
    x, y = x.to(device).float(), y.to(device).long()
    validate_lob_batch(x)
    p0 = _batched_scores(model, x, batch_size)
    base = metrics_from_scores(p0, y, outputs_are_probabilities=outputs_are_probabilities)
    T = x.shape[2]
    rows = []
    for width in widths:
        if width < 1 or width > T:
            continue
        step = stride or max(1, width // 2)
        starts = list(range(0, T - width + 1, step))
        if starts[-1] != T - width:
            starts.append(T - width)
        for start in starts:
            z = x.clone()
            z[:, :, start:start + width, :] = baseline_value
            pm = _batched_scores(model, z, batch_size)
            changed = metrics_from_scores(pm, y, outputs_are_probabilities=outputs_are_probabilities)
            rows.append({
                "window_length": int(width),
                "start_index_oldest_to_newest": int(start),
                "end_index_exclusive": int(start + width),
                "balanced_accuracy_drop": base["balanced_accuracy"] - changed["balanced_accuracy"],
                "macro_f1_drop": base["macro_f1"] - changed["macro_f1"],
                "nll_increase": changed["nll"] - base["nll"],
            })
    return pd.DataFrame(rows)


def extract_lstm_embeddings(model: nn.Module, loader,
                            device: Optional[torch.device] = None,
                            max_examples: Optional[int] = None):
    """Extract the final LSTM timestep via a forward hook for frozen probes.

    In this DeepLOB model, the LSTM output is a tuple (sequence, states).
    Returns (embeddings [N, hidden_size], labels [N]).
    """
    device = device or model_device(model)
    model.eval()
    captured = []
    def hook(_module, _inputs, output):
        seq = output[0]
        captured.append(seq[:, -1, :].detach().cpu())
    handle = model.lstm.register_forward_hook(hook)
    ys, xs, n = [], [], 0
    try:
        with torch.no_grad():
            for x, y in loader:
                if max_examples is not None:
                    take = min(len(x), max_examples - n)
                    if take <= 0:
                        break
                    x, y = x[:take], y[:take]
                model(x.to(device).float())
                ys.append(y.detach().cpu().long())
                n += len(y)
    finally:
        handle.remove()
    if not captured:
        raise ValueError("No batches were processed")
    return torch.cat(captured).numpy(), torch.cat(ys).numpy()



def fit_normalizer(raw_train_matrix: np.ndarray, mode: str = "zscore") -> dict:
    """Fit per-feature normalization using TRAIN features only.

    Input follows the reference notebook's [45, N] layout: first 40 rows are
    LOB features and last 5 rows are labels. For already decimal-precision
    normalized data, use mode="identity" as the reference setting.
    """
    a = np.asarray(raw_train_matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 45:
        raise ValueError("Expected FI-2010-style matrix [>=45 rows, observations]")
    x = a[:40, :]
    if mode == "identity":
        return {"mode": mode}
    if mode == "zscore":
        center = x.mean(axis=1, keepdims=True)
        scale = x.std(axis=1, keepdims=True)
    elif mode == "robust":
        center = np.median(x, axis=1, keepdims=True)
        q75, q25 = np.percentile(x, [75, 25], axis=1, keepdims=True)
        scale = q75 - q25
    else:
        raise ValueError("mode must be 'identity', 'zscore', or 'robust'")
    scale = np.where(scale < 1e-8, 1.0, scale)
    return {"mode": mode, "center": center, "scale": scale}


def apply_normalizer(raw_matrix: np.ndarray, stats: dict) -> np.ndarray:
    """Apply a train-fitted normalizer to a [45, N] matrix; labels are untouched."""
    a = np.asarray(raw_matrix, dtype=np.float64).copy()
    if a.ndim != 2 or a.shape[0] < 45:
        raise ValueError("Expected FI-2010-style matrix [>=45 rows, observations]")
    if stats["mode"] == "identity":
        return a
    a[:40, :] = (a[:40, :] - stats["center"]) / stats["scale"]
    return a


def make_class_weights(y_train: Sequence[int], num_classes: int = 3,
                       device: Optional[torch.device] = None) -> torch.Tensor:
    """Inverse-frequency weights for CrossEntropyLoss; estimate on TRAIN only."""
    y = np.asarray(y_train, dtype=int)
    counts = np.bincount(y, minlength=num_classes).astype(float)
    if np.any(counts == 0):
        raise ValueError(f"At least one class is absent from train split: {counts}")
    weights = len(y) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_feature_attribution_baseline(x_train: torch.Tensor,
                                      mode: str = "train_mean") -> torch.Tensor:
    """Return a feature-wise baseline [1,1,1,40] computed from train inputs only."""
    validate_lob_batch(x_train)
    if mode == "zeros":
        return torch.zeros((1, 1, 1, 40), device=x_train.device)
    if mode == "train_mean":
        return x_train.float().mean(dim=(0, 1, 2), keepdim=True)
    raise ValueError("mode must be 'zeros' or 'train_mean'")


def run_captum_report(model: nn.Module, test_loader, out_dir: str = "captum_results",
                      max_examples: int = 256,
                      outputs_are_probabilities: bool = True) -> dict:
    """Run the recommended first-pass test-set report and save CSV tables."""
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = model_device(model)
    x, y = collect_examples(test_loader, max_examples=max_examples, device=device)
    attr = integrated_gradients(model, x, n_steps=32)
    feature_df, time_df = summarize_attributions(attr)
    levels_df = lob_level_summary(feature_df)
    ablated_features = feature_ablation(model, x, y,
                                        outputs_are_probabilities=outputs_are_probabilities)
    ablated_groups = ablate_groups(model, x, y, default_lob_groups(),
                                   outputs_are_probabilities=outputs_are_probabilities)
    temporal = history_occlusion(model, x, y)
    temporal_ablation = history_window_ablation(
        model, x, y, outputs_are_probabilities=outputs_are_probabilities
    )
    feature_df.to_csv(out / "integrated_gradients_features.csv", index=False)
    time_df.to_csv(out / "integrated_gradients_time.csv", index=False)
    levels_df.to_csv(out / "integrated_gradients_levels.csv", index=False)
    ablated_features.to_csv(out / "feature_ablation.csv", index=False)
    ablated_groups.to_csv(out / "group_ablation.csv", index=False)
    temporal.to_csv(out / "history_occlusion.csv", index=False)
    temporal_ablation.to_csv(out / "history_window_ablation.csv", index=False)
    return {
        "feature_attributions": feature_df,
        "time_attributions": time_df,
        "level_attributions": levels_df,
        "feature_ablation": ablated_features,
        "group_ablation": ablated_groups,
        "history_occlusion": temporal,
        "history_window_ablation": temporal_ablation,
    }


if __name__ == "__main__":
    print("Import this module from the DeepLOB notebook and call run_captum_report(model, test_loader).")
