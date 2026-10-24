#!/usr/bin/env python3
"""Generate LOB-level and historical-context attribution visualizations for Setup 2.

Place this script inside deeplob_captum_bundle/ next to reproduce_setup2.py and
captum_wrapper.py. It reuses existing Setup 2 checkpoints; it does NOT train models.

Outputs per horizon:
  - LOB-level/time heatmap, per-level and recency plots, cumulative-history percentage curve
  - history-window masking/ablation plots
  - CSV files with underlying attribution and ablation data

Combined plots across all requested horizons:
  - ig_cumulative_history_across_horizons.png: cumulative historical attribution (%)
  - ig_cumulative_depth_levels_across_horizons.png: cumulative depth-level attribution (%)
  - level_importance_across_horizons.png: mean absolute IG heatmap

This is the single runner script for computation and plotting. It reuses existing
checkpoints and does not train models.

Important interpretation:
  The Setup 2 checkpoints were trained with T=100. This script studies attribution
  by timestep and the effect of masking spans of several lengths inside that 100-row
  input. It does NOT substitute for separately training models with T=20, 50, 100
  when answering the formal history-length ablation question.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

import reproduce_setup2 as setup2
import captum_wrapper as cw

CLASS_NAMES = np.array(["up", "stationary", "down"])


def _load_checkpoint(model, checkpoint_path: Path, device: torch.device) -> dict:
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:  # older PyTorch versions
        ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()
    return ckpt if isinstance(ckpt, dict) else {}


def _save_ig_plots(attr: torch.Tensor, out_dir: Path, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize |IG| into (time x feature), (time x level) and recency-bin tables."""
    # attr shape: [examples, 1, T, 40]; average absolute attribution across examples.
    feat_time = attr.detach().abs().mean(dim=(0, 1)).cpu().numpy()  # [T, 40]
    T, n_features = feat_time.shape
    if n_features != 40:
        raise ValueError(f"Expected 40 features, got {n_features}")

    # Project data convention: four consecutive features per level:
    # ask price, ask volume/size, bid price, bid volume/size.
    # Each time/level cell averages the four feature attributions for that level.
    level_time = np.column_stack([
        feat_time[:, level * 4:(level + 1) * 4].mean(axis=1)
        for level in range(10)
    ])  # [T, 10]
    lags = np.arange(T - 1, -1, -1)  # row position mapped to snapshots ago (0 = most recent)

    # Long-form table to make the heatmap values reproducible/reusable.
    level_rows = []
    for time_pos in range(T):
        for level in range(10):
            level_rows.append({
                "time_index_oldest_to_newest": time_pos,
                "steps_ago": int(lags[time_pos]),
                "level": level + 1,
                "mean_abs_ig": float(level_time[time_pos, level]),
            })
    level_time_df = pd.DataFrame(level_rows)
    level_time_df.to_csv(out_dir / "integrated_gradients_level_by_history.csv", index=False)

    level_summary = pd.DataFrame({
        "level": np.arange(1, 11),
        "mean_abs_ig": level_time.mean(axis=0),
        "sum_abs_ig_over_history": level_time.sum(axis=0),
    }).sort_values("level")
    level_summary.to_csv(out_dir / "integrated_gradients_level_summary.csv", index=False)

    feature_summary = pd.DataFrame({
        "feature_index": np.arange(40),
        "feature": cw.LOB_FEATURE_NAMES,
        "mean_abs_ig": feat_time.mean(axis=0),
    }).sort_values("mean_abs_ig", ascending=False)
    feature_summary.to_csv(out_dir / "integrated_gradients_feature_summary.csv", index=False)

    # 1) Heatmap: history location (x) x LOB level (y). Most recent is on the right.
    fig, ax = plt.subplots(figsize=(13, 5.8), constrained_layout=True)
    im = ax.imshow(level_time.T, aspect="auto", origin="lower", interpolation="nearest")
    tick_pos = np.linspace(0, T - 1, min(6, T), dtype=int)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([str(int(lags[p])) for p in tick_pos])
    ax.set_yticks(np.arange(10))
    ax.set_yticklabels([f"L{i}" for i in range(1, 11)])
    ax.set_xlabel("Snapshots before prediction (0 = most recent; larger = older)")
    ax.set_ylabel("LOB depth level")
    ax.set_title(f"DeepLOB Integrated Gradients by LOB level and history position (h={horizon})")
    fig.colorbar(im, ax=ax, label="Mean absolute IG (averaged over 4 features)")
    fig.savefig(out_dir / "ig_level_by_history_heatmap.png", dpi=180)
    plt.close(fig)

    # 2) Overall attribution by LOB level.
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ax.bar(level_summary["level"], level_summary["mean_abs_ig"])
    ax.set_xticks(np.arange(1, 11))
    ax.set_xlabel("LOB level (1 = best bid/ask level)")
    ax.set_ylabel("Mean absolute IG per feature-time cell")
    ax.set_title(f"Integrated Gradients attribution by LOB level (h={horizon})")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(out_dir / "ig_mean_by_level.png", dpi=180)
    plt.close(fig)

    # 3) Aggregate attribution by recency ranges. Also preserve total mass in CSV.
    # Bins refer to input timesteps, not separate models trained with different T.
    bin_edges = [(0, 5), (5, 10), (10, 20), (20, 50), (50, T)]
    recency_rows = []
    for lo, hi in bin_edges:
        hi = min(hi, T)
        mask = (lags >= lo) & (lags < hi)
        if not mask.any():
            continue
        vals = feat_time[mask, :]
        recency_rows.append({
            "steps_ago_range": f"{lo}-{hi - 1}",
            "steps_ago_min": lo,
            "steps_ago_max_inclusive": hi - 1,
            "n_time_steps": int(mask.sum()),
            "mean_abs_ig_per_input": float(vals.mean()),
            "sum_abs_ig_over_bin": float(vals.sum()),
        })
    recency_df = pd.DataFrame(recency_rows)
    recency_df.to_csv(out_dir / "integrated_gradients_recency_bins.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.bar(recency_df["steps_ago_range"], recency_df["mean_abs_ig_per_input"])
    ax.set_xlabel("History range (snapshots ago; 0 is most recent)")
    ax.set_ylabel("Mean absolute IG per input value")
    ax.set_title(f"Attribution strength by historical recency (h={horizon})")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(out_dir / "ig_attribution_by_recency_bin.png", dpi=180)
    plt.close(fig)

    # Cumulative attribution mass contained in the most recent K snapshots.
    # This characterizes the existing T-length model; it is not a substitute
    # for training separate models with different input history lengths.
    total_mass = float(feat_time.sum())
    cumulative_rows = []
    for k in sorted(set(int(v) for v in (1, 5, 10, 20, 50, T) if 1 <= v <= T)):
        recent_mask = lags < k
        mass = float(feat_time[recent_mask, :].sum())
        cumulative_rows.append({
            "most_recent_history_snapshots": k,
            "sum_abs_ig_in_recent_history": mass,
            "fraction_total_abs_ig_in_recent_history": mass / total_mass if total_mass else 0.0,
            "mean_abs_ig_per_input_in_recent_history": float(feat_time[recent_mask, :].mean()),
        })
    cumulative_df = pd.DataFrame(cumulative_rows)
    cumulative_df.to_csv(out_dir / "integrated_gradients_cumulative_history_lengths.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    ax.plot(cumulative_df["most_recent_history_snapshots"],
            100 * cumulative_df["fraction_total_abs_ig_in_recent_history"],
            marker="o")
    ax.set_xscale("log")
    ax.set_xticks(cumulative_df["most_recent_history_snapshots"])
    ax.set_xticklabels([str(v) for v in cumulative_df["most_recent_history_snapshots"]])
    ax.set_xlabel("Number of most recent snapshots included (K)")
    ax.set_ylabel("Share of total absolute IG in latest K snapshots (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Cumulative historical attribution (trained T={T}, h={horizon})")
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / "ig_cumulative_history_length.png", dpi=180)
    plt.close(fig)
    return level_summary, feature_summary, recency_df


def _window_ablation(model, x: torch.Tensor, y: torch.Tensor, baseline: torch.Tensor,
                     widths: list[int], out_dir: Path, horizon: int) -> pd.DataFrame:
    """Mask context intervals with a train-fitted feature baseline and measure metric drops."""
    model.eval()
    with torch.no_grad():
        base_scores = model(x)
    y_np = y.detach().cpu().numpy()
    pred0 = base_scores.argmax(dim=1).detach().cpu().numpy()
    base_bal_acc = float(balanced_accuracy_score(y_np, pred0))
    base_macro_f1 = float(f1_score(y_np, pred0, labels=[0, 1, 2], average="macro", zero_division=0))
    T = int(x.shape[2])
    rows = []
    for width in widths:
        if width <= 0 or width > T:
            continue
        stride = max(1, width // 2)
        starts = list(range(0, T - width + 1, stride))
        if not starts or starts[-1] != T - width:
            starts.append(T - width)
        for start in starts:
            masked = x.clone()
            masked[:, :, start:start + width, :] = baseline
            with torch.no_grad():
                scores = model(masked)
            pred = scores.argmax(dim=1).detach().cpu().numpy()
            rows.append({
                "horizon_ticks": horizon,
                "masked_window_length": width,
                "start_index_oldest_to_newest": start,
                "end_index_exclusive": start + width,
                "steps_ago_start": T - 1 - (start + width - 1),
                "steps_ago_end": T - 1 - start,
                "balanced_accuracy_drop": base_bal_acc - float(balanced_accuracy_score(y_np, pred)),
                "macro_f1_drop": base_macro_f1 - float(f1_score(y_np, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            })
        print(f"  masked history width {width}: {sum(r['masked_window_length'] == width for r in rows)} windows measured", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "history_window_ablation.csv", index=False)
    summary = df.groupby("masked_window_length").agg(
        balanced_accuracy_drop_mean=("balanced_accuracy_drop", "mean"),
        balanced_accuracy_drop_std_across_positions=("balanced_accuracy_drop", "std"),
        macro_f1_drop_mean=("macro_f1_drop", "mean"),
        macro_f1_drop_std_across_positions=("macro_f1_drop", "std"),
        n_positions=("start_index_oldest_to_newest", "count"),
    ).reset_index()
    summary.to_csv(out_dir / "history_window_ablation_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ax.plot(summary["masked_window_length"], summary["balanced_accuracy_drop_mean"], marker="o", label="Balanced accuracy drop")
    ax.plot(summary["masked_window_length"], summary["macro_f1_drop_mean"], marker="s", label="Macro-F1 drop")
    ax.axhline(0, linewidth=1, linestyle="--")
    ax.set_xlabel("Number of consecutive history rows masked")
    ax.set_ylabel("Baseline metric − metric after masking")
    ax.set_title(f"Sensitivity to masking history windows of different lengths (h={horizon})")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / "history_window_ablation_by_length.png", dpi=180)
    plt.close(fig)
    return df



def _plot_cumulative_history_across_horizons(out_root: Path, horizons: list[int]) -> None:
    """Plot cumulative historical IG as percentages, overlaying all horizons."""
    frames = []
    for horizon in horizons:
        csv_path = out_root / f"horizon_{horizon}" / "integrated_gradients_cumulative_history_lengths.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing cumulative-history data: {csv_path}")
        df = pd.read_csv(csv_path).sort_values("most_recent_history_snapshots")
        df["horizon_ticks"] = horizon
        df["attribution_percent"] = 100.0 * df["fraction_total_abs_ig_in_recent_history"]
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    csv_out = out_root / "cumulative_history_attribution_across_horizons.csv"
    png_out = out_root / "ig_cumulative_history_across_horizons.png"
    combined.to_csv(csv_out, index=False)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), constrained_layout=True)
    for horizon in horizons:
        curve = combined[combined["horizon_ticks"] == horizon].sort_values("most_recent_history_snapshots")
        ax.plot(curve["most_recent_history_snapshots"], curve["attribution_percent"],
                marker="o", linewidth=2, label=f"h={horizon}")
    xticks = sorted(int(v) for v in combined["most_recent_history_snapshots"].unique())
    ax.set_xscale("log")
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(v) for v in xticks])
    ax.set_xlabel("Number of most recent history snapshots included (K)")
    ax.set_ylabel("Cumulative share of total absolute IG (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Cumulative historical attribution across horizons (trained T=100)")
    ax.grid(alpha=0.25)
    ax.legend(title="Prediction horizon")
    fig.savefig(png_out, dpi=200)
    plt.close(fig)
    print(f"Saved combined history-percentage chart: {png_out}", flush=True)
    print(f"Saved data: {csv_out}", flush=True)


def _plot_cumulative_depth_across_horizons(combined_levels: pd.DataFrame, out_root: Path,
                                            horizons: list[int]) -> None:
    """Plot cumulative absolute IG mass captured by nearest depth levels (%)"""
    frames = []
    for horizon in horizons:
        curve = combined_levels[combined_levels["horizon_ticks"] == horizon].sort_values("level").copy()
        if curve.empty:
            raise ValueError(f"No level-attribution summaries for horizon {horizon}")
        mass = curve["sum_abs_ig_over_history"].astype(float).clip(lower=0)
        total = float(mass.sum())
        if total <= 0:
            raise ValueError(f"Total depth-level attribution is not positive for horizon {horizon}")
        curve["cumulative_depth_levels_included"] = curve["level"].astype(int)
        curve["cumulative_share_abs_ig_percent"] = mass.cumsum() / total * 100.0
        frames.append(curve[["horizon_ticks", "cumulative_depth_levels_included",
                             "cumulative_share_abs_ig_percent", "sum_abs_ig_over_history"]]
                      .rename(columns={"sum_abs_ig_over_history": "level_abs_ig_mass"}))
    data = pd.concat(frames, ignore_index=True)
    csv_out = out_root / "cumulative_depth_attribution_across_horizons.csv"
    png_out = out_root / "ig_cumulative_depth_levels_across_horizons.png"
    data.to_csv(csv_out, index=False)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), constrained_layout=True)
    for horizon in horizons:
        curve = data[data["horizon_ticks"] == horizon].sort_values("cumulative_depth_levels_included")
        ax.plot(curve["cumulative_depth_levels_included"], curve["cumulative_share_abs_ig_percent"],
                marker="o", linewidth=2, label=f"h={horizon}")
    n_levels = int(data["cumulative_depth_levels_included"].max())
    ax.set_xticks(list(range(1, n_levels + 1)))
    ax.set_xlabel("Number of nearest LOB depth levels included (K)")
    ax.set_ylabel("Cumulative share of total absolute IG (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Cumulative LOB depth-level attribution across horizons")
    ax.grid(alpha=0.25)
    ax.legend(title="Prediction horizon")
    fig.savefig(png_out, dpi=200)
    plt.close(fig)
    print(f"Saved combined depth-percentage chart: {png_out}", flush=True)
    print(f"Saved data: {csv_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("../data/processed"))
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("setup2_results"))
    ap.add_argument("--out-dir", type=Path, default=Path("captum_visualizations"))
    ap.add_argument("--horizons", type=int, nargs="+", choices=[10, 20, 30, 50, 100], default=[10, 20, 50])
    ap.add_argument("--T", type=int, default=100, help="Input history of existing Setup 2 checkpoints; defaults to 100")
    ap.add_argument("--max-examples", type=int, default=64, help="Number of evenly spaced test examples for IG and masking")
    ap.add_argument("--n-steps", type=int, default=32, help="Integrated Gradients steps")
    ap.add_argument("--history-widths", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100], help="Widths of historical intervals to mask within T")
    args = ap.parse_args()

    if args.T < 20:
        ap.error("The reference DeepLOB convolution stack requires T >= 20")
    if args.max_examples < 1 or args.n_steps < 1:
        ap.error("--max-examples and --n-steps must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}\nData directory: {data_dir}\nCheckpoint directory: {checkpoint_dir}\nOutput: {out_root}", flush=True)

    train_path = setup2.resolve_file(data_dir, setup2.TRAIN_STEM)
    train_matrix = setup2.load_fi2010_matrix(train_path)
    test_paths = [setup2.resolve_file(data_dir, stem) for stem in setup2.TEST_STEMS]
    test_matrices = [setup2.load_fi2010_matrix(p) for p in test_paths]
    test_matrix = np.concatenate(test_matrices, axis=1)  # same pooled stream as Setup 2
    val_cut = int(np.floor(train_matrix.shape[1] * 0.8))
    # A feature-wise reference state estimated from training observations only.
    train_mean = torch.as_tensor(train_matrix[:40, :val_cut].mean(axis=1), dtype=torch.float32, device=device).reshape(1, 1, 1, 40)

    all_level_summaries = []
    for horizon in args.horizons:
        print(f"\n=== Horizon {horizon} ===", flush=True)
        checkpoint_path = checkpoint_dir / f"deeplob_setup2_horizon_{horizon}_best.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. This script does not train models.")

        model = setup2.DeepLOB(num_classes=3)
        ckpt = _load_checkpoint(model, checkpoint_path, device)
        ds = setup2.WindowDataset(test_matrix, args.T, setup2.HORIZON_TO_INDEX[horizon])
        # Choose approximately evenly spaced examples across the complete test
        # stream, rather than taking only the first few adjacent windows.
        n_examples = min(args.max_examples, len(ds))
        sample_indices = np.linspace(0, len(ds) - 1, num=n_examples, dtype=np.int64)
        sample_ds = torch.utils.data.Subset(ds, sample_indices.tolist())
        sample_loader = DataLoader(sample_ds, batch_size=min(32, n_examples),
                                   shuffle=False, num_workers=0)
        x, y = cw.collect_examples(sample_loader, max_examples=n_examples, device=device)
        out_dir = out_root / f"horizon_{horizon}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Integrated Gradients for the predicted class; use a training-only feature-mean baseline.
        print(f"  Computing Integrated Gradients for {len(x)} examples ({args.n_steps} steps)...", flush=True)
        # Captum needs input gradients. cuDNN's fused LSTM backward does not
        # support this while the model is in eval mode; disabling cuDNN for the
        # attribution operation uses PyTorch's autograd-compatible LSTM path.
        with torch.backends.cudnn.flags(enabled=False):
            attr = cw.integrated_gradients(model, x, baseline=train_mean, n_steps=args.n_steps)
        level_summary, feature_summary, recency_df = _save_ig_plots(attr, out_dir, horizon)
        level_summary.insert(0, "horizon_ticks", horizon)
        all_level_summaries.append(level_summary)

        print("  Running history-window masking experiments...", flush=True)
        _window_ablation(model, x, y, train_mean, args.history_widths, out_dir, horizon)

        config = {
            "horizon_ticks": horizon,
            "history_T": args.T,
            "checkpoint": str(checkpoint_path),
            "attribution_examples": int(len(x)),
            "attribution_sample_selection": "approximately evenly spaced across concatenated test stream",
            "integrated_gradients_steps": args.n_steps,
            "history_widths_masked": args.history_widths,
            "feature_baseline": "mean of feature columns fitted on first 80% of training matrix; labels excluded",
            "class_mapping": {"0": "up", "1": "stationary", "2": "down"},
            "interpretation_note": "Window widths are perturbation spans within a T=100 model's input, not separate models trained at each history T. Setup 2's pooled test stream concatenates the reference test matrices before windows are formed.",
        }
        (out_dir / "visualization_run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"  Saved level plot, recency plot, history-window plot and CSVs to {out_dir}", flush=True)

    if all_level_summaries:
        combined = pd.concat(all_level_summaries, ignore_index=True)
        combined.to_csv(out_root / "level_importance_across_horizons.csv", index=False)
        pivot = combined.pivot(index="level", columns="horizon_ticks", values="mean_abs_ig")
        fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
        im = ax.imshow(pivot.to_numpy(), aspect="auto", origin="lower", interpolation="nearest")
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels([f"L{int(v)}" for v in pivot.index])
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels([str(int(v)) for v in pivot.columns])
        ax.set_xlabel("Prediction horizon (ticks)")
        ax.set_ylabel("LOB level")
        ax.set_title("Mean absolute Integrated Gradients by level and horizon")
        fig.colorbar(im, ax=ax, label="Mean absolute IG")
        fig.savefig(out_root / "level_importance_across_horizons.png", dpi=180)
        plt.close(fig)

        # Two cumulative percentage charts, each comparing all requested horizons.
        _plot_cumulative_history_across_horizons(out_root, args.horizons)
        _plot_cumulative_depth_across_horizons(combined, out_root, args.horizons)

    print("\nDone. All per-horizon plots and combined percentage charts were generated.", flush=True)
    print("No model training was performed.", flush=True)


if __name__ == "__main__":
    main()
