# DeepLOB + Captum Research Wrapper

This bundle adds explainability and evaluation helpers to the PyTorch DeepLOB notebook:

- `IntegratedGradients` feature and temporal attributions
- feature/LOB-level ablation
- historical-window occlusion and predictive metric degradation
- imbalance-aware evaluation metrics
- LSTM embedding extraction for cross-instrument transfer probes
- training-only normalization and class-weight utilities
- CSV output for a first-pass test-set analysis

It does **not** include the upstream DeepLOB repository, its datasets, or a trained checkpoint. Clone the upstream project separately and use this bundle alongside its `jupyter_pytorch/run_train_pytorch.ipynb` notebook.

## 1. Install

In the same Python environment as the DeepLOB notebook:

```bash
pip install -r requirements.txt
```

Or from a notebook cell:

```python
%pip install captum pandas scikit-learn
```

## 2. Copy the module

Copy `captum_wrapper.py` into the upstream repository's `jupyter_pytorch/` directory, next to `run_train_pytorch.ipynb`.

## 3. Run a first-pass Captum report

Run after the notebook has created `model`, `test_loader`, and `device` (or after loading a compatible trained model):

```python
import torch
from captum_wrapper import run_captum_report

model = model.to(device).eval()
results = run_captum_report(
    model=model,
    test_loader=test_loader,
    out_dir="captum_results",
    max_examples=256,
    outputs_are_probabilities=True,  # True for the unmodified reference model
)

display(results["level_attributions"])
display(results["feature_attributions"])
display(results["history_window_ablation"])
```

The loader should be a chronological, non-shuffled validation/test loader yielding `(x, y)` where:

- `x` has shape `[batch, 1, T, 40]`
- `y` contains integer labels `0`, `1`, `2`

The report writes these CSVs to `captum_results/`:

- `integrated_gradients_features.csv`
- `integrated_gradients_time.csv`
- `integrated_gradients_levels.csv`
- `feature_ablation.csv`
- `group_ablation.csv`
- `history_occlusion.csv`
- `history_window_ablation.csv`

## 4. Research question 1: LOB levels and history

Use Integrated Gradients as a model-attribution diagnostic, then corroborate it with the ablation tables. `balanced_accuracy_drop` and `nll_increase` describe how evaluation changes when a feature/group/window is replaced by a baseline.

Attributions and ablations are not causal effects. Correlated LOB features may substitute for each other, and masking may create unrealistic book states. Compare at least a zero baseline with a feature-wise baseline estimated from training inputs, and interpret both together.

For the separate question “what input history length is best?”, retrain independent models with e.g. `T=20`, `50`, and `100`, using the same chronological validation/test dates and the same label horizon. Occluding a window in a fixed `T=100` model is not a substitute for training a `T=20` model.

## 5. Research question 2: end-to-end pairwise FI-2010 cross-stock transfer

`run_q2_fi2010.py` connects the pooled FI-2010 DecPre CF files to `pairwise_transfer.py`. It infers the five concatenated stock segments using the boundary heuristic used by the public LOBster FI-2010 loader, writes all inferred boundaries and segment lengths for inspection, forms windows within each stock and split/day, trains a separate DeepLOB model on each source stock, and evaluates it on all target-stock test loaders.

The runner accepts either the original `.txt` files or the equivalent `.npy` matrices. If your project already has `data/processed/Train_Dst_NoAuction_DecPre_CF_7.npy` and the three test `.npy` matrices, run it directly against that folder; you do not need to download the data again. From `deeplob_captum_bundle/` in a project whose `data/processed/` directory is beside the bundle:

```bash
# First inspect the inferred stock boundaries and sample counts.
python run_q2_fi2010.py --data-dir ..\data\processed --out-dir q2_fi2010_results --boundaries-only

# Run the full 5 x 5 matrix (five source models, 25 source-target evaluations).
python run_q2_fi2010.py --data-dir ..\data\processed --out-dir q2_fi2010_results --epochs 30 --patience 5
```

For a quick plumbing test before spending time on training:

```bash
python run_q2_fi2010.py --data-dir . --out-dir q2_smoke --stock-ids 0 1 --T 20 --epochs 1 --patience 1 --batch-size 256
```

Required matrices (each may be `.txt` or `.npy`; the runner prefers `.txt` if both exist):

- `Train_Dst_NoAuction_DecPre_CF_7`
- `Test_Dst_NoAuction_DecPre_CF_7`
- `Test_Dst_NoAuction_DecPre_CF_8`
- `Test_Dst_NoAuction_DecPre_CF_9`

The script auto-detects both FI-2010 matrix orientations: original `[149, N]` and transposed `[N, 149]` `.npy` arrays. It canonicalizes them to `[149, N]` before applying the boundary heuristic. It prints original/canonical shapes, inferred observation boundaries, and segment sizes, and writes `inferred_stock_boundaries.json` and `stock_segment_sizes.csv`. Review these diagnostics first: FI-2010's pooled matrices do not contain a native ticker-ID column, so the boundary rule is an established heuristic, not an explicit identifier. A sanity check rejects obviously tiny or implausible stock segments. The script labels streams `stock_0` through `stock_4`; it does not claim a verified mapping from those indices to company names.

Outputs include `pairwise_transfer_long.csv`, `matrix_accuracy.csv`, `matrix_balanced_accuracy.csv`, `matrix_macro_f1.csv`, `matrix_nll.csv`, `source_training_summary.csv`, and one state-dict checkpoint per source stock. Matrix rows are source/train stock and columns are target/test stock. Diagonal entries are same-stock future-period baselines; off-diagonal entries are zero-shot cross-stock forecasts.

The runner uses the reference DeepLOB architecture but returns raw logits for the mathematically appropriate `CrossEntropyLoss` training interface. That is a documented training correction, not bit-for-bit replication of the original notebook's softmax-plus-cross-entropy behavior. This Q2 runner also uses chronological train/validation splits *within each stock* and never forms windows across a stock, split or test-day boundary.

For the more specific claim about learned representations (rather than predictive transfer), use `extract_lstm_embeddings(model, loader)` from `captum_wrapper.py` and a frozen linear probe: fit the probe and scaler on source-stock training embeddings only, then evaluate on target-stock test embeddings. The pairwise matrix by itself answers forecast transfer, not representation transfer in isolation.

## 6. Research question 3: normalization, label horizon, imbalance

`fit_normalizer()` fits a per-feature transformation from training observations only; `apply_normalizer()` applies it while leaving the five label rows untouched. Use `mode="identity"` for the reference preprocessing, and compare with `"zscore"` and `"robust"` as additional transformations.

```python
from captum_wrapper import fit_normalizer, apply_normalizer, make_class_weights

# Matrices have the reference layout [45, N] (or more rows):
# first 40 rows are features, last five rows contain labels.
stats = fit_normalizer(dec_train, mode="zscore")
train_z = apply_normalizer(dec_train, stats)
val_z = apply_normalizer(dec_val, stats)
test_z = apply_normalizer(dec_test, stats)

weights = make_class_weights(
    dataset_train.y.cpu().numpy(), num_classes=3, device=device
)
# For a weighted retraining run:
criterion = torch.nn.CrossEntropyLoss(weight=weights)
```

Train a fresh model for each condition; do not fit preprocessing statistics on validation or test data. The notebook's `k` selects one of five label columns (prediction horizons); it is separate from `T`, the input-history length. Report accuracy, balanced accuracy, macro-F1, NLL, class frequencies, and attribution-ranking stability across runs.

## 7. Important training detail in the reference notebook

The original reference model returns `softmax(fc1(...))`, but its training cell uses `nn.CrossEntropyLoss()`. In PyTorch, `CrossEntropyLoss` expects **raw logits**, not softmax probabilities. If you retrain for a controlled robustness experiment, prefer changing the end of `deeplob.forward()` to:

```python
x = self.fc1(x)
return x  # raw logits
```

Keep `nn.CrossEntropyLoss()` for the unweighted setting. For inference metrics, convert logits to probabilities with `torch.softmax(scores, dim=1)`. Pass `outputs_are_probabilities=False` to `run_captum_report()` for a corrected logits-output model.

This training correction changes the learned model; document whether your primary result reproduces the original checkpoint or uses the corrected training setup. Do not mix them in a single comparison without stating the distinction.

## 8. Feature-order warning

The default feature names assume four consecutive columns per level in this order: ask price, ask size, bid price, bid size. The default level-group masks use the same assumption. Verify the precise 40-column order in your downloaded FI-2010 data/preprocessing before making semantic claims about individual fields or level numbers.

## 9. Scope and limitations

- This code is an analysis add-on, not a full experimental pipeline that automatically retrains every `T`, `k`, normalization, and class-weight configuration.
- Run statistical comparisons using repeated seeds where practical and time-aware uncertainty estimates; ordinary independent-sample confidence intervals can be misleading for overlapping time-series windows.
- Use a chronological split and avoid overlapping-window leakage across train/validation/test boundaries.
- The wrapper has been syntax-checked, but should be run against your exact dataset, checkpoint, and installed Captum/PyTorch versions before relying on its numerical output.
