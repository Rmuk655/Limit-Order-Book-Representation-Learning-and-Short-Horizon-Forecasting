"""Regressions for causal inputs, split boundaries, selection, and CNN gradients."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from lobrl.cnn import (BookTransform, CNNConfig, CNNWindows, TemporalLOB_CNN,
                       SuppliedFeatureTransform, baseline_scores, causal_features,
                       choose_bias, fit_cnn, load_cnn_run, read_day)


def book(n=40):
    mid = 1 + np.arange(n) * 1e-5
    return np.column_stack([v for level in range(1, 11)
                            for v in (mid + level * 1e-4, np.full(n, 2.0),
                                      mid - level * 1e-4, np.full(n, 3.0))])


def supplied(n=40):
    return np.column_stack([book(n), np.random.default_rng(42).normal(size=(n, 104))])


def test_features_cannot_see_future_or_previous_instrument():
    b = book()
    seg = np.repeat([11, 12], 20)
    original = causal_features(b, seg, 2.0)
    changed = b.copy()
    changed[25:, 0::2] *= 2
    np.testing.assert_array_equal(original[:25], causal_features(changed, seg, 2.0)[:25])
    changed = b.copy()
    changed[:20] *= 3
    np.testing.assert_array_equal(original[20:], causal_features(changed, seg, 2.0)[20:])
    assert np.all(original[[0, 20], 40:60] == 0)
    assert np.all(original[[0, 20], 70] == 0)


def test_scaler_is_frozen_on_validation_and_preserves_finite_inputs():
    b, seg = supplied(), np.full(40, 11)
    scaler = SuppliedFeatureTransform().fit(b[:20], seg[:20])
    mean, std = scaler.mean.copy(), scaler.std.copy()
    scaler.transform(b[20:] * 7, seg[20:])
    np.testing.assert_array_equal(mean, scaler.mean)
    np.testing.assert_array_equal(std, scaler.std)
    assert np.isfinite(scaler.transform(b, seg)).all()


def test_windows_baselines_and_targets_share_stock_day_boundaries():
    cfg = replace(CNNConfig(), window=5, horizon=20)
    seg = np.repeat([11, 12], 20)
    y = np.arange(40) % 3
    ds = CNNWindows(np.zeros((40, 144), np.float32), y, seg, cfg)
    for i, t in enumerate(ds.ends):
        assert seg[t - 4] == seg[t] == seg[t + 2]
        assert ds[i][1].item() == y[t]
    scores = baseline_scores(book(), y, ds, 1)
    assert sum(map(sum, scores['majority']['confusion'])) == len(ds)


def test_invalid_splits_are_rejected():
    with pytest.raises(ValueError, match="disjoint"):
        replace(CNNConfig(), val_days=(7, 8))
    with pytest.raises(ValueError, match="ordered"):
        replace(CNNConfig(), train_days=(8,), val_days=(7,))


def test_temporal_model_has_finite_gradients_for_short_and_long_histories():
    torch.manual_seed(42)
    model = TemporalLOB_CNN(channels=8)
    for history in (10, 100):
        x = torch.randn(3, history, 144, requires_grad=True)
        logits = model(x)
        assert logits.shape == (3, 3)
        torch.nn.functional.cross_entropy(logits, torch.arange(3)).backward()
        assert torch.isfinite(x.grad).all() and x.grad[:, -1].abs().sum() > 0
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        model.zero_grad()


def test_bias_calibration_uses_requested_metric():
    cfg = replace(CNNConfig(), stationary_biases=(0., 1.))
    logits = np.array([[0.5, 0., 0.], [0., 0., 0.5], [2., 0., 0.]])
    targets = np.array([1, 1, 0])
    bias, scores = choose_bias(logits, targets, cfg)
    assert bias == 1.0 and scores['accuracy'] == 1.0


def test_checkpoint_round_trip_includes_preprocessing_and_decision_rule(tmp_path, monkeypatch):
    import lobrl.cnn as cnn
    cfg = replace(CNNConfig(), window=5, channels=4, epochs=1, batch_size=16)
    b, y, segment = supplied(), np.arange(40) % 3, np.repeat([11, 12], 20)
    monkeypatch.setattr(cnn, "load_days", lambda days, config: (b, y, segment))
    run = fit_cnn(cfg, out_dir=tmp_path)
    restored = load_cnn_run(tmp_path, device="cpu")
    original_x = run['transform'].transform(b, segment)
    np.testing.assert_array_equal(original_x, restored['transform'].transform(b, segment))
    x = torch.from_numpy(original_x[:5]).unsqueeze(0)
    run['model'].eval()
    with torch.no_grad():
        torch.testing.assert_close(run['model'](x.to(next(run['model'].parameters()).device)).cpu(),
                                   restored['model'](x))
    assert run['bias'] == restored['bias'] and run['best_epoch'] == restored['best_epoch']


def test_file_reader_keeps_every_feature_and_excludes_labels(tmp_path):
    x = supplied(50)
    for stock in range(5):
        x[stock*10:(stock+1)*10, :40:2] *= 2**stock
    labels = np.tile(np.arange(50) % 3 + 1, (5, 1))
    folder = tmp_path / 'NoAuction_DecPre_Training'
    folder.mkdir()
    np.savetxt(folder / 'Train_Dst_NoAuction_DecPre_CF_1.txt', np.vstack([x.T, labels]))
    features, y, segment = read_day(1, replace(CNNConfig(), data_dir=tmp_path))
    np.testing.assert_allclose(features, x)
    np.testing.assert_array_equal(y, labels[0] - 1)
    assert features.shape == (50, 144) and len(np.unique(segment)) == 5
