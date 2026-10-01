"""Sanity checks for label construction, splits, normalisation and OFI."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lobrl.data.labels import DOWN, STAT, UP, direction_labels, relative_change  # noqa: E402
from lobrl.data.normalize import FeatureZScore, GlobalZScore  # noqa: E402
from lobrl.data.splits import chronological_split  # noqa: E402
from lobrl.features.orderflow import ofi  # noqa: E402
from lobrl.models.deeplob import DeepLOB  # noqa: E402


def toy_book(n=50, levels=3, seed=0):
    rng = np.random.default_rng(seed)
    mid = 100 + np.cumsum(rng.choice([-0.01, 0, 0.01], n))
    rows = []
    for m in mid:
        row = []
        for i in range(levels):
            row += [m + 0.005 + 0.01 * i, rng.integers(1, 100), m - 0.005 - 0.01 * i, rng.integers(1, 100)]
        rows.append(row)
    return np.array(rows, dtype=np.float64)


def test_point_label_matches_definition():
    mid = np.array([1.0, 1.0, 2.0, 1.0, 1.0])
    y, valid = direction_labels(mid, h=1, alpha=0.1, method="point")
    assert valid.tolist() == [True, True, True, True, False]
    assert y[:4].tolist() == [STAT, UP, DOWN, STAT]


def test_smoothed_labels_do_not_use_past_for_fi2010():
    mid = np.arange(1, 11, dtype=float)
    r = relative_change(mid, 3, "fi2010")
    assert np.isclose(r[0], (np.mean([2, 3, 4]) - 1) / 1)
    assert np.isnan(r[-3:]).all()


def test_chronological_split_purges_and_orders():
    tr, va, te = chronological_split(100, (0.6, 0.2, 0.2), purge=5)
    assert tr.max() < va.min() and va.max() < te.min()
    assert va.min() - tr.max() == 6 and te.min() - va.max() == 6


def test_global_zscore_preserves_level_order_featurewise_may_not():
    x = toy_book(200)
    g = GlobalZScore(3).fit(x).transform(x)
    assert (g[:, 4] > g[:, 0]).all()  # ask_2 > ask_1 still holds
    FeatureZScore().fit(x).transform(x)  # runs; ordering not guaranteed


def test_ofi_sign_on_bid_queue_growth():
    book = np.array([[101.0, 10, 99.0, 10], [101.0, 10, 99.0, 25]])
    assert ofi(book)[1, 0] == 15  # bid size +15 at same price -> buy pressure


def test_deeplob_shapes_for_level_ablation():
    for levels in (1, 2, 5, 10):
        net = DeepLOB(levels=levels)
        out = net(torch.randn(2, 1, 100, 4 * levels))
        assert out.shape == (2, 3)
