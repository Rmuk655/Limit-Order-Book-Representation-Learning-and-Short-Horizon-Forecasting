"""Sanity checks for labels, splits, normalisation, OFI and model shapes."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lobrl.data import chronological_split, direction_labels, zscore  # noqa: E402
from lobrl.features import ofi  # noqa: E402
from lobrl.models import DeepLOB  # noqa: E402


def test_labels():
    mid = np.array([1.0, 1.0, 2.0, 1.0, 1.0])
    y, valid = direction_labels(mid, h=1, alpha=0.1, method="point")
    assert valid.tolist() == [True, True, True, True, False] and y[:4].tolist() == [1, 0, 2, 1]
    y, valid = direction_labels(np.arange(1.0, 11), h=3, alpha=0.0, method="fi2010")
    assert valid[:7].all() and not valid[7:].any() and (y[:7] == 0).all()


def test_split_is_ordered_and_purged():
    tr, va, te = chronological_split(100, (0.6, 0.2, 0.2), purge=5)
    assert va.min() - tr.max() == 6 and te.min() - va.max() == 6


def test_global_zscore_keeps_level_order():
    rng = np.random.default_rng(0)
    mid = 100 + rng.normal(0, 1, 200)
    book = np.column_stack([mid + 0.01, rng.integers(1, 99, 200), mid - 0.01, rng.integers(1, 99, 200),
                            mid + 0.02, rng.integers(1, 99, 200), mid - 0.02, rng.integers(1, 99, 200)])
    (g,) = zscore(book, mode="global")
    assert (g[:, 4] > g[:, 0]).all() and (g[:, 2] > g[:, 6]).all()


def test_ofi_bid_queue_growth_is_positive():
    assert ofi(np.array([[101.0, 10, 99.0, 10], [101.0, 10, 99.0, 25]]))[1, 0] == 15


def test_deeplob_any_depth():
    for levels in (1, 2, 5, 10):
        assert DeepLOB(levels)(torch.randn(2, 1, 100, 4 * levels)).shape == (2, 3)
