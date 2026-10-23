"""Sanity checks for labels, splits, normalisation, the FI-2010 pipeline, OFI and model shapes."""
import numpy as np
import pytest
import torch

from lobrl.data import (CACHE, FI_SPLIT, chronological_split, direction_labels, fi2010_arrays, fi2010_day, get_fi2010,
                        window_ends, zscore)
from lobrl.features import handcrafted_features, last_move, ofi
from lobrl.metrics import classification_scores
from lobrl.models import DeepLOB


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


def test_windows_stay_inside_segments():
    seg = np.array([1, 1, 1, 2, 2, 2, 2, 3])
    assert window_ends(seg, 3).tolist() == [False, False, True, False, False, True, True, False]
    assert window_ends(seg, 1).tolist() == [False, True, True, False, True, True, True, False]  # first row of a segment never


@pytest.mark.skipif(not (CACHE / "fi2010_full").exists(), reason="needs scripts/download_data.py fi2010_full")
def test_fi2010_pipeline_is_leakage_safe():
    a = fi2010_arrays("train")
    assert [sorted(set(a[s][3])) for s in ("train", "val", "day9", "day10")] == [list(range(1, 8)), [8], [9], [10]]
    x_tr = a["train"][0]
    assert np.allclose(x_tr.mean(0), 0, atol=1e-4) and np.allclose(x_tr.std(0), 1, atol=1e-3)
    # statistics come from days 1-7 only: day 8 matches the released Test_CF_7 ZScore file
    assert np.abs(a["val"][0] - fi2010_day(8, "ZScore")[:, :40]).max() < 1e-4
    ds = get_fi2010(horizon=10, levels=2, history=50)["val"].dataset
    seg = a["val"][2].astype(int) * 100 + a["val"][3]
    assert all(seg[t - 49] == seg[t] for t in ds.ends) and ds[0][0].shape == (1, 50, 8)


def test_ofi_restarts_at_segment_boundary():
    book = np.array([[101.0, 10, 99.0, 10], [101.0, 10, 99.0, 25], [50.0, 5, 49.0, 5], [50.0, 5, 49.0, 9]])
    e = ofi(book, segment=np.array([1, 1, 2, 2]))
    assert e[:, 0].tolist() == [0, 15, 0, 4]


def test_scores_of_majority_class():
    s = classification_scores(np.array([0, 1, 1, 2]), np.array([1, 1, 1, 1]))
    assert s["accuracy"] == 0.5 and s["mcc"] == 0 and s["recall_per_class"] == [0, 1, 0]


# ---------------------------------------------------------------- re-audit regressions (see results/data_audit.md)
def test_window_ends_respect_label_horizon_and_segment_start():
    seg = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    # the first row of a segment has no previous row (its released label is a placeholder), and a label whose
    # horizon runs past the segment end cannot be trusted
    assert window_ends(seg, 1).tolist() == [False, True, True, True, True] * 2
    assert window_ends(seg, 2, horizon_rows=2).tolist() == [False, True, True, False, False] * 2


@pytest.fixture(scope="module")
def fi_arrays():
    if not (CACHE / "fi2010_full").exists():
        pytest.skip("needs scripts/download_data.py fi2010_full")
    return fi2010_arrays("none")


@pytest.mark.parametrize("horizon", [10, 50, 100])
def test_no_window_or_label_horizon_crosses_a_segment(fi_arrays, horizon):
    k = horizon // 10  # rows
    data = get_fi2010(horizon=horizon, levels=1, history=20)
    for name, (x, y, stock, day) in fi_arrays.items():
        seg = stock.astype(int) * 100 + day
        t = data[name].dataset.ends
        assert (seg[t - 19] == seg[t]).all() and (t + k < len(seg)).all() and (seg[t + k] == seg[t]).all()
        assert set(day[t]) <= set(FI_SPLIT[name]) and len(set(stock[t])) == 5


def test_label_shift_realigns_labels_and_trims_their_horizon(fi_arrays):
    x, y, stock, day = fi_arrays["val"]
    ds = get_fi2010(horizon=10, levels=1, history=20, label_shift=1)["val"].dataset
    t = ds.ends.numpy() if hasattr(ds.ends, "numpy") else ds.ends
    assert (ds.y[t].numpy() == y[t + 1, 0]).all()
    seg = stock.astype(int) * 100 + day
    assert (seg[t + 2] == seg[t]).all()  # label shifted by 1 row, horizon 1 row


def test_class_weights_use_training_windows_only(fi_arrays):
    from lobrl.data import class_weights

    data = get_fi2010(horizon=10, levels=1, history=50)
    x, y, stock, day = fi_arrays["train"]
    t = np.flatnonzero(window_ends(stock.astype(int) * 100 + day, 50, 1))
    n = np.bincount(y[t, 0], minlength=3)
    assert np.allclose(data["class_weights"].numpy(), len(t) / (3 * n), rtol=1e-5)
    ds = data["train"].dataset
    ds.ends = ds.ends[-1000:]  # quick runs truncate the training windows: the weights must follow
    assert not np.allclose(class_weights(ds).numpy(), data["class_weights"].numpy(), rtol=1e-3)


def test_normalisation_ignores_validation_and_test_days(monkeypatch, tmp_path, fi_arrays):
    import lobrl.data as data_mod

    z = dict(np.load(CACHE / "fi2010.npz"))
    base = fi2010_arrays("train")
    z["lob"] = np.where((z["day"] >= 8)[:, None], z["lob"] * 7 + 3, z["lob"])  # corrupt days 8-10 only
    np.savez(tmp_path / "fi2010.npz", **z)
    monkeypatch.setattr(data_mod, "CACHE", tmp_path)
    changed = fi2010_arrays("train")
    assert np.array_equal(base["train"][0], changed["train"][0])  # fitted on days 1-7 only
    assert not np.allclose(base["val"][0], changed["val"][0])


def test_train_normalisation_matches_release_only_where_statistics_coincide(fi_arrays):
    a, r = fi2010_arrays("train"), fi2010_arrays("released")
    assert np.abs(a["val"][0] - fi2010_day(8, "ZScore")[:, :40]).max() < 1e-4   # day 8: released uses days 1-7
    assert np.abs(r["day9"][0] - fi2010_day(9, "ZScore")[:, :40]).max() < 1e-4  # day 9: released uses days 1-8
    assert np.abs(a["day9"][0] - r["day9"][0]).max() > 0.1                       # so the protocols differ


def test_segments_reproduce_cumulative_training_file(fi_arrays):
    path = CACHE / "Train_Dst_NoAuction_DecPre_CF_7.npy"
    if not path.exists():
        pytest.skip("needs the DeepLOB-repo Train_CF_7 cache")
    cf7 = np.load(path, mmap_mode="r")
    z = np.load(CACHE / "fi2010.npz")
    order = np.concatenate([np.flatnonzero((z["stock"] == s) & (z["day"] == d)) for s in range(1, 6) for d in range(1, 8)])
    assert len(order) == len(cf7)
    assert np.allclose(z["lob"][order], cf7[:, :40], atol=1e-6) and (z["y"][order] + 1 == cf7[:, 144:149]).all()


def test_released_labels_of_a_segment_start_are_placeholders(fi_arrays):
    z = np.load(CACHE / "fi2010.npz")
    first = np.r_[True, (z["stock"][1:] != z["stock"][:-1]) | (z["day"][1:] != z["day"][:-1])]
    assert (z["y"][first] == 1).all() and first.sum() == 50  # stationary in all 5 label columns


def test_rolling_ofi_restarts_whenever_the_segment_changes():
    rng = np.random.default_rng(1)
    book = np.abs(rng.normal(1, 0.1, (9, 8)))
    seg = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1])  # id 1 appears in two separate runs
    f = handcrafted_features(book, (3,), seg)
    assert np.allclose(f[6:], handcrafted_features(book[6:], (3,)))  # the second run must not see the first


def test_features_are_causal():
    rng = np.random.default_rng(2)
    book = np.abs(rng.normal(1, 0.1, (30, 8)))
    seg = np.repeat([1, 2], 15)
    assert np.allclose(handcrafted_features(book, (5,), seg)[:20], handcrafted_features(book[:20], (5,), seg[:20]))


def test_last_move_is_causal_and_stationary_at_segment_start():
    book = np.array([[2.0, 1, 1.0, 1], [2.0, 1, 1.0, 1], [3.0, 1, 2.0, 1], [3.0, 1, 2.0, 1], [1.0, 1, 0.5, 1], [2.0, 1, 1.5, 1]])
    seg = np.array([1, 1, 1, 2, 2, 2])
    assert last_move(book, seg).tolist() == [1, 1, 0, 1, 2, 0]  # segment 2 starts at 3.0/2.0: no move from segment 1
    other = book.copy()
    other[4:] *= 100  # changing later rows must not change earlier outputs
    assert last_move(other, seg)[:4].tolist() == last_move(book, seg)[:4].tolist()


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    """Tiny FI-2010-like file: column 0 of lob = global row index, label column 0 = a distinct-per-row code."""
    import lobrl.data as data_mod

    stock, day = np.repeat(np.tile([1, 2], 10), 40), np.repeat(np.arange(1, 11), 80)  # 10 days x 2 stocks x 40 rows
    n = len(day)
    y = np.zeros((n, 5), np.int8)
    y[:, 0] = np.arange(n) % 3
    y[:, 4] = (np.arange(n) // 3) % 3
    np.savez(tmp_path / "fi2010.npz", lob=np.tile(np.arange(n, dtype=float)[:, None], (1, 40)), y=y, stock=stock.astype(np.int8),
             day=day.astype(np.int8))
    monkeypatch.setattr(data_mod, "CACHE", tmp_path)
    return y, stock, day


@pytest.mark.parametrize("horizon, shift", [(10, 0), (10, 1), (100, 0), (100, 2)])
def test_label_belongs_to_the_window_end_row_plus_shift(synthetic, horizon, shift):
    y, stock, day = synthetic
    k = {10: 0, 100: 4}[horizon]
    seg = stock.astype(int) * 100 + day
    data = get_fi2010(horizon=horizon, levels=1, history=5, norm="none", label_shift=shift)
    for name, loader in data.items():
        if name == "class_weights":
            continue
        ds = loader.dataset
        assert len(ds) > 0
        for i in range(len(ds)):
            x, label = ds[i]
            t = int(x[0, -1, 0])  # the encoded row index of the window's last row
            assert x[0, :, 0].tolist() == list(range(t - 4, t + 1))  # five consecutive rows, last one is t
            assert int(label) == y[t + shift, k]  # label of row t + shift
            assert seg[t - 4] == seg[t] == seg[t + shift + horizon // 10]  # window and label horizon stay in the stock-day
            assert day[t] in FI_SPLIT[name]


def test_negative_label_shift_is_rejected(synthetic):
    with pytest.raises(ValueError):
        get_fi2010(horizon=10, levels=1, history=5, norm="none", label_shift=-1)
