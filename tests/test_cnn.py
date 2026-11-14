import numpy as np
import torch

from lobrl.cnn import CNNConfig, DeepLOBFrontEnd, LOBCNN, _batches, _on_device, grid, scores
from lobrl.data import LOBWindows
from lobrl.models import DeepLOB


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def test_output_shape_for_every_depth_and_history_in_the_grid():
    for cfg in {(c.levels, c.history, c.pad_time) for c in grid(seeds=(0,))}:
        levels, history, pad = cfg
        model = LOBCNN(levels, pad).eval()
        assert model(torch.randn(2, 1, history, 4 * levels)).shape == (2, 3), cfg


def test_padding_only_where_needed():
    assert CNNConfig(history=10).pad_time and not CNNConfig(history=20).pad_time


def test_front_end_matches_deeplob_and_head_matches_lstm_size():
    deeplob = DeepLOB(levels=10)
    cnn = LOBCNN(levels=10)
    assert n_params(cnn.front) == n_params(deeplob.convs) + n_params(deeplob.inception)
    head = n_params(cnn.temporal) + n_params(cnn.fc)
    lstm = n_params(deeplob.lstm) + n_params(deeplob.fc)
    assert abs(head - lstm) / lstm < 0.1


def test_gathered_batches_equal_shared_dataset_items():
    rng = np.random.default_rng(0)
    ds = LOBWindows(rng.normal(size=(300, 40)), rng.integers(0, 3, 300), window=20, levels=5,
                    valid=rng.random(300) > 0.3)
    xs, ys = zip(*_batches(_on_device(ds, torch.device("cpu")), batch_size=7))
    x, y = torch.cat(xs), torch.cat(ys)
    for i in (0, 5, len(ds) - 1):
        xi, yi = ds[i]
        assert torch.equal(x[i], xi) and y[i] == yi
    assert len(x) == len(ds)


def test_scores_auc_and_missing_class():
    y = np.array([0, 1, 2, 0, 2, 1])
    perfect = np.eye(3)[y] * 10
    s = scores(y, perfect)
    assert s["macro_f1"] == 1 and s["roc_auc_ovr"] == 1 and s["directional_auc"] == 1
    assert np.isnan(scores(np.array([0, 1, 0]), np.eye(3)[[0, 1, 0]])["roc_auc_ovr"])
