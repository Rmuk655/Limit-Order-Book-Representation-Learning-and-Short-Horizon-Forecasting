import torch

from lobrl.cnn import CNNConfig, build_model
from lobrl.translob import TransLOB


def test_output_shape_and_feature_size():
    model = TransLOB().eval()
    x = torch.randn(4, 1, 100, 40)
    assert model(x).shape == (4, 3)
    assert model.features(x).shape == (4, 100, 15)            # 14 conv features + 1 temporal encoding


def test_weights_are_shared_between_transformer_iterations():
    model = TransLOB()
    assert model.iterations == 2
    assert sum(1 for m in model.modules() if m.__class__.__name__ == "TransformerBlock") == 1


def test_features_are_causal():
    """Changing inputs after step t must not change the transformer output at steps <= t."""
    torch.manual_seed(0)
    model = TransLOB().eval()
    x = torch.randn(2, 1, 100, 40)
    y = x.clone()
    y[:, :, 60:] = torch.randn_like(y[:, :, 60:])
    a, b = model.features(x), model.features(y)
    assert torch.allclose(a[:, :60], b[:, :60], atol=1e-5)
    assert not torch.allclose(a[:, 60:], b[:, 60:])


def test_pipeline_builds_translob_with_distinct_run_names():
    cfg = CNNConfig(model="translob")
    assert isinstance(build_model(cfg), TransLOB)
    assert cfg.name.startswith("translob_") and not CNNConfig().name.startswith("translob_")


def test_regularization_is_l2_on_hidden_layer():
    model = TransLOB(l2=0.5)
    assert torch.isclose(model.regularization(), 0.5 * model.hidden.weight.pow(2).sum())
