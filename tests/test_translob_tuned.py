import pytest
import torch

from lobrl.translob import TransLOB
from lobrl.translob_tuned import TunedConfig, TunedTransLOB


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_defaults_match_paper_parameter_count():
    assert n_params(TunedTransLOB(TunedConfig())) == n_params(TransLOB())


@pytest.mark.parametrize("kw", [dict(), dict(norm_first=True, pool="lastmean", deltas=True),
                                dict(norm_first=True, pool="last", channels=32, d_model=64, heads=4, shared=False)])
def test_shapes_and_causality(kw):
    torch.manual_seed(0)
    model = TunedTransLOB(TunedConfig(**kw)).eval()
    x = torch.randn(2, 1, 100, 40)
    y = x.clone()
    y[:, :, 60:] = torch.randn_like(y[:, :, 60:])
    assert model(x).shape == (2, 3)
    a, b = model.features(x), model.features(y)
    assert torch.allclose(a[:, :60], b[:, :60], atol=1e-5)
    assert not torch.allclose(a[:, 60:], b[:, 60:])
