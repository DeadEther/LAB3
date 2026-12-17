import os
import pytest
import torch
from torch.nn.functional import layer_norm
from src.ops.layernorm import LayerNorm, triton_layer_norm


@pytest.fixture
def device():
    torch.manual_seed(42)
    return "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"


@pytest.fixture
def tolerance():
    return dict(rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("batch,d", [(1, 16), (4, 16), (3, 17)])
def test_pytorch(batch, d, device, tolerance):
    x = torch.randn(batch, d, device=device)
    model = LayerNorm(d).to(device)
    ref = layer_norm(x, (d,), model.weight, model.bias, model.eps)
    assert model(x).shape == x.shape
    torch.testing.assert_close(model(x), ref, **tolerance)
