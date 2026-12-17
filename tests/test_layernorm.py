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


@pytest.mark.parametrize("kind,batch,d", [
    ("strided", 1, 127),
    ("random", 4, 16), ("single", 1, 16), ("zeros", 2, 16),
    ("large", 3, 16), ("masked", 3, 17), ("strided", 2, 33),
])
def test_triton(kind, batch, d, device, tolerance):
    model = LayerNorm(d).to(device)
    x = torch.randn(batch, d, device=device)
    if kind == "zeros":
        x.zero_()
    elif kind == "large":
        x *= 1e4
    elif kind == "strided":
        x = torch.randn(d, batch, device=device).T
    # Нетривиальные коэффициенты обнаруживают потерю умножения и смещения.
    with torch.no_grad():
        model.weight.uniform_(0.5, 1.5)
        model.bias.uniform_(-1, 1)
        ref = layer_norm(x, (d,), model.weight, model.bias, model.eps)
        expected = model(x)
        actual = triton_layer_norm(x, model.weight, model.bias)
    assert actual.shape == x.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(expected, ref, **tolerance)
    torch.testing.assert_close(actual, expected, **tolerance)
    if kind == "zeros":
        torch.testing.assert_close(actual, model.bias.expand_as(actual))
    print(kind, "max_abs_error =", (expected - actual).abs().max().item())


@pytest.mark.parametrize("problem", ["rank", "empty", "wide", "weights", "eps", "dtype"])
def test_invalid_input(problem):
    x = torch.ones(2, 16)
    w, b = torch.ones(16), torch.zeros(16)
    eps = 1e-5
    if problem == "rank":
        x = x.flatten()
    elif problem == "empty":
        x = x[:0]
    elif problem == "wide":
        x = torch.ones(1, 8193)
    elif problem == "weights":
        w = w[:-1]
    elif problem == "eps":
        eps = 0
    else:
        x = x.double()
    with pytest.raises(ValueError):
        triton_layer_norm(x, w, b, eps)


def test_device_guard(monkeypatch):
    x = torch.ones(1, 16)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    with pytest.raises(RuntimeError, match="CUDA"):
        triton_layer_norm(x, x[0], x[0])
