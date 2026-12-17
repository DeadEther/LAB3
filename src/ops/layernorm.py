"""Прямой проход LayerNorm для матрицы [B, D], тип float32."""
import os

import torch
import torch.nn as nn
import triton
import triton.language as tl


class LayerNorm(nn.Module):
    """Учебная реализация из приложения Г."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.weight + self.bias


@triton.jit
def _layer_norm(X, W, B, Y, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    offsets = row * D + cols
    x = tl.load(X + offsets, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / D
    # Добавленные позиции не должны влиять на дисперсию.
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / D
    weight = tl.load(W + cols, mask=mask, other=0.0)
    bias = tl.load(B + cols, mask=mask, other=0.0)
    out = centered / tl.sqrt(var + eps) * weight + bias
    tl.store(Y + offsets, out, mask=mask)


@torch.no_grad()
def triton_layer_norm(x, weight, bias, eps=1e-5):
    """Одна программа обрабатывает одну строку. Требуется CUDA или интерпретатор."""
    if x.ndim != 2 or x.numel() == 0:
        raise ValueError("Нужна непустая матрица [B, D]")
    rows, d = x.shape
    if d > 8192:
        raise ValueError("Поддерживается D <= 8192")
    if weight.shape != (d,) or bias.shape != (d,):
        raise ValueError("Неверная длина weight или bias")
    if eps <= 0:
        raise ValueError("eps должно быть положительным")
    for tensor in (x, weight, bias):
        if tensor.dtype != torch.float32 or tensor.device != x.device:
            raise ValueError("Нужны тензоры float32 на одном устройстве")
    if not x.is_cuda and os.getenv("TRITON_INTERPRET") != "1":
        raise RuntimeError("Выберите CUDA или заранее включите TRITON_INTERPRET=1")

    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _layer_norm[(rows,)](x.contiguous(), weight.contiguous(), bias.contiguous(),
                         y, eps, d, triton.next_power_of_2(d), num_warps=1)
    return y
