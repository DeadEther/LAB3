"""Проверка компиляции без запуска на устройстве. Цель — Tesla T4, sm_75."""
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton import compile
from src.ops.layernorm import _layer_norm

for d in (16, 17, 33, 127):
    source = ASTSource(fn=_layer_norm,
                       signature=dict(X="*fp32", W="*fp32", B="*fp32", Y="*fp32",
                                      eps="fp32", D="constexpr", BLOCK="constexpr"),
                       constexprs={"D":d,"BLOCK":1 << (d-1).bit_length()})
    kernel = compile(source, target=GPUTarget("cuda", 75, 32), options={"num_warps":1})
    assert ".target sm_75" in kernel.asm["ptx"]
    print(f"D={d}  sm_75  PTX OK  cubin={len(kernel.asm['cubin'])} bytes")
