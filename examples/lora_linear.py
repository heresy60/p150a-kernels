"""LoRA linear layer on a p150a: y = x W + (x A^T) B^T with a frozen bf16 base and fp32 adapters.
The same layer with stock operations and with the kernels of this package, compared bit by bit and timed.

  PYTHONPATH=python python examples/lora_linear.py [tokens]"""
import os
import sys
import time

os.environ.setdefault("KTT_GEMM", "1")
import kohakutt
import torch
from torch.nn import functional as F

from p150a_kernels import addcast, auto
from p150a_kernels.autograd.lora import Down, SumUp, summed


class LoRALinear(torch.nn.Module):
    def __init__(self, k, n, rank=32, fused=True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(n, k, dtype=torch.bfloat16), requires_grad=False)
        self.A, self.B, self.fused = torch.nn.Parameter(torch.empty(rank, k)), torch.nn.Parameter(torch.empty(n, rank)), fused

    def forward(self, x):
        if not self.fused:
            return addcast.AddCast.apply(F.linear(x, self.weight), F.linear(F.linear(x.to(self.A.dtype), self.A), self.B))
        h = Down.apply(x, self.A)  # no fp32 copy of x
        # The first call of each shape compares the bits with the stock result and keeps a plan only if they match.
        # Compares bits with the stock operations once per shape and is used only if a matching layout exists.
        shape = (x.numel() // x.shape[-1], *self.weight.shape)
        with torch.no_grad():
            kb = auto.pick("sum_gemm", shape, lambda: addcast.add(F.linear(x, self.weight), F.linear(h, self.B)), lambda k: summed(x, h, self.B, self.weight, k))
        if kb is None:
            return addcast.AddCast.apply(F.linear(x, self.weight), F.linear(h, self.B))
        return SumUp.apply(x, h, self.B, self.weight, kb, True)


def run(layer, x, g):
    x = x.detach().requires_grad_()
    layer.zero_grad()
    y = layer(x)
    y.backward(g)
    return y.detach(), x.grad, layer.A.grad, layer.B.grad


def milliseconds(f, repeats=10):
    f(), f()
    kohakutt.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        f()
    kohakutt.synchronize()
    return (time.perf_counter() - start) * 1e3 / repeats


if __name__ == "__main__":
    dev, t, k, n = kohakutt.device(0), int(sys.argv[1]) if len(sys.argv) > 1 else 4160, 6144, 6144
    gen = torch.Generator().manual_seed(0)
    x, g = torch.randn(1, t, k, generator=gen).bfloat16().to(dev), (torch.randn(1, t, n, generator=gen) * 1e-3).bfloat16().to(dev)
    stock, fused = LoRALinear(k, n, fused=False), LoRALinear(k, n)
    for p in stock.parameters():
        p.data = torch.randn(p.shape, generator=gen).to(p.dtype) * 0.01
    fused.load_state_dict(stock.state_dict())
    stock, fused = stock.to(dev), fused.to(dev)
    old, new = run(stock, x, g), run(fused, x, g)
    for name, p, q in zip(("y", "dX", "dA", "dB"), old, new, strict=True):
        p, q = p.cpu().double(), q.cpu().double()
        print(f"{name:3s} bit-identical {torch.equal(p, q)}, relative difference {((p - q).norm() / p.norm()).item():.2e}")
    print(f"forward + backward: stock {milliseconds(lambda: run(stock, x, g)):.2f} ms, kernels {milliseconds(lambda: run(fused, x, g)):.2f} ms")
