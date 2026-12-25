"""LoKr adapter term on a p150a: y = kron(w1, w2) x with an 8 x 8 w1 and a full w2, both fp32. Forward and gradients are compared
with a plain fp64 CPU calculation.

  PYTHONPATH=python python examples/lokr_linear.py [tokens]"""
import os
import sys

os.environ.setdefault("KTT_GEMM", "1")
import kohakutt
import torch

from p150a_kernels.autograd.lokr import LoKrTile


class LoKrLinear(torch.nn.Module):
    def __init__(self, k, n, factor=8):
        super().__init__()
        self.w1, self.w2 = torch.nn.Parameter(torch.empty(factor, factor)), torch.nn.Parameter(torch.empty(n // factor, k // factor))
        # Used by the w1 gradient: sums of the tile diagonals
        self.register_buffer("up", torch.eye(factor).repeat_interleave(32, 0))
        self.register_buffer("mask", torch.eye(32).repeat(factor, factor))

    def forward(self, x):
        first = self.w2.shape[1] < self.w2.shape[0]  # mix w1 on the smaller side
        return LoKrTile.apply(x, self.w1, self.w2.t(), first, self.up, self.up, self.mask, True)


if __name__ == "__main__":
    dev, t, k, n = kohakutt.device(0), int(sys.argv[1]) if len(sys.argv) > 1 else 1120, 6144, 6144
    gen = torch.Generator().manual_seed(0)
    layer = LoKrLinear(k, n)
    for p in layer.parameters():
        p.data = torch.randn(p.shape, generator=gen) * 0.02
    x, g = torch.randn(1, t, k, generator=gen).bfloat16(), torch.randn(1, t, n, generator=gen).bfloat16()
    cx, w1, w2 = (v.detach().double().requires_grad_() for v in (x, layer.w1, layer.w2))
    want = torch.einsum("pq,rs,tqs->tpr", w1, w2, cx[0].reshape(t, 8, -1)).reshape(1, t, n)
    want.backward(g.double())
    layer, dx = layer.to(dev), x.to(dev).requires_grad_()
    y = layer(dx)
    y.backward(g.to(dev))
    for name, p, q in (("y", want, y), ("dX", cx.grad, dx.grad), ("dw1", w1.grad, layer.w1.grad), ("dw2", w2.grad, layer.w2.grad)):
        print(f"{name:3s} relative error against fp64 {((q.detach().cpu().double() - p.detach()).norm() / p.detach().norm()).item():.2e}")
