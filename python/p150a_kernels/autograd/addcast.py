"""Gradient of add."""
import torch

from ..ops.addcast import add, usable  # noqa: F401


class AddCast(torch.autograd.Function):
    """y (bf16) + d (fp32). Gradients as in the plain formula: unchanged to y, converted to the dtype of d for d."""

    @staticmethod
    def forward(ctx, y, d):
        ctx.dtype = d.dtype
        return add(y, d)

    @staticmethod
    def backward(ctx, g):
        return g, g.to(ctx.dtype)
