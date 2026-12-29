"""Gradient of rotate: the same kernel with the other sine table."""
import torch

from ..ops.rotate import rotate, usable  # noqa: F401


class Rotate(torch.autograd.Function):
    """rotate. sin_back = S(sin). The gradient returns in the shape of x."""

    @staticmethod
    def forward(ctx, x, cos, sin, sin_back, shape):
        ctx.save_for_backward(cos, sin_back)
        ctx.shape = tuple(x.shape)
        return rotate(x, cos, sin, shape)

    @staticmethod
    def backward(ctx, g):
        cos, sin_back = ctx.saved_tensors
        return rotate(g, cos, sin_back, ctx.shape), None, None, None, None
