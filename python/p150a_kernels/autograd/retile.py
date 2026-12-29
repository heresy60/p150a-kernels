"""Gradients of stack and unstack: each is the backward of the other. No arithmetic."""
import torch

from ..ops.retile import retile, stack, unstack  # noqa: F401


class Stack(torch.autograd.Function):
    """stack. The backward is unstack and returns the gradient in the dtype of the input."""

    @staticmethod
    def forward(ctx, x, m, dtype):
        ctx.m, ctx.shape, ctx.dtype = m, x.shape, x.dtype
        return stack(x, m, dtype)

    @staticmethod
    def backward(ctx, g):
        return unstack(g, ctx.m, ctx.shape, ctx.dtype), None, None


class Unstack(torch.autograd.Function):
    """unstack. The backward is stack and returns the gradient in the dtype of h."""

    @staticmethod
    def forward(ctx, h, m, shape, dtype):
        ctx.m, ctx.dtype = m, h.dtype
        return unstack(h, m, shape, dtype)

    @staticmethod
    def backward(ctx, g):
        return stack(g, ctx.m, ctx.dtype), None, None, None
