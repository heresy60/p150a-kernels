"""Gradient hookup of the norm and rotary embedding of a query or key."""
import torch

from ..config import Unsupported
from ..ops import norm as ops


class NormRotate(torch.autograd.Function):
    """ops.norm.norm_rotate. Saves x and the tables; the backward computes the root mean square again. weight is frozen."""

    @classmethod
    def apply(cls, x, weight, *rest):
        if weight.requires_grad and torch.is_grad_enabled():  # checked here because gradient mode is always off inside forward
            raise Unsupported("a frozen weight: the backward has no gradient for it")
        return super().apply(x, weight, *rest)

    @staticmethod
    def forward(ctx, x, weight, cos, sin, eps=1e-6):
        ctx.save_for_backward(x, weight, cos, sin)
        ctx.eps = eps
        return ops.norm_rotate(x, weight, cos, sin, eps)

    @staticmethod
    def backward(ctx, d):
        x, *rest = ctx.saved_tensors
        return ops.norm_rotate_bwd(d, x, *rest, ctx.eps), None, None, None, None
