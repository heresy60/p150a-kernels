"""A slice that drops leading tokens. The stock slice backward builds a large zero tensor on the card and writes into it, which is slow (29 ms at 4160 tokens). This gives the same value by concatenating zeros."""
import torch

_ZEROS = {}  # (shape, dtype, device) -> zero tensor. On the card every new fill tensor is uploaded from the CPU


class DropHead(torch.autograd.Function):
    """x[..., n:, :]"""

    @staticmethod
    def forward(ctx, x, n):
        ctx.head = (*x.shape[:-2], n, x.shape[-1])
        return x[..., n:, :]

    @staticmethod
    def backward(ctx, g):
        key = ctx.head, g.dtype, str(g.device)
        if key not in _ZEROS:
            _ZEROS[key] = torch.zeros(ctx.head, dtype=g.dtype, device=g.device)
        return torch.cat([_ZEROS[key], g], -2), None
