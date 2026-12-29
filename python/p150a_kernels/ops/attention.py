"""Accurate attention backward (fp32). For layers whose queries look almost only at one token, where the fused attention backward loses the small difference that the gradient is made of."""
import torch

from ..runtime import launch as core
from . import attention_ring, retile

_solid = lambda t: t.clone(memory_format=torch.contiguous_format)  # a product on a view that only changed its shape takes a slow path (29 instead of 5 ms)


def _pad(t, rows):
    """Zero rows behind [H, L, D]."""
    return torch.cat([t, torch.zeros((t.shape[0], rows, t.shape[2]), dtype=t.dtype, device=t.device)], 1) if rows else t


def attention_backward(grad, q, k, v, scale=None, keys=None, chunk=None):
    """(dq, dk, dv) of softmax(q k^T * scale) v, all fp32, in one kernel on rings of cores (attention_ring.precise). grad and q are [H, L, D], k and v [KV, L, D], H a multiple of KV.
    keys: bool (L,), True = may be looked at. Always HiFi4. Unsupported for 64 tokens or fewer: use the stock operations there.
    chunk has no effect. It is accepted because callers of the version before the rings pass it."""
    return attention_ring.precise(grad, q, k, v, scale, keys)


def split_heads(x, heads, dtype=torch.float32):
    """[1, L, H*D] -> [H, L, D]. Copies whole tiles; the plain unflatten and transpose move single elements when L is not a multiple of 32."""
    length, d = x.shape[1], x.shape[2] // heads
    n = -(-length // 32) * 32
    h = retile.stack(core.plain(_pad(x, n - length)), heads, dtype)
    h = _solid(h.view(n // 32, heads, 32, d).transpose(0, 1).reshape(heads, n, d))
    return h if n == length else _solid(h[:, :length])


def join_heads(h, dtype=None):
    """[H, L, D] -> [1, L, H*D]."""
    heads, length, d = h.shape
    n = -(-length // 32) * 32
    h = _solid(core.plain(_pad(h, n - length)).view(heads, n // 32, 32, d).transpose(0, 1).reshape(n // 32 * heads, 32, d))
    y = retile.unstack(h.view(n // 32, 32 * heads, d), heads, (1, n, heads * d), dtype or h.dtype)
    return y if n == length else _solid(y[:, :length])
