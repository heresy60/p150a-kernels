"""Accurate attention backward (fp32). For layers whose queries look almost only at one token, where the fused attention backward loses the small difference that the gradient is made of."""
import math
from collections import Counter

import torch

from ..backends import registry
from ..config import BUDGET, Unsupported
from ..runtime import launch as core
from . import attention_ring

USED = Counter()  # with P150A_ATTENTION=ring: calls that took the ring, and why the others did not
DROP = attention_ring.HIDDEN  # added to the score of a key that may not be looked at


_solid = lambda t: t.clone(memory_format=torch.contiguous_format)  # a product on a view that only changed its shape takes a slow path (29 instead of 5 ms)


def fits(tokens, masked=False):
    """Does one tile row of both tables fit into L1? At 110 cores up to about 4,700 tokens."""
    b = registry.backend().softmax_bwd
    return b.pages(-(-tokens // 32), masked) * 4096 <= BUDGET


def _pad(t, rows):
    """Zero rows behind [H, L, D]."""
    return torch.cat([t, torch.zeros((t.shape[0], rows, t.shape[2]), dtype=t.dtype, device=t.device)], 1) if rows else t


def _scores(q, k):
    """q @ k^T with about a quarter of the error of the plain product. The matrix unit drops low digits of fp32 inputs and of the sums. Where scores are
    large (thousands) the lost part is of the order of the differences between the keys, and softmax then gives the weight to the wrong tokens: on real inputs dk and dv were off by up
    to 30%. Here each factor is cut into its leading 8 bits and the rest, and the three partial products run as one product with the parts side by side (4160 tokens, 8 heads: 5.5 instead of 2.6 ms)."""
    qh, kh = (t.to(torch.bfloat16).to(torch.float32) for t in (q, k))
    return torch.cat([qh, q - qh, qh], -1) @ torch.cat([kh, k, k - kh], -1).mT


def attention_backward(grad, q, k, v, scale=None, keys=None, chunk=None):
    """(dq, dk, dv) of softmax(q k^T * scale) v, all fp32. grad and q are [H, L, D], k and v [KV, L, D], H a multiple of KV.
    keys: bool (L,), True = may be looked at. chunk: this many k/v heads at a time; 4 tables of chunk * H / KV * L * L fp32 values are alive at once.
    Set the fidelity of the matrix products outside (kohakutt.numerics). With P150A_ATTENTION=ring one kernel does all of it (attention_ring.precise, always HiFi4)."""
    if any(t.dtype != torch.float32 for t in (grad, q, k, v)):
        raise Unsupported("fp32 only")
    if any(t.dim() != 3 for t in (grad, q, k, v)) or grad.shape != q.shape or k.shape != v.shape or q.shape[1:] != k.shape[1:] or q.shape[0] % k.shape[0] or not q.numel():
        raise Unsupported("grad and q are [H, L, D], k and v [KV, L, D], H a multiple of KV")
    n, length, d = k.shape
    groups, scale = q.shape[0] // n, d ** -0.5 if scale is None else scale
    if d % 32 or not math.isfinite(scale):
        raise Unsupported("the head width has to be a multiple of 32")
    if attention_ring.ON:
        try:
            out = attention_ring.precise(grad, q, k, v, scale, keys)
            USED["ring"] += 1
            return out
        except Unsupported as e:                      # no plan for this size: the steps below
            USED[str(e)] += 1
    rest = -length % 32
    masked = keys is not None or rest > 0
    if not fits(length, masked):
        raise Unsupported("a row of the tables does not fit into L1")
    b = registry.backend().softmax_bwd
    drop = None
    if masked:
        open_ = torch.ones(length, dtype=torch.float32, device=q.device) if keys is None else keys.to(torch.float32)
        drop = (1 - (torch.cat([open_, torch.zeros(rest, dtype=torch.float32, device=q.device)]) if rest else open_)) * DROP
        drop = b.compact(drop)
    grad, q, k, v = (_pad(t, rest) for t in (grad, q, k, v))
    full = length + rest
    grad, q = (_solid(core.plain(t).view(n, groups * full, d)) if groups > 1 else t for t in (grad, q))  # the queries of a group stand below each other, so k and v need no copies
    parts = []
    for g, a, kk, vv in zip(*(t.split(chunk or n) for t in (grad, q, k, v))):
        p, ds = b.softmax_bwd(_scores(a, kk), g @ vv.mT, scale, drop)
        # dk transposes the small side instead of the table: twice as fast and equally accurate. The same trick makes dv 25% less accurate, so dv keeps the plain order
        parts.append((ds @ kk, (a.mT @ ds).mT, p.mT @ g))
        del p, ds
    dq, dk, dv = (t[0] if len(t) == 1 else torch.cat(t) for t in zip(*parts))
    dq = _solid(core.plain(dq).view(n * groups, full, d)) if groups > 1 else dq
    return tuple(core.plain(t[:, :length] if rest else t) for t in (dq, dk, dv))


def split_heads(x, heads, dtype=torch.float32):
    """[1, L, H*D] -> [H, L, D]. Copies whole tiles; the plain unflatten and transpose move single elements when L is not a multiple of 32."""
    length, d = x.shape[1], x.shape[2] // heads
    n = -(-length // 32) * 32
    h = registry.backend().retile.stack(core.plain(_pad(x, n - length)), heads, dtype)
    h = _solid(h.view(n // 32, heads, 32, d).transpose(0, 1).reshape(heads, n, d))
    return h if n == length else _solid(h[:, :length])


def join_heads(h, dtype=None):
    """[H, L, D] -> [1, L, H*D]."""
    heads, length, d = h.shape
    n = -(-length // 32) * 32
    h = _solid(core.plain(_pad(h, n - length)).view(heads, n // 32, 32, d).transpose(0, 1).reshape(n // 32 * heads, 32, d))
    y = registry.backend().retile.unstack(h.view(n // 32, 32 * heads, d), heads, (1, n, heads * d), dtype or h.dtype)
    return y if n == length else _solid(y[:, :length])
