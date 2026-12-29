"""retile: a tensor with another shape and format whose tiles keep their numbers. No arithmetic. stack and unstack, the rearrangements of LoKr and of attention heads, are built on it.

(S, 32, m*n) and (S, m*32, n), the m slices of the last axis stacked along the front axis, have the same row-major tile order when n is a multiple of 32:
tile (s, r*w + c) == tile (s, r, c), w = n/32. So on the card the work of cat is just a change of label. On the CPU the same value is computed with chunk + cat (the reference)."""
import math

import torch

from ..config import BYTES, SCALAR, Unsupported
from ..runtime import launch as core


def retile(a, sizes, dtype):
    """Tile i of a -> tile i of a new tensor of shape sizes and dtype (bf16 or fp32). Both have the same number of tiles, and their last two dimensions are multiples of 32."""
    if a.dtype not in SCALAR or dtype not in SCALAR or core.storage_format(a).startswith("bfp"):
        raise Unsupported("only bf16 and fp32")
    if min(a.dim(), len(sizes)) < 2 or not a.numel() or a.numel() != math.prod(sizes) or any(v % 32 for v in (*a.shape[-2:], *sizes[-2:])):
        raise Unsupported(f"shapes with the same tiles and last dimensions that are multiples of 32, not {tuple(a.shape)} -> {tuple(sizes)}")
    fp32 = lambda t: int(BYTES[t] == 4096)
    return core.launch("retile", [core.plain(a)], [a.numel() // 1024, fp32(a.dtype), fp32(dtype)], [len(sizes), *sizes], [SCALAR[dtype]])[0]


def stack(x, m, dtype):
    """(.., T, m*n) -> (T/32, m*32, n) in dtype. T and n are multiples of 32; leading axes are merged."""
    t, w = x.numel() // x.shape[-1], x.shape[-1]
    s, n = t // 32, w // m
    if x.device.type == "tt":
        return retile(x, [s, m * 32, n], dtype)
    return torch.cat(x.reshape(s, 32, w).to(dtype).chunk(m, -1), -2)


def unstack(h, m, shape, dtype):
    """(S, m*32, n) -> shape (.., T, m*n) in dtype. The inverse of stack."""
    if h.device.type == "tt":
        return retile(h, list(shape), dtype)
    return torch.cat(h.chunk(m, -2), -1).to(dtype).reshape(shape)
