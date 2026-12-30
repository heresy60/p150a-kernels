"""retile: a tensor with another shape and format whose tiles keep their numbers. No arithmetic. stack and unstack, the rearrangements of LoKr and of attention heads, are built on it.

(S, 32, m*n) and (S, m*32, n), the m slices of the last axis stacked along the front axis, have the same row-major tile order when n is a multiple of 32:
tile (s, r*w + c) == tile (s, r, c), w = n/32. So on the card the work of cat is just a change of label. On the CPU the same value is computed with chunk + cat (the reference)."""
import torch

from ..runtime import launch as core


def retile(a, sizes, dtype):
    """Tile i of a -> tile i of a new tensor of shape sizes and dtype (bf16 or fp32). Both have the same number of tiles, and their last two dimensions are multiples of 32."""
    whole = core.plain(a)
    if whole is not a and core.storage_format(a).startswith("bfp"):  # the copy of a view is bf16, so C++ would not see it
        raise core.Unsupported("p150a_kernels: retile: only bf16 and fp32")
    return core.call("retile", whole, list(sizes), dtype)[0]


def stack(x, m, dtype):
    """(.., T, m*n) -> (T/32, m*32, n) in dtype. T and n are multiples of 32; leading axes are merged."""
    t, w = x.numel() // x.shape[-1], x.shape[-1]
    s, n = t // 32, w // m
    if core.on_card(x):
        return retile(x, [s, m * 32, n], dtype)
    return torch.cat(x.reshape(s, 32, w).to(dtype).chunk(m, -1), -2)


def unstack(h, m, shape, dtype):
    """(S, m*32, n) -> shape (.., T, m*n) in dtype. The inverse of stack."""
    if core.on_card(h):
        return retile(h, list(shape), dtype)
    return torch.cat(h.chunk(m, -2), -1).to(dtype).reshape(shape)
