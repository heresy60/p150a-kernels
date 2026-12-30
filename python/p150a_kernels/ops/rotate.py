"""rotate: half-split rotary embedding in one device kernel, out = x*cos + S(x)*sin (S = swap the two halves within width 128).

The stock path takes six launches (up to fp32, two products, the cat that swaps the halves, the sum, down to bf16). Width 128 is 4 tiles and a half is 2 tiles, so
the swap only means reading other tile numbers: within a group of 4 tiles the partner of tile j is (j+2)%4.
The kernel reads tile i and writes tile i, so it can write straight into another shape with the same tile order (same principle as retile.py):
(L*heads, 128) <-> (1, L, heads*128). So the copy that reshuffles a wide tensor per head is not needed.
The backward is the same kernel: g*cos + S(g*sin) = g*cos + S(g)*S(sin)."""
import torch

from ..runtime import launch as core
from . import retile

D = 128


def _rows(x):
    """(rows, 128) read in tile order. (N, 128) stays as is; a wide (.., L, m*128) uses the order of retile.stack."""
    if x.dim() == 2 and x.shape[-1] == D:
        return x
    return retile.stack(x, x.shape[-1] // D, x.dtype).reshape(-1, D)


def _swap(x):
    return torch.cat([x[..., D // 2:], x[..., :D // 2]], -1)


def rotate(x, cos, sin, shape):
    """Rotates x (bf16, tile order as in the tables) into shape. Value only (Rotate has the gradient). What the kernel cannot take is computed with the stock operations."""
    shape = tuple(shape)
    if core.on_card(x):
        try:
            return core.call("rotate", x, cos, sin, shape)[0]
        except core.Unsupported:
            pass
    h = _rows(x).to(cos.dtype)
    r = (h * cos + _swap(h) * sin).to(x.dtype)  # same formula as when it is not done in one step
    if r.shape == shape:
        return r
    m = shape[-1] // D
    return retile.unstack(r.reshape(-1, m * 32, D), m, shape, r.dtype)
