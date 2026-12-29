"""Element-wise kernels: SiLU backward, residual, attention gate, SwiGLU, modulation. bf16 only. Steps that the stock version runs as several programs run in one program, and every step still rounds as before."""
import struct

import torch

from ..config import Unsupported
from ..runtime import launch as core

SILU_BWD, SWIGLU, SWIGLU_BWD, GATE, GATE_BWD, GATED_ADD, MODULATE = range(7)
# Way per formula. 0 calls the device functions of the stock operations in turn. 1 computes the same values in one SFPU function. Both are bit-identical to the stock version on the card, except way 1 of gated_add; the faster one is listed (tests/card/card_elementwise.py)
WAY = {SILU_BWD: 1, SWIGLU: 0, SWIGLU_BWD: 1, GATE: 0, GATE_BWD: 0, GATED_ADD: 0, MODULATE: 1}
ROW_ADD_TILES = 512  # Size from which Kohaku-TT runs [.., T, C] + [1, C] in its own kernel (kMinTiles of ktt_binary). Below it the stock version adds on the FPU and the last digit differs


def _run(pattern, tensors, need, way, block, vectors=()):
    """tensors all have the same shape; vectors are (1, .., 1, C) and used for every row."""
    a = tensors[0]
    if any(t.dtype != torch.bfloat16 or core.storage_format(t).startswith("bfp") for t in (*tensors, *vectors)):
        raise Unsupported("bf16 only")
    if a.dim() < 2 or not a.numel() or any(t.shape != a.shape for t in tensors):
        raise Unsupported("only tensors of the same shape with at least 2 dimensions")
    if any(v.shape[-1:] != a.shape[-1:] or v.numel() != a.shape[-1] for v in vectors):
        raise Unsupported("a vector may only have its last dimension")
    width = core.tiles(a.shape[-1])
    tiles, n = core.rows(a.shape) * width, need.bit_count()
    spec = [pattern, tiles, block, WAY[pattern] if way is None else way, need, width if vectors else 0]
    return core.launch("elementwise", [core.plain(t) for t in (*tensors, *vectors)], spec, [a.dim(), *a.shape] * n, [core.SCALAR[torch.bfloat16]] * n)


def _pair(pattern, tensors, need, way, block):
    """Formulas with two outputs. A side that is not needed is not computed and returned as None."""
    mask = need[0] | need[1] << 1
    if not mask:
        return None, None
    out = iter(_run(pattern, tensors, mask, way, block))
    return tuple(next(out) if n else None for n in need)


def silu_bwd(g, x, *, way=None, block=0):
    """Derivative of torch.nn.functional.silu(x): g * silu'(x)."""
    return _run(SILU_BWD, [g, x], 1, way, block)[0]


def swiglu(u, v, *, way=None, block=0):
    """silu(u) * v"""
    return _run(SWIGLU, [u, v], 1, way, block)[0]


def swiglu_bwd(g, u, v, need=(True, True), *, way=None, block=0):
    """Derivatives (du, dv) of silu(u) * v."""
    return _pair(SWIGLU_BWD, [g, u, v], need, way, block)


def gate(y, z, *, way=None, block=0):
    """y * sigmoid(z)"""
    return _run(GATE, [y, z], 1, way, block)[0]


def gate_bwd(g, y, z, need=(True, True), *, way=None, block=0):
    """Derivatives (dy, dz) of y * sigmoid(z)."""
    return _pair(GATE_BWD, [g, y, z], need, way, block)


def gated_add(h, g, z, *, way=None, block=0):
    """h + g * z. g is (1, .., 1, C).
    way 1 rounds the sum once, to nearest even, like a CPU. The stock sum (way 0, the default) rounds twice and always away from zero, which adds up over the residuals of a deep model."""
    return _run(GATED_ADD, [h, z], 1, way, block, [g])[0]


def modulate(n, a, b, *, way=None, block=0):
    """a * n + b. a and b are (1, .., 1, C). The caller has already added the 1 of (1 + scale) and passes it as a."""
    if n.dim() < 2 or n.shape[-2] % 32:
        raise Unsupported("rows are not a multiple of 32")  # adding b makes the unused rows of a tile non-zero
    if core.rows(n.shape) * core.tiles(n.shape[-1]) < ROW_ADD_TILES:
        raise Unsupported("for small tensors the stock version uses a different addition")
    return _run(MODULATE, [n], 1, way, block, [a, b])[0]


def scale_bwd(d, z, a, shift=False, *, step=0):
    """Derivatives of h + a * z and a * z + b for a gradient d: (d * a, sum over the rows of d * z[, sum over the rows of d]). a is (1, .., 1, C) and the sums have its shape."""
    if any(t.dtype != torch.bfloat16 or core.storage_format(t).startswith("bfp") for t in (d, z, a)):
        raise Unsupported("bf16 only")
    if d.dim() < 2 or not d.numel() or d.shape != z.shape or a.shape[-1:] != d.shape[-1:] or a.numel() != d.shape[-1]:
        raise Unsupported("d and z of one shape and a vector with only its last dimension")
    if d.shape[-2] % 32 or any(v != 1 for v in d.shape[:-2]):
        raise Unsupported("one matrix whose rows are a multiple of 32")
    rows, columns = core.rows(d.shape), core.tiles(d.shape[-1])
    if rows * columns < ROW_ADD_TILES:
        raise Unsupported("for small tensors the stock version uses a different product")
    n = 1 + shift
    return core.launch("scale_bwd", [core.plain(t) for t in (d, z, a)], [rows, columns, int(shift), step], [d.dim(), *d.shape] + [a.dim(), *a.shape] * n, [core.SCALAR[torch.bfloat16]] * (1 + n))


def _situ_check(x, up, gate, d=None):
    if any(t.dtype != torch.bfloat16 or core.storage_format(t).startswith("bfp") for t in ((x,) if d is None else (d, x))):
        raise Unsupported("bf16 only")
    if x.dim() < 2 or not x.numel() or x.shape[-1] % 64:
        raise Unsupported("at least 2 dimensions and a width that is a multiple of 64")  # each half has to start at a tile
    if d is not None and tuple(d.shape) != (*x.shape[:-1], x.shape[-1] // 2):
        raise Unsupported("the gradient has to be half as wide as the input")
    if not all(2.0**-60 <= v <= 2.0**60 for v in (up, gate)):
        raise Unsupported("up and gate have to be positive and between 2^-60 and 2^60")  # their reciprocals have to be normal fp32 numbers


def _situ(tensors, x, up, gate, shape):
    """x holds h and g side by side. up and gate go to the kernel as the bits of their fp32 values, as the stock path stores them."""
    width = x.shape[-1] // 64
    values = struct.unpack("2I", struct.pack("2f", up, gate))
    return core.launch("situ", [core.plain(t) for t in tensors], [len(tensors) - 1, core.rows(x.shape) * width, width, *values], [len(shape), *shape], [core.SCALAR[torch.bfloat16]])[0]


def situ(x, up=25.0, gate=4.0):
    """(gate tanh(g/gate) sigmoid(g)) * (up tanh(h/up)). h and g are the first and second half of the last axis of x. fp32 inside."""
    _situ_check(x, up, gate)
    return _situ([x], x, up, gate, (*x.shape[:-1], x.shape[-1] // 2))


def situ_bwd(d, x, up=25.0, gate=4.0):
    """Derivative of situ for x, both halves in one tensor."""
    _situ_check(x, up, gate, d)
    return _situ([x, d], x, up, gate, x.shape)
