"""rms_norm: RMSNorm straight from bf16. Not a new kernel but the stock device operation: it computes the statistics and the product in fp32 internally, so the input does not need an fp32 copy first.
norm_rotate: the norm of a query or key together with its rotary embedding, one kernel each way."""
import functools
import struct

import torch

from ..config import SCALAR, Unsupported
from ..runtime import auto
from ..runtime import launch as core


def rms_norm(x, weight, eps):
    """Same value as F.rms_norm(x.float(), last axis, weight, eps).to(bf16). x bf16, weight fp32. Compares bits once per shape and raises Unsupported if they differ.
    The backward is the stock one. dX rounds at one different place, so its last digits can differ slightly; the error against fp64 is the same (tests/card/card_reuse.py)."""
    if x.device.type != "tt" or x.dtype != torch.bfloat16 or weight.dtype != torch.float32:
        raise Unsupported("only bf16 x and fp32 weight on the card")
    norm = lambda v: torch.nn.functional.rms_norm(v, (x.shape[-1],), weight=weight, eps=eps)
    drawn = functools.cache(lambda: auto.random_like(17, x)[0])
    with torch.no_grad():
        same = auto.pick("rms_norm", (x.numel() // x.shape[-1], x.shape[-1]), lambda: norm(drawn().float()).to(x.dtype), lambda _: norm(drawn()), (0,))
    if same is None:
        raise Unsupported("bits differ from the stock result")
    return norm(x)


HEAD = 128


def half_tables(cos, sin):
    """(.., L, 128) rotary tables of the half-split form, cos = [c, c] and sin = [-s, s] -> c, s of (L, 64), the form norm_rotate takes. The same for every head."""
    cos, sin = (t.reshape(-1, HEAD) for t in (cos, sin))
    c, s = cos[:, : HEAD // 2], sin[:, HEAD // 2 :]
    if not (torch.equal(c.cpu(), cos[:, HEAD // 2 :].cpu()) and torch.equal(s.cpu(), -sin[:, : HEAD // 2].cpu())):
        raise Unsupported("not half-split tables")
    return tuple(t.clone(memory_format=torch.contiguous_format) for t in (c, s))


def _head_check(x, weight, cos, sin, d=None):
    rows = x.shape[-2] if x.dim() > 1 else 0
    if any(t.dtype != torch.bfloat16 or core.storage_format(t).startswith("bfp") for t in ((x,) if d is None else (x, d))):
        raise Unsupported("bf16 only")
    if not x.numel() or not rows or rows % 32 or x.shape[-1] % HEAD or x.numel() != rows * x.shape[-1]:
        raise Unsupported("one sequence [.., L, heads*128] with L a multiple of 32")
    if d is not None and d.shape != x.shape:
        raise Unsupported("the gradient has to have the shape of the input")
    if weight.shape != (HEAD,) or weight.dtype not in (torch.bfloat16, torch.float32) or weight.requires_grad and torch.is_grad_enabled():
        raise Unsupported("a frozen weight of 128 values")
    if any(t.shape != (rows, HEAD // 2) or t.dtype != torch.float32 for t in (cos, sin)):
        raise Unsupported("fp32 tables of (L, 64), see half_tables")


def _launch(x, weight, cos, sin, eps, d=None):
    heads = x.shape[-1] // HEAD
    spec = [int(d is not None), x.numel() // (32 * HEAD), heads, int(weight.dtype == torch.float32), struct.unpack("<I", struct.pack("<f", eps))[0]]
    return core.launch("norm_rotate", [core.plain(t) for t in (x, weight, cos, sin, *(() if d is None else (d,)))], spec, [x.dim(), *x.shape], [SCALAR[x.dtype]])[0]


def norm_rotate(x, weight, cos, sin, eps=1e-6):
    """RMS norm over each head of 128 values, times weight, rounded to bf16, then the half-split rotary embedding. x [.., L, heads*128] bf16 -> same shape. Same bits as the stock steps."""
    _head_check(x, weight, cos, sin)
    return _launch(x, weight, cos, sin, eps)


def norm_rotate_bwd(d, x, weight, cos, sin, eps=1e-6):
    """Derivative of norm_rotate for x."""
    _head_check(x, weight, cos, sin, d)
    return _launch(x, weight, cos, sin, eps, d)
