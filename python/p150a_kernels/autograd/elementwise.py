"""Gradients of the element-wise kernels."""
import torch
from torch.nn import functional as F

from ..config import Unsupported
from ..ops import elementwise as ops
from ..reference import elementwise as ref


def _scale_bwd(d, z, a, shift):
    """scale_bwd, or None if this shape has to run the stock steps."""
    try:
        return ops.scale_bwd(d, z, a, shift)
    except Unsupported:
        return None


class SiLU(torch.autograd.Function):
    """Stock forward; only the backward is one program."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.silu(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return ops.silu_bwd(g, x)


class SwiGLU(torch.autograd.Function):
    """silu(u) * v. Saves only u and v. The stock version also keeps silu(u); here the backward rebuilds it with the same formula."""

    @staticmethod
    def forward(ctx, u, v, fused=True):
        ctx.save_for_backward(u, v)
        return ops.swiglu(u, v) if fused else F.silu(u) * v

    @staticmethod
    def backward(ctx, g):
        u, v = ctx.saved_tensors
        return *ops.swiglu_bwd(g, u, v, ctx.needs_input_grad[:2]), None


class SwiGLUForward(torch.autograd.Function):
    """Only the forward is one program. The backward keeps the stock steps (for tests and separate timing)."""

    @staticmethod
    def forward(ctx, u, v):
        ctx.save_for_backward(u, v)
        return ops.swiglu(u, v)

    @staticmethod
    def backward(ctx, g):
        u, v = ctx.saved_tensors
        return torch.ops.aten.silu_backward(g * v, u), g * F.silu(u)


class Gate(torch.autograd.Function):
    """y * sigmoid(z). The stock version saves y and sigmoid(z), this one y and z (same size). The backward rebuilds sigmoid(z)."""

    @staticmethod
    def forward(ctx, y, z):
        ctx.save_for_backward(y, z)
        return ops.gate(y, z)

    @staticmethod
    def backward(ctx, g):
        y, z = ctx.saved_tensors
        return ops.gate_bwd(g, y, z, ctx.needs_input_grad)


class GatedAdd(torch.autograd.Function):
    """h + g * z. The forward is one program. What is saved, its order and the backward steps match the stock version (autograd of the product and the sum).
    Because even the order matches, either the forward or the recomputation of a checkpoint may use this alone. bwd=True runs the backward as one program too (scale_bwd, same bits)."""

    @staticmethod
    def forward(ctx, h, g, z, bwd=False):
        ctx.save_for_backward(z, g)
        ctx.bwd = bwd
        return ops.gated_add(h, g, z)

    @staticmethod
    def backward(ctx, d):
        z, g = ctx.saved_tensors
        need_g, need_z = ctx.needs_input_grad[1:3]
        out = _scale_bwd(d, z, g, False) if ctx.bwd and need_g and need_z else None
        if out is not None:
            return d, out[1], out[0], None
        return d, (d * z).sum_to_size(g.shape) if need_g else None, d * g if need_z else None, None


class Modulate(torch.autograd.Function):
    """a * n + b. The forward is one program. What is saved, its order and the backward steps match the stock version. bwd=True runs the backward as one program too (scale_bwd, same bits)."""

    @staticmethod
    def forward(ctx, a, n, b, bwd=False):
        ctx.save_for_backward(n, a)
        ctx.bwd, ctx.b_shape = bwd, b.shape
        return ops.modulate(n, a, b)

    @staticmethod
    def backward(ctx, d):
        n, a = ctx.saved_tensors
        need_a, need_n, need_b = ctx.needs_input_grad[:3]
        out = _scale_bwd(d, n, a, True) if ctx.bwd and need_a and need_n and need_b else None
        if out is not None:
            return out[1], out[0], out[2].view(ctx.b_shape), None  # the kernel gives it the shape of a
        return (d * n).sum_to_size(a.shape) if need_a else None, d * a if need_n else None, d.sum_to_size(ctx.b_shape) if need_b else None, None


class SiTU(torch.autograd.Function):
    """(gate tanh(g/gate) sigmoid(g)) * (up tanh(h/up)) with [h | g] in one tensor. Saves only that tensor. fwd and bwd choose the kernel for each direction on its own;
    the other side runs the stock steps, with the same bits. kept: the output from an earlier forward, returned instead of computing it again (checkpoint replay)."""

    @staticmethod
    def forward(ctx, x, up=25.0, gate=4.0, fwd=True, bwd=True, kept=None):
        ctx.save_for_backward(x)
        ctx.args = up, gate, bwd
        if kept is not None:
            return kept.view_as(kept)
        return (ops if fwd else ref).situ(x, up, gate)

    @staticmethod
    def backward(ctx, d):
        (x,), (up, gate, bwd) = ctx.saved_tensors, ctx.args
        return (ops if bwd else ref).situ_bwd(d, x, up, gate), None, None, None, None, None
