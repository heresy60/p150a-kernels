"""Forward and backward of the LoKr adapter term. The base linear layer is computed outside; with `base` the kernel takes its output and returns the sum."""
import torch

from ..backends import registry
from ..config import Unsupported
from ..ops.lokr import fused_backward, gemm_add, mix, mm_mix, permute, slice_gram, token_gram
from ..reference.lokr import stacked
from ..runtime import launch as core
from . import lokr_sizes
from .lora import scaled


class LoKrTile(torch.autograd.Function):
    """Adapter term of y = kron(w1, w2) x. x [.., T, Q*S], w1 [P, Q] fp32, w2t [S, R] fp32 (may be a transposed view) -> [.., T, P*R] in the dtype of x.
    first=True mixes w1 on the input side first (the stock order when S < R). Forward and dX are bit-identical to the stock version; dW1 and dW2
    differ only in how the sum over tokens is grouped. Which blocks and which of the kernels a size uses is decided in lokr_sizes.py; a size that does not pass there raises Unsupported.
    mcast=True computes dX and dW2 in one program (lokr_fused). With base (the base output) it returns base + adapter term.
    drop_z=True is for the first forward of a checkpoint: its saved tensors are thrown away and recomputed, so the intermediate Z is not written and a placeholder of the same shape is saved."""

    @staticmethod
    def forward(ctx, x, w1, w2t, first, up_p, up_q, mask, mcast=False, base=None, drop_z=False):
        (p, q), (s, r), t = w1.shape, w2t.shape, x.numel() // x.shape[-1]
        if x.shape[-1] != q * s:
            raise ValueError(f"K {x.shape[-1]} != Q {q} * S {s}")
        way = lokr_sizes.plan(w1, w2t, x)
        kb, shape = way.kb, (*x.shape[:-1], p * r)
        base, late = (base, None) if way.add else (None, base)  # late: for this size a separate addition is faster than adding inside the kernel (same bits)
        keep = ctx.needs_input_grad[1] or (first and ctx.needs_input_grad[2])
        if first:
            z = mix(x, w1)
            y = mm_mix(z, w2t, q=p, out_shape=shape, out_dtype=x.dtype, kb=kb, addend=base)
        else:
            y = mm_mix(x, w2t, w1, q=q, out_shape=shape, out_dtype=x.dtype, kb=kb, save_z=keep and not drop_z, addend=base)
            y, z = (y, _blank((t // 32, q * 32, r), x.device)) if keep and drop_z else y if keep else (y, None)
        ctx.save_for_backward(x, w1, w2t, z if keep else None, up_p, up_q, mask)
        ctx.first, ctx.mcast, ctx.fidelity = first, mcast, core.fidelity() if x.device.type == "tt" else None
        return y if late is None else late + y

    @staticmethod
    def backward(ctx, g):
        x, w1, w2t, z, up_p, up_q, mask = ctx.saved_tensors
        (p, q), (s, r), need = w1.shape, w2t.shape, ctx.needs_input_grad
        if z is not None and z.stride()[0] == 0 and z.numel() > 1:
            raise RuntimeError("p150a_kernels: backward on a Z that was not saved. Use drop_z only in the first forward of a checkpoint that recomputes")
        gx = gk = gw = None
        gbase = g if len(need) > 8 and need[8] else None  # the derivative of the addition passes through
        try:
            way = lokr_sizes.plan(w1, w2t, x)  # again, because backward() may have been called in another fidelity than the forward
        except Unsupported:
            return (*_stock_grads(x, w1, w2t, up_p, up_q, mask, g, need[:3], ctx.fidelity), None, None, None, None, None, gbase, None)[:len(need)]
        kb = way.kb_back
        if ctx.first:
            if need[0] or need[1]:
                gx = mm_mix(g, w2t.t(), w1, q=p, flip=True, out_shape=x.shape, out_dtype=x.dtype, kb=kb, save_z=need[1])
                gx, v = gx if need[1] else (gx, None)
            if need[1]:
                gk = slice_gram(v, x, p=p, q=q, r=s)
            if need[2]:
                gw = _gram(z, g, w2t)
        else:
            fused = ctx.mcast and way.fused and need[0] and need[2]
            if fused:
                gx, gw = fused_backward(g, x, w1, w2t, suppliers=way.supply)
            elif need[0] or need[2]:
                u = mix(g, w1, flip=True)
            if need[0] and not fused:
                gx = mm_mix(u, w2t.t(), q=q, out_shape=x.shape, out_dtype=x.dtype, kb=kb)
            if need[2] and not fused:
                gw = _gram(x, u, w2t)
            if need[1]:
                gk = slice_gram(g, z, p=p, q=q, r=r)
        g1 = None if gk is None else torch.mm(up_p.t(), torch.mm(gk * mask, up_q))  # sum of the diagonal of each tile
        return ((gx if need[0] else None), g1, gw, None, None, None, None, None, gbase, None)[:len(need)]  # mcast and later arguments may be left out, so return as many as were given


def _stock_grads(x, w1, w2t, up_p, up_q, mask, g, need, forward):
    """(dX, dW1, dW2) of the stock operations, for a backward() called in a fidelity in which the kernels refuse this size. It computes the forward again, in the fidelity that one had."""
    if not any(need):  # only the base output has a gradient
        return [None] * 3
    retile, turned = registry.backend().retile, w2t.is_contiguous()
    piece = lokr_sizes.stock_piece(w1, w2t.t(), turned, x) or x.shape[-2]
    with lokr_sizes.own_graph():
        leaves = [v.detach().requires_grad_(n) for v, n in zip((x, w1, w2t), need)]
        with registry.backend().numerics(forward):
            y = torch.cat([stacked(v, leaves[1], leaves[2].t(), up_p, up_q, mask, retile.Stack.apply, retile.Unstack.apply) for v in leaves[0].split(piece, -2)], -2)
        got = iter(torch.autograd.grad(y, [v for v in leaves if v.requires_grad], g))
    return [next(got) if n else None for n in need]


_ZERO = {}


def _blank(shape, device):
    """fp32 placeholder with only a shape and dtype (one element expanded into a view). checkpoint compares shape and dtype of the tensors saved by the first forward and the recomputation."""
    if device not in _ZERO:
        _ZERO[device] = torch.zeros(1, dtype=torch.float32, device=device)
    return _ZERO[device].expand(shape)


class LoKrLinear(LoKrTile):
    """One layer including the base linear: x W^T + adapter term. The backward adds the base dX straight onto the adapter dX (ops.lokr.gemm_add).
    Use it when only this layer reads x. If several layers read the same x, autograd adds in a different order and the last digits change. W is frozen."""

    @staticmethod
    def forward(ctx, x, w1, w2t, first, up_p, up_q, mask, mcast, weight, drop_z=False):
        if ctx.needs_input_grad[8]:
            raise Unsupported("the base weight must be frozen")
        lokr_sizes.plan(w1, w2t, x)  # a refused size must raise before the base product is computed
        ctx.weight = weight
        return LoKrTile.forward(ctx, x, w1, w2t, first, up_p, up_q, mask, mcast, torch.nn.functional.linear(x, weight), drop_z)

    @staticmethod
    def backward(ctx, g):
        gx, *rest = LoKrTile.backward(ctx, g)
        return (None if gx is None else gemm_add(g, ctx.weight, gx)), *rest


class _Select(torch.autograd.Function):
    """Last-axis permutation (base + permutation if base is given). The backward selects with the inverse permutation (the stock index_select backward is 0.7 ms slower on the card).
    gemm=True selects by multiplying with a permutation matrix (ops.lokr.permute). Falls back to the stock operation."""

    @staticmethod
    def forward(ctx, x, order, inverse, gemm=False, base=None):
        ctx.save_for_backward(inverse)
        ctx.gemm = gemm
        return _select(x, order, gemm, base)

    @staticmethod
    def backward(ctx, g):
        need = ctx.needs_input_grad
        return (_select(g, ctx.saved_tensors[0], ctx.gemm), None, None, None, g if len(need) > 4 and need[4] else None)[:len(need)]


def _select(x, order, gemm, base=None):
    if gemm:
        try:
            return permute(x, order, base)
        except Unsupported:
            pass
    y = x.index_select(-1, order)
    return y if base is None else base + y


def _gram(a, b, w2t):
    """a^T b -> [S, R]. Operand order as in the stock autograd: if w2 is stored as [R, S], compute (b^T a) and view it transposed.
    HiFi2 treats its two operands with different precision, so swapping them kept the error size but moved the weights apart by up to 4e-4 after a few AdamW steps."""
    s, r = w2t.shape
    stored_rs = not w2t.is_contiguous()
    try:
        return token_gram(b, a, m=r, n=s).t() if stored_rs else token_gram(a, b, m=s, n=r)
    except Unsupported:  # each core gathers a share of the whole w2, which is too much for a large one (from about 2400 tiles, factor 4): the stock product
        a, b = _rows(a, s), _rows(b, r)
        return torch.mm(b.t(), a).t() if stored_rs else torch.mm(a.t(), b)


def _rows(v, n):
    """[rows, n] in fp32 from flat [.., T, m*n] or stacked [T/32, m*32, n]."""
    if v.shape[-1] != n or v.dtype != torch.float32:
        v = registry.backend().retile.stack(v, v.shape[-1] // n, torch.float32)
    return v.reshape(-1, n)


def adds(layer):
    """Can the base output be added inside the kernel for this layer? If a separate output permutation remains (K), the last step is the permutation and nothing can be added inside it."""
    return layer.reorder is None or layer.rows is not None


def _args(layer, x, mcast, scale=None):
    if scale is None and getattr(layer, "scale", 1) != 1:  # A guess would be silently wrong: the caller may multiply the output already
        raise ValueError(f"layer.scale is {layer.scale}: pass scale=, the factor to apply inside (1 if you multiply the returned term yourself)")
    w1, w2 = scaled(layer.factor("w1"), 1 if scale is None else scale), layer.factor("w2")
    w2t = w2.t() if layer.rows is None else _Select.apply(w2.t(), layer.rows, layer.rows_inverse)
    return x, w1, w2t, w2.shape[1] < w2.shape[0], layer.up_l, layer.up_m, layer.tile_mask, mcast


def forward_lokr(layer, x, mcast=False, base=None, *, weight=None, drop_z=False, permute=False, scale=None):
    """Adapter term of one LoKr layer. layer is a module with factor("w1"), factor("w2"), up_l, up_m, tile_mask, reorder, inverse, rows, rows_inverse (see examples/). As in the stock version the output permutation is applied to the rows of w2 when it is the same for every slice,
    otherwise to the output. With base it returns base + adapter term instead of the adapter term.
    weight: the frozen base weight [N, K] instead of base; the layer then covers the base product too (LoKrLinear). drop_z: see LoKrTile. permute: output permutation as a matrix product (layers with a remaining permutation then accept base too).
    scale: factor on the adapter term, applied inside. Usually layer.scale, or 1 if you multiply the returned term yourself. Without it a layer whose scale is not 1 raises ValueError."""
    if (weight is not None or base is not None and not permute) and not adds(layer):
        raise Unsupported("the output permutation is the last step")
    args = _args(layer, x, mcast, scale)
    if weight is not None:
        return LoKrLinear.apply(*args, weight, drop_z)
    if adds(layer):
        return LoKrTile.apply(*args, base, drop_z)
    return _Select.apply(LoKrTile.apply(*args, None, drop_z), layer.reorder, layer.inverse, permute, base)
