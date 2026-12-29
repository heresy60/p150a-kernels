"""Two ways to add the LoRA up projection to the base output with their backward, the down projection, and both joined into one layer that also returns the summed dX.

For an adapter scale (alpha / rank) other than 1 pass scaled(B, scale) as B. For a rank that is not a multiple of 32 pass whole_tiles(A, 0) and whole_tiles(B, 1)."""
import torch

from ..backends import registry
from ..config import Unsupported
from ..ops.addcast import add
from ..ops.gemm import sum_gemm, tile_map_gemm
from ..ops.lora import lora_down, lora_down_bwd, lora_dx, lora_up_bwd, lora_up_bwd_separate
from ..runtime import auto
from ..runtime import launch as core


def scaled(weight, scale):
    """One weight of the adapter (B of LoRA, w1 of LoKr) times the adapter scale. Scale the adapter here and nowhere else: the output and the gradients of the other weights and of x
    come from the scaled weight, and autograd multiplies the gradient of this one, so each carries the scale exactly once. The product is taken again in a recomputation. Scale 1 returns the weight itself and costs nothing."""
    return weight if scale == 1 else weight * scale


def frozen(ctx, i):
    """Refuses a base weight (argument i) that wants a gradient. The backward does not compute it, and None would go unnoticed."""
    if ctx.needs_input_grad[i]:
        raise Unsupported("the base weight must be frozen")


class WholeTiles(torch.autograd.Function):
    """See whole_tiles."""

    @staticmethod
    def forward(ctx, weight, dim):
        ctx.dim, ctx.size = dim, weight.shape[dim]
        more = [0, 0] * weight.dim()
        more[2 * (weight.dim() - 1 - dim) + 1] = -ctx.size % 32
        return torch.nn.functional.pad(weight, more)

    @staticmethod
    def backward(ctx, g):
        return g.narrow(ctx.dim, 0, ctx.size).clone(memory_format=torch.contiguous_format), None


def whole_tiles(weight, dim):
    """weight with zeros appended along dim up to the next multiple of 32. The gradient is cut back, so the parameter, its optimizer state and the saved file keep the size of the rank.
    The products read whole tiles. A tile of a narrow tensor may hold anything in its hidden part (a slice of a wider one does), so the zeros are written, not assumed. A multiple of 32 returns the weight itself."""
    dim %= weight.dim()
    return WholeTiles.apply(weight, dim) if weight.shape[dim] % 32 else weight


class UpAdd(torch.autograd.Function):
    """AddCast(y, F.linear(h, B)) as one node: the forward uses the stock operations, the backward reads the bf16 dY directly without converting it to fp32."""

    @staticmethod
    def forward(ctx, y, h, b):
        ctx.save_for_backward(h, b)
        return add(y, torch.nn.functional.linear(h, b))

    @staticmethod
    def backward(ctx, g):
        h, b = ctx.saved_tensors
        dh, db = _up_bwd(g, h, b, True)
        return g, (dh if ctx.needs_input_grad[1] else None), (db if ctx.needs_input_grad[2] else None)


class Down(torch.autograd.Function):
    """F.linear(x.to(fp32), A). Keeps the bf16 x for the backward instead of an fp32 copy. wide: see ops.lora.lora_down."""

    @staticmethod
    def forward(ctx, x, a, wide=False):
        ctx.save_for_backward(x, a)
        return lora_down(x, a, wide) if wide else lora_down(x, a)

    @staticmethod
    def backward(ctx, g):
        x, a = ctx.saved_tensors
        return (*lora_down_bwd(g, x, a, ctx.needs_input_grad[:2]), None)[:len(ctx.needs_input_grad)]


class SumUp(torch.autograd.Function):
    """x W + h B^T (base output rounded to bf16 + fp32 adapter output, rounded at the same places as the stock AddCast). W is frozen."""

    @staticmethod
    def forward(ctx, x, h, b, weight, kb, five):
        frozen(ctx, 3)
        ctx.save_for_backward(h, b)
        ctx.weight, ctx.five = weight, five
        return summed(x, h, b, weight, kb)

    @staticmethod
    def backward(ctx, g):
        h, b = ctx.saved_tensors
        need = ctx.needs_input_grad
        gx = dh = db = None
        if need[0]:
            gx = g @ ctx.weight
        if need[1] or need[2]:
            dh, db = _up_bwd(g, h, b, ctx.five)
        return gx, (dh if need[1] else None), (db if need[2] else None), None, None, None


def _up_bwd(g, h, b, five):
    """(dH, dB [N, r]) of the up projection. If five: one program, or two if L1 is too small for that (large ranks), or the stock operations. What fits is remembered per size."""
    def stock():
        f = g.to(h.dtype)
        return f @ b, f.reshape(-1, f.shape[-1]).t() @ h.reshape(-1, h.shape[-1])

    def ours(program):
        dh, db = program(g, h, b.t())
        return dh, db.t()

    if not five:
        return stock()
    ways = {"one program": lambda: ours(lora_up_bwd), "two programs": lambda: ours(lora_up_bwd_separate), "stock operations": stock}
    return auto.first_fit("LoRA up backward", (g.numel() // g.shape[-1], g.shape[-2], *b.shape, g.dtype, h.dtype, b.dtype, b.is_contiguous()), ways)


class SumUpDown(torch.autograd.Function):
    """Down and SumUp as one layer: x W + (x A^T) B^T. The backward adds the base dX and the adapter dX in one program (ops.lora.lora_dx).
    Use it when only this layer reads x. If several layers read the same x, autograd adds in a different order and the last digits change. W is frozen."""

    @staticmethod
    def forward(ctx, x, a, b, weight, kb, five, wide=False):
        frozen(ctx, 3)
        return summed(x, SumUpDown.save(ctx, x, a, b, weight, five, wide), b, weight, kb)

    @staticmethod
    def save(ctx, x, a, b, weight, five, wide):
        h = lora_down(x, a, wide) if wide else lora_down(x, a)
        ctx.save_for_backward(x, a, h, b)
        ctx.weight, ctx.five = weight, five
        return h

    @staticmethod
    def backward(ctx, g):
        x, a, h, b = ctx.saved_tensors
        need = ctx.needs_input_grad
        dh, db = _up_bwd(g, h, b, ctx.five)
        gx = lora_dx(g, dh, x, a, ctx.weight) if need[0] else None
        ga = lora_down_bwd(dh, x, a, (False, True))[1] if need[1] else None
        return (gx, ga, (db if need[2] else None), None, None, None, None, None)[:len(need)]


def summed(x, h, b, weight, kb):
    """bf16(x W^T) + h B^T, added once. kb: what sum_layout returned, the K accumulation block of the base product, or a pair with the one of the adapter product (default 1)."""
    w = weight.t()  # Weights inside one program must be stored in the same direction. B is small, so make a transposed copy
    bt = b.t().contiguous() if w.is_contiguous() else b.t()
    return sum_gemm([(x, w), (h, bt)], out_dtype=torch.bfloat16, rounds=[torch.bfloat16, h.dtype], kbs=list(kb) if isinstance(kb, tuple) else [kb, 1])


def sum_layout(x, h, b, weight):
    """The kb for summed (SumUp, SumUpDown) that gives the bits of the stock operations, or None if there is none. A new shape is compared once.
    h: x A^T, or a function that computes it and is called only for a new shape. b: B, padded with whole_tiles if its rank is not a multiple of 32.

    Up to rank 32 the adapter product has a single K block and the comparison runs on the real values. Above it the order of its fp32 partial sums matters too. That difference is invisible in the bf16 sum, and
    everything matches while B is zero in the first step, so the adapter product is compared alone, in fp32, on random values of very different size."""
    n, r = b.shape
    linear, key = torch.nn.functional.linear, (x.numel() // x.shape[-1], x.shape[-1], n, r, core.tile_bytes(weight.t()), weight.is_contiguous())
    if r % 32:
        raise Unsupported("the rank must be a multiple of 32, see whole_tiles")
    with torch.no_grad():
        if r <= 32:
            value = lambda: h() if callable(h) else h
            return auto.pick("LoRA sum", key, lambda: add(linear(x, weight), linear(value(), b)), lambda kb: summed(x, value(), b, weight, kb))
        box = []

        def draw():
            if not box:
                gen = torch.Generator().manual_seed(31)
                wild = lambda *s: (torch.randn(s, generator=gen) * torch.exp2(torch.randint(-12, 1, s, generator=gen))).to(b.dtype).to(b.device)
                box.extend((wild(*x.shape[:-1], r), wild(n, r)))
            return box

        whole = r // 32
        j = auto.pick("LoRA sum, adapter", key, lambda: linear(*draw()), lambda k: tile_map_gemm(draw()[0], draw()[1].t(), out_dtype=b.dtype, kb=k), range(whole, 0, -1))
        kb = None if j is None else auto.pick("LoRA sum", key, lambda: add(linear(x, weight), linear(*draw())), lambda k: summed(x, *draw(), weight, (k, j)))
        return None if kb is None else (kb, j)
