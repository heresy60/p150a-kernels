"""Two ways to add the LoRA up projection to the base output with their backward, the down projection, and both joined into one layer that also returns the summed dX.

For an adapter scale (alpha / rank) other than 1 pass scaled(B, scale) as B."""
import torch

from ..backends import registry
from ..ops.gemm import sum_gemm
from ..ops.lora import lora_down, lora_down_bwd, lora_dx, lora_up_bwd, lora_up_bwd_separate
from ..runtime import auto


def scaled(weight, scale):
    """One weight of the adapter (B of LoRA, w1 of LoKr) times the adapter scale. Scale the adapter here and nowhere else: the output and the gradients of the other weights and of x
    come from the scaled weight, and autograd multiplies the gradient of this one, so each carries the scale exactly once. The product is taken again in a recomputation. Scale 1 returns the weight itself and costs nothing."""
    return weight if scale == 1 else weight * scale


class UpAdd(torch.autograd.Function):
    """AddCast(y, F.linear(h, B)) as one node: the forward uses the stock operations, the backward reads the bf16 dY directly without converting it to fp32."""

    @staticmethod
    def forward(ctx, y, h, b):
        ctx.save_for_backward(h, b)
        return registry.backend().addcast.add(y, torch.nn.functional.linear(h, b))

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
    w = weight.t()  # Weights inside one program must be stored in the same direction. B is small, so make a transposed copy
    bt = b.t().contiguous() if w.is_contiguous() else b.t()
    return sum_gemm([(x, w), (h, bt)], out_dtype=torch.bfloat16, rounds=[torch.bfloat16, h.dtype], kbs=[kb, 1])
