"""Parts for less recomputation: keep the output of the first forward, and when checkpoint recomputes, rebuild only the graph without computing.

checkpoint pairs the tensors saved by the first forward and by the recomputation in order, so each pair (BaseLinear and KeptLinear, SumUp and KeptSum)
saves the same tensors in the same order. The backward calls the same operations as the stock version. The model side chooses what to keep."""
import torch

from ..backends import registry
from ..runtime import launch as core
from .lokr import LoKrLinear, LoKrTile, _args, _select, adds
from .lora import SumUp, SumUpDown, frozen


class BaseLinear(torch.autograd.Function):
    """Frozen linear layer x W^T. Same operation as the stock F.linear, wrapped so that we decide how many tensors are saved."""

    @staticmethod
    def forward(ctx, x, weight):
        frozen(ctx, 1)
        ctx.save_for_backward(x, weight)
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, g):
        x, weight = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        if core.on_card(g):  # exactly the operation the stock autograd calls
            return registry.backend().linear_backward(x, g, weight, [True, False, False])[0], None
        return g @ weight, None


class KeptLinear(BaseLinear):
    """Recomputation counterpart of BaseLinear. Its value is never used (KeptAdd returns the kept sum), so nothing is computed."""

    @staticmethod
    def forward(ctx, x, weight, kept):
        ctx.save_for_backward(x, weight)
        return kept.view_as(kept)

    @staticmethod
    def backward(ctx, g):
        return *BaseLinear.backward(ctx, g), None


class KeptAdd(torch.autograd.Function):
    """Recomputation counterpart of base output + adapter output. Returns the kept sum."""

    @staticmethod
    def forward(ctx, base, delta, kept):
        return kept.view_as(kept)

    @staticmethod
    def backward(ctx, g):
        return g, g, None


class KeptSelect(torch.autograd.Function):
    """Recomputation counterpart of the output permutation (_Select). Its value is never used, so nothing is selected."""

    @staticmethod
    def forward(ctx, x, inverse, kept, gemm=False):
        ctx.save_for_backward(inverse)
        ctx.gemm = gemm
        return kept.view_as(kept)

    @staticmethod
    def backward(ctx, g):
        return (_select(g, ctx.saved_tensors[0], ctx.gemm), None, None, None)[:len(ctx.needs_input_grad)]


class KeptLoKrLinear(LoKrLinear):
    """Recomputation counterpart of LoKrLinear. Rebuilds the Z that the backward reads and skips the base product and the addition."""

    @staticmethod
    def forward(ctx, x, w1, w2t, first, up_p, up_q, mask, mcast, weight, kept):
        ctx.weight = weight
        LoKrTile.forward(ctx, x, w1, w2t, first, up_p, up_q, mask, mcast)
        return kept.view_as(kept)


def replay_lokr(layer, x, kept, mcast=False, *, weight=None, permute=False, scale=None):
    """Recomputation counterpart of forward_lokr: rebuilds the intermediates the backward reads and skips the permutation that only the output needs. Do not use
    the returned value unless weight was given (a layer that also covers the base). scale: as in the first forward."""
    args = _args(layer, x, mcast, scale)
    if weight is not None:
        return KeptLoKrLinear.apply(*args, weight, kept)
    y = LoKrTile.apply(*args, None)
    return y if adds(layer) else KeptSelect.apply(y, layer.inverse, kept, permute)


class KeptSum(SumUp):
    """Recomputation counterpart of SumUp."""

    @staticmethod
    def forward(ctx, x, h, b, weight, kb, five, kept):
        ctx.save_for_backward(h, b)
        ctx.weight, ctx.five = weight, five
        return kept.view_as(kept)

    @staticmethod
    def backward(ctx, g):
        return *SumUp.backward(ctx, g), None


class KeptSumDown(SumUpDown):
    """Recomputation counterpart of SumUpDown. Rebuilds the h that the backward reads."""

    @staticmethod
    def forward(ctx, x, a, b, weight, kb, five, wide, kept):
        SumUpDown.save(ctx, x, a, b, weight, five, wide)
        return kept.view_as(kept)
