"""LoRA ranks other than 32 without a card: ranks 8 and 16 padded to whole tiles, the layout of the summed forward above rank 32, and all gradients against fp64.
The card programs are the CPU formulas of cpu_scale.py."""
import sys

import cpu_scale as C
import torch
from cpu_scale import al, bf, f32, kept_ops, rnd
from torch.nn import functional as F

from p150a_kernels.config import Unsupported
from p150a_kernels.runtime import auto

n, bad = 0, []


def check(name, ok, note=""):
    global n
    n += 1
    if not ok:
        bad.append(name)
        print("FAIL", name, note, flush=True)


def ways(c, scale):
    """The ways of cpu_scale.lora_ways, with A and B passed as whole tiles and the layout chosen by sum_layout."""
    w, zero, tiles, out = c.w, torch.zeros(1, C.T, C.N, dtype=bf), al.whole_tiles, {}
    up = lambda b: al.scaled(tiles(b, 1), scale)
    layout = lambda x, a, b: al.sum_layout(x, lambda: F.linear(x.to(f32), tiles(a, 0)), tiles(b, 1), w)
    first = {"SumUp": lambda x, a, b: al.SumUp.apply(x, al.Down.apply(x, tiles(a, 0)), up(b), w, layout(x, a, b), True),
             "SumUpDown": lambda x, a, b: al.SumUpDown.apply(x, tiles(a, 0), up(b), w, layout(x, a, b), True, True)}
    again = {"SumUp": lambda x, a, b: kept_ops.KeptSum.apply(x, al.Down.apply(x, tiles(a, 0)), up(b), w, layout(x, a, b), True, zero),
             "SumUpDown": lambda x, a, b: kept_ops.KeptSumDown.apply(x, tiles(a, 0), up(b), w, layout(x, a, b), True, True, zero)}
    out["UpAdd"] = lambda x, a, b: al.UpAdd.apply(F.linear(x, w), al.Down.apply(x, a), al.scaled(b, scale))  # takes any rank as it is
    return out | first | {f"{k}, checkpoint": C.twice(first[k], again[k]) for k in again}


C.stand_in()
gen = torch.Generator().manual_seed(8)

for rank in (8, 16, 40):
    for dim, shape in ((0, (rank, 96)), (1, (96, rank))):
        wide = torch.randn(96, 96, generator=gen)
        p = torch.nn.Parameter(wide[:shape[0], :shape[1]].clone())
        y = al.whole_tiles(p, dim)
        more = -rank % 32
        check(f"rank {rank}, dim {dim}: zeros up to whole tiles", y.shape[dim] == rank + more and torch.equal(y.narrow(dim, 0, rank), p) and not y.narrow(dim, rank, more).any())
        g = torch.randn(y.shape, generator=gen)
        y.backward(g)
        check(f"rank {rank}, dim {dim}: the gradient has the size of the rank", torch.equal(p.grad, g.narrow(dim, 0, rank)) and p.grad.is_contiguous() and p.grad._base is None)
        opt = torch.optim.AdamW([p])
        opt.step()
        check(f"rank {rank}, dim {dim}: so has the optimizer state", {tuple(v.shape) for v in opt.state[p].values() if v.dim()} == {shape})
for rank in (32, 64, 96, 128):
    b = torch.randn(96, rank)
    check(f"rank {rank} goes to the kernel untouched", al.whole_tiles(b, 1) is b and al.whole_tiles(b, -1) is b)

for rank in (8, 16, 32, 64, 96, 128):
    c, trained = C.LoRA(rank), None
    trained = c.b
    for scale in (1.0, 0.5):
        for b, when in ((torch.zeros_like(trained), "B = 0"), (trained, "B != 0")):  # the first step, then a later one with what the first has remembered
            c.b = b
            for name, way in ways(c, scale).items():
                leaves = c.leaves()
                y = way(*leaves)
                y.backward(c.g)
                for q, p, want in zip(("y", *c.names), (y.detach(), *(v.grad for v in leaves)), c.truth(scale), strict=True):
                    ok = p is not None and p.shape == want.shape and (not p.any() if not want.any() else (p.double() - want).norm() <= C.TOLERANCE * want.norm())
                    check(f"rank {rank}, scale {scale}, {when}, {name}: {q}", ok)


def blocks(h, bt, kb):
    """h @ bt in fp32, summed over blocks of kb tiles along K as the card does it."""
    parts = [h[..., i:i + 32 * kb] @ bt[i:i + 32 * kb] for i in range(0, h.shape[-1], 32 * kb)]
    return sum(parts[1:], parts[0])


def layout(rank, stock, b, only=None):
    """What sum_layout chooses if the stock operations sum in blocks of `stock` tiles and the base product matches at kb 4."""
    auto.CHOICE.clear()
    calls = []

    def product(h, bt, *, out_dtype, kb=0):
        if only and kb not in only:
            raise Unsupported("no plan fits in L1")
        return blocks(h, bt, kb)

    al.tile_map_gemm = product
    al.sum_gemm = lambda pairs, *, out_dtype, rounds, kbs: ((pairs[0][0] @ pairs[0][1]) * (1 if kbs[0] == 4 else 1.01) + blocks(*pairs[1], kbs[1]).to(rounds[1])).to(out_dtype)
    real = F.linear
    F.linear = lambda x, w: blocks(x, w.t(), stock) if x.dtype == f32 else real(x, w)
    x, w, h = torch.randn(1, 64, 96, generator=gen).to(bf), torch.randn(96, 96, generator=gen).to(bf), torch.randn(1, 64, rank, generator=gen)
    try:
        got = [al.sum_layout(x, lambda: calls.append(1) or h, b, w) for _ in range(3)]
    finally:
        F.linear = real
    check(f"rank {rank}: the same answer every time", got[0] == got[1] == got[2], got)
    return got[0], len(calls)


for rank in (64, 96, 128):
    for stock in range(1, rank // 32 + 1):
        kb, _ = layout(rank, stock, torch.zeros(96, rank))
        same = kb is not None and kb[0] == 4 and (kb[1] == stock or rank == 64)
        check(f"rank {rank}, B = 0, stock sums {stock} tiles at a time: finds that order", same, kb)
kb, _ = layout(128, 4, torch.zeros(96, 128), only=(1,))
check("rank 128: no layout if the one with the stock bits does not fit", kb is None, kb)
kb, calls = layout(32, 1, torch.randn(96, 32, generator=gen))
check("rank 32: kb of the base product as a plain number, compared on the real values", kb == 4 and calls > 0, (kb, calls))
try:
    layout(8, 1, torch.zeros(96, 8))
    check("rank 8 without whole_tiles is refused", False)
except Unsupported:
    check("rank 8 without whole_tiles is refused", True)
print("checks", n, "failed", len(bad))
sys.exit(bool(bad))
