"""How a layout is chosen, without a card. The kernel sums K in blocks and has the bits of the stock operation only with the right block size. The first call of a shape compares them and the answer is kept.
That first input can be all zero (the text of an empty caption, B of LoRA in the first step). Then every block size looks right, and a wrong one must not be kept for all later calls."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch
from torch.nn import functional as F

from p150a_kernels import ops
from p150a_kernels.autograd import lora as al
from p150a_kernels.backends import registry
from p150a_kernels.config import Unsupported
from p150a_kernels.ops import lora, norm
from p150a_kernels.runtime import auto

n, bad, bf, f32 = 0, [], torch.bfloat16, torch.float32
gen = torch.Generator().manual_seed(16)
rnd = lambda *s, dt=bf: torch.randn(*s, generator=gen).to(dt)
STOCK = 4  # tiles that the stock operations sum at a time


class Device(str):
    type = "tt"


class Library:
    """A card that knows the matrix products and add_cast, with the arguments of cpp/bindings/kohakutt/torch_ops.cpp. With another block size than the stock one the values are off by 3%."""

    @staticmethod
    def products(sums, rounds, out_dtype, kbs):
        """sums: for each output its pairs (x, w as it is used)."""
        outs = []
        for pairs in sums:
            y = 0
            for (x, w), dtype, kb in zip(pairs, rounds, kbs, strict=True):
                part = x.to(f32) @ w.to(f32) * (1 if min(kb or STOCK, tiles(w)) == min(STOCK, tiles(w)) else 1 + 2**-5)
                y = y + part.to(dtype).to(f32)
            outs.append(y.to(out_dtype))
        return outs, ("gemm", "plan", ""), ""

    def tile_map_gemm(self, xs, w, turned, mapping, order, out_dtype, fidelity, kb, layout, card):
        return self.products([[(xs[0], w.t() if turned else w)]], [f32], out_dtype or xs[0].dtype, [kb])

    def sum_gemm(self, xs, ws, turned, rounds, kbs, direct, out_dtype, fidelity, layout, card):
        return self.products([[(x, w.t() if t else w) for x, w, t in zip(xs, ws, turned, strict=True)]], rounds or [x.dtype for x in xs], out_dtype or xs[0].dtype, kbs)

    def multi_gemm(self, x, ws, turned, out_dtype, fidelity, kb, layout, card):
        return self.products([[(x, w.t() if t else w)] for w, t in zip(ws, turned, strict=True)], [f32], out_dtype or x.dtype, [kb])

    def add_cast(self, y, d, card):
        return [(y.to(f32) + d).to(y.dtype)], ("add_cast", "plan", ""), ""


tiles = lambda w: -(-w.shape[0] // 32)


class Backend:
    DEVICE_TYPE = Device.type
    library, grid, fidelity, storage_format = (staticmethod(f) for f in (lambda: Library(), lambda: (2, 2), lambda: "HiFi2", lambda t: str(t.dtype)))


def check(name, ok, note=""):
    global n
    n += 1
    print("PASS" if ok else "FAIL", name, "" if ok else note, flush=True)
    bad.extend([] if ok else [name])


def linear_backward(x, g, w, mask):  # exists only on the card
    return (g @ w if mask[0] else None), (g[0].t() @ x[0] if mask[1] else None), None


registry._active = ("kohakutt", Backend)
Backend.linear_backward = staticmethod(linear_backward)
torch.Tensor.device = property(lambda self: Device("cpu"))  # all tensors of this test say that they are on the card
F.linear = lambda x, w: (x.to(f32) @ w.to(f32).t()).to(x.dtype)
M = K = 256  # 8 tiles, so blocks of 1, 2, 4 and 8 all differ
x, x32, a, w, d = rnd(1, M, K), rnd(1, M, K, dt=f32), rnd(32, K, dt=f32), rnd(K, 96, dt=f32), rnd(1, M, 32, dt=f32)


def summed(rank):
    base = rnd(96, K)

    def go(x, h, b):
        with torch.no_grad():
            kb = al.sum_layout(x, h, b, base)
            return "no layout" if kb is None else al.summed(x, h, b, base, kb)
    return go, lambda x, h, b: al.add(F.linear(x, base), F.linear(h, b)), (x, rnd(1, M, rank, dt=f32), rnd(96, rank, dt=f32))


# name: the function, the stock operations, the inputs
CASES = {
    "lora_down": (lora.lora_down, lambda x, a: F.linear(x.to(f32), a), (x, a)),
    "lora_down_bwd": (lora.lora_down_bwd, lambda d, x, a: ((d @ a).to(bf), d[0].t() @ x[0].to(f32)), (d, x, a)),
    "tile_map_gemm, auto": (lambda x, w: ops.tile_map_gemm(x, w, mode="auto"), lambda x, w: x @ w, (x32, w)),
    "tile_map_gemm, auto, W stored turned": (lambda x, w: ops.tile_map_gemm(x, w.t().contiguous().t(), mode="auto"), lambda x, w: x @ w, (x32, w)),
    "multi_gemm, auto": (lambda x, w, v: ops.multi_gemm(x, [w, v], mode="auto"), lambda x, w, v: (x @ w, x @ v), (x32, w, rnd(K, 32, dt=f32))),
    "sum_gemm, auto": (lambda x, w, y, v: ops.sum_gemm([(x, w), (y, v)], mode="auto"), lambda x, w, y, v: x @ w + y @ v, (x32, w, rnd(1, M, K, dt=f32), rnd(K, 96, dt=f32))),
    "LoRA sum, rank 32": summed(32),
    "LoRA sum, rank 256": summed(256),
}
for name, (ours, stock, real) in CASES.items():
    want = stock(*real)
    for zeros in [(), *((i,) for i in range(len(real))), tuple(range(len(real)))]:  # in the first call nothing is zero, then each input alone, then all
        auto.CHOICE.clear()
        ours(*(torch.zeros_like(t) if i in zeros else t for i, t in enumerate(real)))
        got = ours(*real)
        same = got if isinstance(got, str) else all(torch.equal(p, q) for p, q in zip(*(v if isinstance(v, tuple) else (v,) for v in (got, want)), strict=True))
        check(f"{name}: first call with {'zeros in input ' + ', '.join(map(str, zeros)) if zeros else 'real values'}, then the stock bits", same is True, (same, auto.CHOICE))

F.rms_norm = lambda v, shape, weight, eps: (v if v.dtype == f32 else v * (1 + 2**-5)) * weight  # a card on which the norm straight from bf16 has other bits
for first in (torch.zeros_like(x), x):
    auto.CHOICE.clear()
    try:
        norm.rms_norm(first, torch.ones(K), 1e-6)
        got = "accepted"
    except Unsupported:
        got = "refused"
    check(f"rms_norm with other bits: refused, first call with {'real values' if first is x else 'zeros'}", got == "refused", got)
# a comparison that breaks off with an error decides nothing: the next call of the shape compares again
auto.CHOICE.clear()
BROKEN = [True]


def candidate(kb):
    if kb == 4 and BROKEN[0]:
        raise RuntimeError("the queue is broken")
    return x32 if kb == 8 else x32 + 1


def picked():
    try:
        return auto.pick("breaks off", (1,), lambda: x32, candidate)
    except RuntimeError as e:
        return str(e)


got = [picked(), picked()]
check("a comparison that breaks off is an error in every call", got == ["the queue is broken"] * 2, got)
BROKEN[0] = False
check("and is made again once it can be finished", picked() == 8, auto.CHOICE)
print("checks", n, "failed", len(bad))
sys.exit(bool(bad))
