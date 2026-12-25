"""lora_down without a card: the rule that picks a layout (it must not pick a wrong one even if the first gradient is zero), falling back to the stock version, autograd hookup."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch

from p150a_kernels.autograd import lora as al
from p150a_kernels.config import Unsupported
from p150a_kernels.ops import lora as ol
from p150a_kernels.runtime import auto, launch

bad, bf, f32 = [], torch.bfloat16, torch.float32


def check(name, ok, note=""):
    print("PASS" if ok else "FAIL", name, note, flush=True)
    bad.extend([] if ok else [name])


g = torch.Generator().manual_seed(1)
x, a, d = torch.randn(1, 64, 96, generator=g).to(bf), torch.randn(32, 96, generator=g), torch.randn(1, 64, 32, generator=g)
try:
    ol.lora_down(x, a)
    check("refuses a CPU tensor", False)
except Unsupported:
    check("refuses a CPU tensor", True)


def linear_backward(x, g, w, mask):  # CPU stand-in for an operation that exists only on the card
    return (g @ w if mask[0] else None), ((x[0].t() @ g[0]).t() if mask[1] else None), None


def fake(good):
    def tile_map_gemm(x, w, *, out_dtype=None, kb=0):  # a kernel where only the K blocks in `good` match the stock version and the others differ in the last digit
        y = (x[0] @ w)[None] if x.dim() == 3 else (w.t().to(f32) @ x.t()).t()
        return (y if kb in good else y * (1 + 2**-7)).to(out_dtype)
    return tile_map_gemm


saved = ol.gemm.tile_map_gemm, launch.grid_key
torch.ops.aten.linear_backward, launch.grid_key = linear_backward, lambda: ("test",)
want = (d @ a).to(bf), (x[0].to(f32).t() @ d[0]).t()
same = lambda p, q: all(u.dtype == v.dtype and torch.equal(u, v) for u, v in zip(p, q, strict=True))
try:
    for good, chosen in (({2}, 2), ({4, 8}, 4), (set(), "no bit-identical kb")):
        auto.CHOICE.clear()
        ol.gemm.tile_map_gemm = fake(good)
        zero = ol.lora_down_bwd(torch.zeros_like(d), x, a)
        got = ol.lora_down_bwd(d, x, a)
        check(f"matching K blocks {sorted(good)}: {chosen} even if the first gradient is zero", set(auto.CHOICE.values()) == {chosen} and len(auto.CHOICE) == 2 and same(got, want) and not any(v.any() for v in zero), auto.CHOICE)
    check("computes only the needed side", [v is None for v in ol.lora_down_bwd(d, x, a, (False, True))] == [True, False] and [v is None for v in ol.lora_down_bwd(d, x, a, (True, False))] == [False, True])
finally:
    (ol.gemm.tile_map_gemm, launch.grid_key), _ = saved, auto.CHOICE.clear()

real = al.lora_down, al.lora_down_bwd
al.lora_down = lambda x, a: torch.nn.functional.linear(x.to(a.dtype), a)
al.lora_down_bwd = lambda g, x, a, need: (((g @ a).to(x.dtype) if need[0] else None), ((x[0].to(a.dtype).t() @ g[0]).t() if need[1] else None))
try:
    def run(f):
        u, v = x.clone().requires_grad_(), a.clone().requires_grad_()
        y = f(u, v)
        y.backward(d)
        return y.detach(), u.grad, v.grad

    check("Down: output and both gradients equal the stock autograd", same(run(al.Down.apply), run(lambda u, v: torch.nn.functional.linear(u.to(f32), v))))
finally:
    al.lora_down, al.lora_down_bwd = real
print("failed", len(bad), bad)
sys.exit(bool(bad))
