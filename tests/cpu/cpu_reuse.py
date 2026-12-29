"""Existing operations called differently, without a card: only a matching layout is chosen, otherwise the stock version is used, when rows are spread over all cores, and a backward on a dropped Z stops."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch

from p150a_kernels.autograd import lokr as ak
from p150a_kernels.autograd import lora as al
from p150a_kernels.autograd.cut import DropHead
from p150a_kernels.autograd.kept import BaseLinear
from p150a_kernels.config import Unsupported
from p150a_kernels.ops import lokr as ok
from p150a_kernels.ops import lora as ol
from p150a_kernels.runtime import auto, launch

bad, bf, f32 = [], torch.bfloat16, torch.float32
gen = torch.Generator().manual_seed(3)
rnd = lambda *s, dt=bf: torch.randn(*s, generator=gen).to(dt)


def check(name, good, note=""):
    print("PASS" if good else "FAIL", name, note, flush=True)
    bad.extend([] if good else [name])


def refuses(f, kind=Unsupported):
    try:
        f()
        return False
    except kind:
        return True


g, w, acc, x = rnd(1, 64, 96), rnd(96, 128), rnd(1, 64, 128), rnd(1, 64, 128)
dh, a, order = rnd(1, 64, 32, dt=f32), rnd(32, 128, dt=f32), torch.randperm(128, generator=gen)
saved = ok.mm_mix, launch.grid_key, ol.gemm.sum_gemm, ol.lora_down_bwd, ol.gemm.tile_map_gemm
launch.grid_key = lambda: (2, 3)
seen = []


def mm_mix(g, w, w1, *, q, out_shape, kb, addend):  # a card where a few elements (few) differ a little (step)
    seen.append((kb, bool(g.any())))
    if step is None:
        raise Unsupported("L1")
    y = g @ w + addend
    y.view(-1)[:few] *= 1 + step
    return y


try:
    ok.mm_mix = mm_mix
    g, acc = rnd(1, 2048, 96), rnd(1, 2048, 128)
    want = g @ w + acc
    for few, step, use in ((0, 0, True), (2, 2**-7, True), (30, 2**-7, False), (2, 0.1, False), (0, None, False)):  # 1 in 100,000 of 260,000 elements is 2.6
        auto.CHOICE.clear(), seen.clear()
        got = [ok.gemm_add(torch.zeros_like(g), w, torch.zeros_like(acc)), ok.gemm_add(g, w, acc)]
        v = list(auto.CHOICE.values())
        check(f"gemm_add: {few} elements off by {step} -> {'used' if use else 'stock'}", len(v) == 1 and isinstance(v[0], int) == use and len(seen) == (3 if use else 1) and seen[0][1] and torch.equal(got[1], mm_mix(g, w, None, q=1, out_shape=None, kb=16, addend=acc) if use else want), v)
    g, acc = g[:, :64], acc[:, :64]
    ol.lora_down_bwd = lambda g, x, a, need: ((g @ a).to(x.dtype), None)
    want = g @ w + (dh @ a).to(bf)
    for good, kind in (((2, 1), int), (None, str)):
        auto.CHOICE.clear()
        ol.gemm.sum_gemm = lambda pairs, *, out_dtype, rounds, kbs: (lambda y: y if tuple(kbs) == good else y * (1 + 2**-7))(pairs[0][0] @ pairs[0][1] + (pairs[1][0] @ pairs[1][1]).to(rounds[1]))
        check(f"LoRA dX: matching K blocks {good}", torch.equal(ol.lora_dx(g, dh, x, a, w), want) and all(isinstance(v, kind) for v in auto.CHOICE.values()), auto.CHOICE)
finally:
    ok.mm_mix, launch.grid_key, ol.gemm.sum_gemm, ol.lora_down_bwd, ol.gemm.tile_map_gemm = saved
    auto.CHOICE.clear()
check("refuses CPU tensors", refuses(lambda: ok.permute(x, order)) and not ol.can_lora_down(x, a))

p = ok._matrix(order)
check("the permutation matrix equals index_select", torch.equal((x[0].double() @ p.double()).to(bf), x[0].index_select(-1, order)))
check("one copy per permutation", ok._matrix(order.clone()) is p and ok._matrix(torch.argsort(order)) is not p)
moved = order.clone()
ok._matrix(moved)
moved.copy_(order.flip(0))
check("a permutation changed in place gets a new matrix", torch.equal((x[0].double() @ ok._matrix(moved).double()).to(bf), x[0].index_select(-1, moved)))
with torch.inference_mode():
    check("a permutation made in inference mode", ok._matrix(order.clone()) is p)


def head(f):
    v = x.clone().requires_grad_()
    y = f(v)
    (y * y).sum().backward()
    return y.detach(), v.grad


check("DropHead: output and gradient", all(torch.equal(p, q) for p, q in zip(head(lambda v: v[:, 32:]), head(lambda v: DropHead.apply(v, 32)))))

# a forward that dropped Z must stop if it is differentiated outside checkpoint
saved, ak.mm_mix = ak.mm_mix, lambda x, w, w1, *, q, out_shape, save_z=False, addend=None, **k: torch.zeros(out_shape, dtype=bf) if not save_z else (torch.zeros(out_shape, dtype=bf), torch.zeros(2, 64, 32))
try:
    v, w1, w2 = rnd(1, 64, 128).requires_grad_(), rnd(2, 2, dt=f32).requires_grad_(), rnd(64, 32, dt=f32).requires_grad_()
    y = ak.LoKrTile.apply(v, w1, w2, False, None, None, None, False, None, True)
    check("backward on a dropped Z raises an error", refuses(lambda: y.sum().backward(), RuntimeError))
    heavy = rnd(64, 128).requires_grad_()
    check("refuses a base weight that is not frozen", refuses(lambda: ak.LoKrLinear.apply(v, w1, w2, False, None, None, None, False, heavy)))
finally:
    ak.mm_mix = saved
heavy, a, b = rnd(96, 128).requires_grad_(), rnd(32, 128, dt=f32), rnd(96, 32, dt=f32)
for name, f in (("SumUp", lambda: al.SumUp.apply(x, rnd(*x.shape[:-1], 32, dt=f32), b, heavy, 1, False)), ("SumUpDown", lambda: al.SumUpDown.apply(x, a, b, heavy, 1, False)), ("BaseLinear", lambda: BaseLinear.apply(x, heavy))):
    try:
        f()
        check(f"{name} refuses a base weight that is not frozen", False)
    except launch.Unsupported as e:
        check(f"{name} refuses a base weight that is not frozen", "frozen" in str(e), e)
print("failed", len(bad), bad)
sys.exit(bool(bad))
