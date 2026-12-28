"""Adapter scale (alpha / rank, strength) without a card. At scale 0.5 the output and dA, dB, dW1, dW2, dX are compared with fp64, once per way through the autograd code.
Then the scale is left out or applied twice on purpose, and the same comparison has to fail.
The card programs are replaced by the same formulas on the CPU. The autograd code, which is where the scale enters, is the real one."""
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from p150a_kernels.autograd import kept as kept_ops
from p150a_kernels.autograd import lokr as ak
from p150a_kernels.autograd import lora as al
from p150a_kernels.autograd.lokr_sizes import Plan
from p150a_kernels.config import Unsupported
from p150a_kernels.runtime import launch

torch.set_num_threads(2)
bf, f32 = torch.bfloat16, torch.float32
gen = torch.Generator().manual_seed(11)
rnd = lambda *s, dt=f32, by=1.0: (torch.randn(*s, generator=gen) * by).to(dt)
T, TOLERANCE = 64, 0.01  # bf16 rounding is about 0.002, a wrong factor of 2 is 0.5 or 1.0


# ---------------------------------------------------------------- the card programs as CPU formulas
def tokens(v, m, n):
    """[T, m, n] fp32 from flat [.., T, m*n] or stacked [T/32, m*32, n]."""
    v = v.to(f32)
    return v.reshape(-1, m, n) if v.shape[-1] == m * n else v.reshape(-1, m, 32, n).transpose(1, 2).reshape(-1, m, n)


def stack(v):
    t, m, n = v.shape
    return v.reshape(t // 32, 32, m, n).transpose(1, 2).reshape(t // 32, m * 32, n)


def mix(x, w1, *, flip=False):
    w = w1.t() if flip else w1
    return stack(torch.einsum("pq,tqs->tps", w, tokens(x, w.shape[1], x.shape[-1] // w.shape[1])))


def mm_mix(x, w_sr, w1=None, *, q, out_shape, flip=False, out_dtype=bf, save_z=False, kb=0, addend=None):
    z = y = tokens(x, q, w_sr.shape[0]) @ w_sr
    if w1 is not None:
        y = torch.einsum("pq,tqr->tpr", w1.t() if flip else w1, z)
    y = y.reshape(out_shape).to(out_dtype)
    y = y if addend is None else addend + y
    return (y, stack(z)) if save_z else y


def slice_gram(g, z, *, p, q, r):
    return torch.einsum("gar,gbr->ab", stack(tokens(g, p, r)), stack(tokens(z, q, r)))


def gram(a, b, w2t):
    s, r = w2t.shape
    rows = lambda v, n: tokens(v, v.numel() // (T * n), n).reshape(-1, n)
    return rows(a, s).t() @ rows(b, r)


def fused_backward(g, x, w1, w2t, *, suppliers=-1):
    u = mix(g, w1, flip=True)
    return mm_mix(u, w2t.t(), q=w1.shape[1], out_shape=x.shape, out_dtype=x.dtype), gram(x, u, w2t)


def lora_down_bwd(g, x, a, need=(True, True)):
    flat = lambda t: t.reshape(-1, t.shape[-1])
    return (g @ a).to(x.dtype) if need[0] else None, flat(g).t() @ flat(x).to(a.dtype) if need[1] else None


def stand_in(fused=True):
    al.lora_down = lambda x, a, wide=False: F.linear(x.to(a.dtype), a)
    al.lora_down_bwd = lora_down_bwd
    al.lora_dx = lambda g, dh, x, a, weight: g @ weight + (dh @ a).to(x.dtype)
    al.lora_up_bwd = lambda g, h, b_rn: (g.to(f32) @ b_rn.t(), h.reshape(-1, h.shape[-1]).t() @ g.reshape(-1, g.shape[-1]).to(f32))
    al.sum_gemm = lambda pairs, *, out_dtype, rounds, kbs: sum((x @ w).to(d) for (x, w), d in zip(pairs, rounds)).to(out_dtype)
    al.tile_map_gemm = lambda x, w, *, out_dtype, kb=0: x.to(out_dtype) @ w.to(out_dtype)
    al.registry.backend = lambda: SimpleNamespace(addcast=SimpleNamespace(add=lambda y, d: y + d.to(y.dtype)), fidelity=lambda: "HiFi2", numerics=lambda fidelity: nullcontext())
    launch.grid_key = lambda: ("test",)
    ak.mix, ak.mm_mix, ak.slice_gram, ak._gram, ak.fused_backward = mix, mm_mix, slice_gram, gram, fused_backward
    ak.gemm_add = lambda g, weight, acc: g @ weight + acc
    ak.lokr_sizes = SimpleNamespace(plan=lambda w1, w2t, x: Plan(True, fused=fused))


# ---------------------------------------------------------------- layers
K, N, RANK = 384, 256, 32


class LoRA:
    names = ("dX", "dA", "dB")

    def __init__(self, rank=RANK):
        self.x, self.a, self.b = rnd(1, T, K, dt=bf), rnd(rank, K, by=0.05), rnd(N, rank, by=0.05)
        self.w, self.g = rnd(N, K, dt=bf, by=0.01), rnd(1, T, N, dt=bf)

    def leaves(self, double=False):
        return [(v.double() if double else v.clone()).requires_grad_() for v in (self.x, self.a, self.b)]

    def truth(self, scale):
        x, a, b = self.leaves(True)
        y = x @ self.w.double().t() + scale * (x @ a.t() @ b.t())
        y.backward(self.g.double())
        return y.detach(), x.grad, a.grad, b.grad


class LoKr:
    names = ("dX", "dW1", "dW2")

    def __init__(self, s, r, order=None, p=4, q=2):
        self.x, self.w1, self.w2 = rnd(1, T, q * s, dt=bf), rnd(p, q, by=0.3), rnd(r, s, by=0.1)
        self.w, self.g = rnd(p * r, q * s, dt=bf, by=0.01), rnd(1, T, p * r, dt=bf)
        rows = torch.randperm(r, generator=gen) if order == "rows" else None
        self.reorder = None if order is None else (torch.arange(p)[:, None] * r + rows).reshape(-1) if order == "rows" else torch.randperm(p * r, generator=gen)
        self.layer = dict(up_l=torch.eye(p).repeat_interleave(32, 0), up_m=torch.eye(q).repeat_interleave(32, 0), tile_mask=torch.eye(32).repeat(p, q), rows=rows)
        self.layer |= dict(rows_inverse=None if rows is None else rows.argsort(), reorder=self.reorder, inverse=None if order is None else self.reorder.argsort())

    def leaves(self, double=False):
        return [(v.double() if double else v.clone()).requires_grad_() for v in (self.x, self.w1, self.w2)]

    def module(self, w1, w2, **scale):
        return SimpleNamespace(factor=lambda n: {"w1": w1, "w2": w2}[n], **self.layer, **scale)

    def truth(self, scale):
        x, w1, w2 = self.leaves(True)
        d = torch.kron(w1, w2)
        y = x @ self.w.double().t() + scale * (x @ (d if self.reorder is None else d[self.reorder]).t())
        y.backward(self.g.double())
        return y.detach(), x.grad, w1.grad, w2.grad


def lora_ways(c, scale):
    """name -> f(x, a, b) -> y. A name with "replay" returns a stored value, so only its gradients say something."""
    w, zero = c.w, torch.zeros(1, T, N, dtype=bf)
    up = lambda b: al.scaled(b, scale)
    first = {"SumUp": lambda x, a, b: al.SumUp.apply(x, al.Down.apply(x, a), up(b), w, 0, True),
             "SumUp, stock up backward": lambda x, a, b: al.SumUp.apply(x, al.Down.apply(x, a), up(b), w, 0, False),
             "SumUpDown": lambda x, a, b: al.SumUpDown.apply(x, a, up(b), w, 0, True, True),
             "UpAdd": lambda x, a, b: al.UpAdd.apply(F.linear(x, w), al.Down.apply(x, a), up(b))}
    replay = {"SumUp": lambda x, a, b: kept_ops.KeptSum.apply(x, al.Down.apply(x, a), up(b), w, 0, True, zero),
              "SumUpDown": lambda x, a, b: kept_ops.KeptSumDown.apply(x, a, up(b), w, 0, True, True, zero)}
    return first | {f"{n}, replay": f for n, f in replay.items()} | {f"{n}, checkpoint": twice(first[n], replay[n]) for n in replay}


def lokr_ways(c, scale):
    w, zero, layer = c.w, torch.zeros(1, T, c.w.shape[0], dtype=bf), lambda w1, w2: c.module(w1, w2, scale=scale)
    base, s = lambda x: F.linear(x, w), {"scale": scale}
    ways = {"term": lambda x, a, b: base(x) + ak.forward_lokr(layer(a, b), x, True, **s),
            "term, scale= over the scale of the layer": lambda x, a, b: base(x) + ak.forward_lokr(c.module(a, b, scale=7.0), x, True, **s),
            "term, the caller multiplies": lambda x, a, b: base(x) + ak.scaled(ak.forward_lokr(layer(a, b), x, True, scale=1), scale),
            "with base": lambda x, a, b: ak.forward_lokr(layer(a, b), x, True, base(x), permute=True, **s)}
    replay = {"term": lambda x, a, b: kept_ops.KeptAdd.apply(base(x), kept_ops.replay_lokr(layer(a, b), x, zero, True, **s), zero)}
    if ak.adds(c.module(None, None)):
        ways["whole layer"] = lambda x, a, b: ak.forward_lokr(layer(a, b), x, True, weight=w, **s)
        replay["whole layer"] = lambda x, a, b: kept_ops.replay_lokr(layer(a, b), x, zero, True, weight=w, **s)
        ways["whole layer, checkpoint"] = twice(lambda x, a, b: ak.forward_lokr(layer(a, b), x, True, weight=w, drop_z=True, **s), replay["whole layer"])
    return ways | {f"{n}, replay": f for n, f in replay.items()}


def twice(first, again):
    """The first forward of a checkpoint and its replacement in the recomputation. Both have to save the same tensors in the same order."""
    def run(x, a, b):
        calls = iter((first, again))
        return checkpoint(lambda *v: next(calls)(*v), x, a, b, use_reentrant=False)
    return run


def wrong(case, name, way, scale):
    """The values that are off by more than TOLERANCE from fp64, not finite, or missing."""
    leaves = case.leaves()
    y = way(*leaves)
    y.backward(case.g)
    got = (y.detach(), *(v.grad for v in leaves))
    fine = lambda p, q: p is not None and ((p.double() - q).norm() / q.norm()).item() <= TOLERANCE  # False for NaN
    return {n for n, p, q in zip(("y", *case.names), got, case.truth(scale), strict=True) if not fine(p, q)} - ({"y"} if name.endswith("replay") else set())


def cases():
    yield "LoRA", LoRA(), lora_ways
    for s, r in ((96, 64), (64, 96)):  # w1 is mixed on the output side, on the input side
        for order in (None, "rows", "whole"):
            yield f"LoKr {s}->{r} permutation {order}", LoKr(s, r, order), lokr_ways


def faults():
    """What scaled() must not do, and the values each fault spoils."""
    right = lambda w, s: w * s
    return {"left out": (lambda w, s: w, "all"),
            "applied twice": (lambda w, s: w * s * s, "all"),
            "left out of the gradient of the weight": (lambda w, s: w + (right(w, s) - w).detach(), "weight"),
            "twice in the gradient of the weight": (lambda w, s: right(w, s) * s + (right(w, s) - right(w, s) * s).detach(), "weight")}


if __name__ == "__main__":
    n, bad = 0, []

    def check(name, ok, note=""):
        global n
        n += 1
        if not ok:
            bad.append(name)
            print("FAIL", name, note, flush=True)

    stand_in()
    for fused in (True, False):
        ak.lokr_sizes.plan = lambda w1, w2t, x, fused=fused: Plan(True, fused=fused)
        for scale in (0.5, 0.3, 2.0, 1.0):
            for title, case, ways in cases():
                for name, way in ways(case, scale).items():
                    off = wrong(case, name, way, scale)
                    check(f"{title}, {name}, scale {scale}, one backward program {fused}", not off, off)
    good = al.scaled
    for fault, (broken, spoils) in faults().items():
        al.scaled = ak.scaled = broken
        for title, case, ways in cases():
            weight = case.names[2 if isinstance(case, LoRA) else 1]
            for name, way in ways(case, 0.5).items():
                if "caller multiplies" in name:  # there scaled() is applied to the output, not to a weight
                    continue
                want = {weight} if spoils == "weight" else {*case.names, *(() if name.endswith("replay") else ("y",))}
                off = wrong(case, name, way, 0.5)
                check(f"notices a scale {fault}: {title}, {name}", off == want, f"noticed {off}, expected {want}")
    al.scaled = ak.scaled = good
    for title, case, _ in cases():  # the way a caller could still get it wrong
        if isinstance(case, LoKr):
            off = wrong(case, "outside", lambda x, a, b: F.linear(x, case.w) + 0.5 * ak.forward_lokr(case.module(a, b, scale=0.5), x, True, scale=0.5), 0.5)
            check(f"notices a caller that multiplies again: {title}", off == {"y", *case.names}, off)
    c = LoRA()
    whole = lambda x, a, b: F.linear(x, c.w) + F.linear(F.linear(x.to(f32), a), b).to(bf)
    check("notices a missing gradient", wrong(c, "missing", lambda x, a, b: whole(x, a, b.detach()), 1.0) == {"dB"})
    check("notices NaN", wrong(c, "NaN", lambda x, a, b: whole(x, a, b * float("nan")), 1.0) == {"y", *c.names})
    c = LoKr(96, 64)
    for name, call in (("forward_lokr", lambda **s: ak.forward_lokr(c.module(c.w1, c.w2, scale=0.5), c.x, True, **s)), ("replay_lokr", lambda **s: kept_ops.replay_lokr(c.module(c.w1, c.w2, scale=0.5), c.x, None, True, **s))):
        try:
            call()
            why = "no error"
        except ValueError as e:
            why = "" if "pass scale=" in str(e) and not isinstance(e, Unsupported) else repr(e)
        check(f"{name}: a layer scale that is neither passed nor waived is an error, not a guess", not why, why)
    for name, layer, given in (("no scale attribute", c.module(c.w1, c.w2), None), ("scale 1", c.module(c.w1, c.w2, scale=1.0), None), ("scale=1 given", c.module(c.w1, c.w2, scale=0.5), 1)):
        check(f"{name}: w1 goes to the kernel untouched", ak._args(layer, c.x, True, given)[1] is c.w1)
    check("scale 1: B goes to the kernel untouched", al.scaled(c.w1, 1) is c.w1 and al.scaled(c.w1, 32 / 32) is c.w1)
    print("checks", n, "failed", len(bad))
    sys.exit(bool(bad))
