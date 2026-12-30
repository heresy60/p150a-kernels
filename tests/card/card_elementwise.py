"""Are the element-wise kernels bit-identical to the stock version? python card_elementwise.py [ways]
Inputs of sigmoid and silu cover all 65,536 bf16 values, and formulas with a vector cover every pair of 128 x 128 mantissas. The fastest bit-identical way per formula is printed at the end."""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch
from torch.nn import functional as F

import p150a_kernels as pk
from p150a_kernels.autograd import elementwise as ae
from p150a_kernels.backends import registry
from p150a_kernels.ops import elementwise as ops
from p150a_kernels.runtime import stats

dev, bf = kohakutt.device(0), torch.bfloat16
gen = torch.Generator().manual_seed(23)
ways = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "0,1").split(",")]
bits = lambda t: t.cpu().contiguous().view(torch.int16)
fails, n = {}, 0  # (formula, way) -> differences
rnd = lambda *s, k=1.0: (torch.randn(*s, generator=gen) * k).to(bf)


def check(op, way, name, got, want):
    """Bit comparison. Any nan equals any other nan. Shows the first few differences."""
    global n
    n += 1
    fails.setdefault((op, way), [])
    a, b = got.cpu(), want.cpu()
    off = (bits(a) != bits(b)) & ~(a.isnan() & b.isnan())
    if off.any() or got.dtype != want.dtype or got.shape != want.shape:
        fails[op, way].append(name)
        i = off.flatten().nonzero()[:3, 0]
        if len(fails[op, way]) <= 2:
            print("DIFF", op, "way", way, name, int(off.sum()), "elements", a.flatten()[i].tolist(), b.flatten()[i].tolist(), flush=True)


every = torch.arange(65536).to(torch.int32).sub(32768).to(torch.int16).view(bf)  # all bit patterns of bf16
x = every.repeat(16).reshape(1, 4096, 256)  # 1024 tiles. 65,536 values meet 16 gradients
scales = torch.tensor([1, -1, 0.5, 3, 0, -0.0, 1e-3, -1e-3, 1e-20, 1e20, 1e-37, -1e-37, 7.0, -0.1, 255.0, 1e3], dtype=torch.float32).to(bf)
gs = scales.repeat_interleave(65536).reshape(x.shape)
vs = torch.cat([rnd(65536, k=k) for k in (1, 1, 1, 1, 1e-3, 1e-3, 1e3, 1e3, 1e-10, 1e10, 1, 1, 1, 1, 1, 1)]).reshape(x.shape)
X, G, V = x.to(dev), gs.to(dev), vs.to(dev)


def gate_bwd(g, y, z):
    """Backward of the sigmoid gate in the exact steps of the stock version."""
    k = torch.sigmoid(z)
    gk = g * k
    return gk, gk * y * (1 - k)


# formula -> (stock, dedicated). Inputs are (g, u, v): three tensors of one shape
SAME = {
    "silu_bwd": (lambda g, u, v: (torch.ops.aten.silu_backward(g, u),), lambda g, u, v, **k: (ops.silu_bwd(g, u, **k),)),
    "swiglu": (lambda g, u, v: (F.silu(u) * v,), lambda g, u, v, **k: (ops.swiglu(u, v, **k),)),
    "swiglu_bwd": (lambda g, u, v: (torch.ops.aten.silu_backward(g * v, u), g * F.silu(u)), lambda g, u, v, **k: ops.swiglu_bwd(g, u, v, **k)),
    "gate": (lambda g, u, v: (v * torch.sigmoid(u),), lambda g, u, v, **k: (ops.gate(v, u, **k),)),
    "gate_bwd": (lambda g, u, v: gate_bwd(g, v, u), lambda g, u, v, **k: ops.gate_bwd(g, v, u, **k)),
}
# formula -> (stock, dedicated). Inputs are (h, z, a, b): two of one shape and two (1, .., 1, C) vectors
ROW = {
    "gated_add": (lambda h, z, a, b: h + a * z, lambda h, z, a, b, **k: ops.gated_add(h, a, z, **k)),
    "modulate": (lambda h, z, a, b: a * z + b, lambda h, z, a, b, **k: ops.modulate(z, a, b, **k)),
}


def same_shape(name, g, u, v, needs=False):
    for op, (plain, fused) in SAME.items():
        want = plain(g, u, v)
        for w in ways:
            for i, (p, q) in enumerate(zip(fused(g, u, v, way=w), want, strict=True)):
                check(op, w, f"{name} output {i}", p, q)
            if needs and len(want) == 2:  # still the same when only one side is computed?
                for need in ((True, False), (False, True)):
                    for i, (p, q) in enumerate(zip(fused(g, u, v, way=w, need=need), want, strict=True)):
                        if p is not None:
                            check(op, w, f"{name} {need} output {i}", p, q)


def rows(name, h, z, a, b, only=None):
    for op, (plain, fused) in ROW.items() if only is None else [(only, ROW[only])]:
        want = plain(h, z, a, b)
        for w in ways[:1 if op == "gated_add" else 2]:
            check(op, w, name, fused(h, z, a, b, way=w), want)


same_shape("every x", G, X, V, needs=True)
# Formulas with a vector: the vector mantissa changes per column and the tensor mantissa per row, so every pair occurs. h is added at a size similar to the product, and half of the sums nearly cancel
T = C = 4096
mant = (1 + torch.arange(128) / 128).repeat(32)
sign = lambda k: torch.where(torch.rand(k, generator=gen) < 0.5, -1.0, 1.0)
vec = mant * 2.0 ** torch.randint(-9, 5, (C,), generator=gen) * sign(C)
z = (mant * 2.0 ** torch.randint(-9, 5, (T,), generator=gen) * sign(T))[:, None] * torch.where(torch.rand(T, C, generator=gen) < 0.5, -1.0, 1.0)
prod = z * vec
h = torch.where(torch.arange(T)[:, None] % 2 == 0, -prod * (1 + torch.randn(T, C, generator=gen) * 0.01), torch.randn(T, C, generator=gen) * prod.abs() * 2)
shift = torch.randn(C, generator=gen) * vec.abs()
rows("every pair of mantissas", h[None].to(bf).to(dev), z[None].to(bf).to(dev), vec[None, None].to(bf).to(dev), shift[None, None].to(bf).to(dev))
odd = torch.tensor([0.0, -0.0, 1e-38, -1e-38, 1e-40, 3e38, -3e38, 1.0]).to(bf)  # sign of zero, very small numbers, overflowing numbers
for k in (64, 1024):  # From 1024 tiles on the stock addition of b takes another path (Kohaku-TT). modulate follows only that one
    v = odd.repeat(k // 8)
    rows(f"special values {k}", v.expand(k, k)[None].contiguous().to(dev), odd[torch.arange(k) % 8][:, None].expand(k, k)[None].contiguous().to(dev), odd.repeat_interleave(8).repeat(k // 64)[None, None].to(dev), v[None, None].to(dev), None if k > 64 else "gated_add")
for s in [(32, 32), (1, 96, 64), (1, 1120, 16384), (3, 40, 100), (1, 4160, 16384)]:  # (3, 40, 100): the last two dimensions are not multiples of 32
    for k in range(2 if s[-2] < 4000 else 1):  # the second time with new values and new addresses
        same_shape(f"{s} {k}", rnd(*s, k=1e-3).to(dev), rnd(*s, k=3).to(dev), rnd(*s).to(dev))
for s in [(32, 32), (1, 96, 64), (2, 64, 6144), (1, 1120, 6144), (1, 4160, 6144)]:
    one = (*(1 for _ in s[:-1]), s[-1])
    for k in range(2):
        rows(f"{s} {k}", rnd(*s, k=2).to(dev), rnd(*s, k=3).to(dev), rnd(*one, k=0.5).to(dev), rnd(*one).to(dev), None if s[-1] == 6144 else "gated_add")
good = {op: [w for o, w in fails if o == op and not fails[o, w]] for op in (*SAME, *ROW)}
print("ways with the same bits as the stock version", good, flush=True)


def ms(f, k=6):
    f(), f()
    kohakutt.synchronize()
    t = time.perf_counter()
    for _ in range(k):
        f()
    kohakutt.synchronize()
    return (time.perf_counter() - t) * 1e3 / k


best = {}
for t in (1120, 4160):
    for op in good:
        c = 16384 if op in ("silu_bwd", "swiglu", "swiglu_bwd") else 6144
        args = [rnd(1, t, c, k=k).to(dev) for k in (1e-3, 3, 1)] if op in SAME else [rnd(1, t, c).to(dev), rnd(1, t, c).to(dev), rnd(1, 1, c).to(dev), rnd(1, 1, c).to(dev)]
        plain, fused = (SAME | ROW)[op]
        base = ms(lambda: plain(*args))
        now = {(w, b): ms(lambda: fused(*args, way=w, block=b)) for w in good[op] for b in ((8, 16) if t > 2000 else (8,))}
        if now:
            best[op, t] = min(now, key=now.get)
        print(f"time {op:10s} (1, {t}, {c}) stock {base:.3f} ms | (way, block) -> ms", {k: round(v, 3) for k, v in now.items()}, flush=True)
print("fastest way", {f"{op} {t}": v for (op, t), v in best.items()}, flush=True)
# gradient hookup: compared with the stock autograd
print("chosen way", {op: registry.backend().ELEMENTWISE_WAY[op] for op in good}, flush=True)
u, v, g = (rnd(1, 1120, 16384, k=k).to(dev) for k in (3, 1, 1e-3))
h, y, z2, g2 = (rnd(1, 1120, 6144, k=k).to(dev) for k in (2, 1, 3, 1e-3))
a, b = rnd(1, 1, 6144).to(dev), rnd(1, 1, 6144).to(dev)


class OldGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, z):
        s = torch.sigmoid(z)
        ctx.save_for_backward(y, s)
        return y * s

    @staticmethod
    def backward(ctx, g):
        y, s = ctx.saved_tensors
        gs = g * s
        return gs, gs * y * (1 - s)


for name, plain, others, args, grad in (
        ("swiglu", lambda p, q: F.silu(p) * q, (lambda p, q: ae.SwiGLU.apply(p, q), lambda p, q: ae.SwiGLU.apply(p, q, False), ae.SwiGLUForward.apply, lambda p, q: ae.SiLU.apply(p) * q), (u, v), g),
        ("gate", OldGate.apply, (ae.Gate.apply,), (y, z2), g2), ("gated_add", lambda h, g, z: h + g * z, (ae.GatedAdd.apply,), (h, a, y), g2), ("modulate", lambda a, n, b: a * n + b, (ae.Modulate.apply,), (a, y, b), g2)):
    res = []
    for f in (plain, *others):
        leaf = [t.clone().requires_grad_() for t in args]
        o = f(*leaf)
        o.backward(grad)
        res.append((o.detach(), *(t.grad for t in leaf)))
    for i, r in enumerate(res[1:]):
        for j, (p, q) in enumerate(zip(r, res[0], strict=True)):
            check("gradient hookup", name, f"{name} {i} {'output' if j == 0 else f'gradient of input {j - 1}'}", p, q)
refused = [("format", lambda: ops.swiglu(X.float(), V.float())), ("shape", lambda: ops.swiglu(X, V[:, :2048])), ("vector shape", lambda: ops.gated_add(h, h, h)), ("rows not a multiple of 32", lambda: ops.modulate(h[:, :1000], a, b)), ("small tensor", lambda: ops.modulate(h[:, :64], a, b))]
for name, f in refused:
    try:
        f()
        fails.setdefault(("refusal", name), []).append(name)
    except pk.Unsupported:
        n += 1
print("programs", [(p["plan"][:90], p["calls"]) for p in stats.stats()][:3], "fallbacks", dict(kohakutt.fallback_counts() or {}))
bad = [op for op, w in good.items() if not w] + [k for k, v in fails.items() if v and k[0] in ("gradient hookup", "refusal")]
print("checks", n, "failed", len(bad), bad, "| ways with differences", {f"{o} {w}": len(v) for (o, w), v in fails.items() if v}, flush=True)
sys.exit(bool(bad))
