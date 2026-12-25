"""LoKr with a base output: is base + LoKr(x) from one program bit-identical to adding separately? FACTOR=16 python card_lokr_add.py [tokens] (default factor 8)"""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

import p150a_kernels as pk
from p150a_kernels.autograd.lokr import LoKrTile
from p150a_kernels.autograd import lokr_sizes
from p150a_kernels.ops.lokr import mix, mm_mix
from p150a_kernels.runtime import stats

dev, bf, f32 = kohakutt.device(0), torch.bfloat16, torch.float32
g = torch.Generator().manual_seed(21)
bad, n = [], 0
F = int(os.environ.get("FACTOR", 8))
W = 6144 // F  # model width / factor
rnd = lambda *s, k=1.0, dt=f32: (torch.randn(*s, generator=g) * k).to(dt)


def check(name, good, note=""):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, note, flush=True)


def ms(f, k=8):
    f(), f()
    kohakutt.synchronize()
    t = time.perf_counter()
    for _ in range(k):
        f()
    kohakutt.synchronize()
    return (time.perf_counter() - t) * 1e3 / k


for T in [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "32,1120,4160").split(",")]:
    for s, r in ((W, W), (16384 // F, W), (W, W // 4), (W, 16384 // F)):
        first = s < r
        w1, w2 = rnd(F, F, k=0.3).to(dev), rnd(r, s, k=0.02).to(dev)
        for stored in ("rs", "sr"):  # weight stored as [R, S] and stored transposed
            w2t = w2.t() if stored == "rs" else w2.t().contiguous()
            x, base = rnd(1, T, F * s, dt=bf).to(dev), rnd(1, T, F * r, dt=bf).to(dev)
            kb = lokr_sizes.plan(w1, w2t, x).kb
            z = mix(x, w1) if first else None
            run = (lambda b, save=False: mm_mix(z, w2t, q=F, out_shape=base.shape, kb=kb, addend=b)) if first else (lambda b, save=False: mm_mix(x, w2t, w1, q=F, out_shape=base.shape, kb=kb, save_z=save, addend=b))
            want, before = base + run(None), base.cpu()
            stats.reset_stats()
            got = run(base)
            programs = stats.stats()
            check(f"{T} S{s} R{r} {stored}", torch.equal(got.cpu(), want.cpu()) and got.dtype == bf and tuple(got.shape) == tuple(base.shape), programs)
            check(f"{T} S{s} R{r} {stored} one program", len(programs) == 1 and programs[0]["calls"] == 1 and " add" in programs[0]["plan"], programs)
            check(f"{T} S{s} R{r} {stored} base output unchanged", torch.equal(base.cpu(), before))
            if not first:
                (y1, z1), (_, z0) = run(base, True), run(None, True)
                check(f"{T} S{s} R{r} {stored} Z saved", torch.equal(y1.cpu(), want.cpu()) and torch.equal(z1.cpu(), z0.cpu()))
        for i, k in enumerate((1.0, 1e-3, 300.0)):  # new addresses, new values, different magnitudes
            b = rnd(1, T, F * r, k=k, dt=bf).to(dev)
            check(f"{T} S{s} R{r} new values {i}", torch.equal(run(b).cpu(), (b + run(None)).cpu()))
        d = run(None)
        check(f"{T} S{s} R{r} cancellation", torch.equal(run(-d).cpu(), (-d + d).cpu()))
        # Gradients: the base side must be the incoming gradient unchanged, the adapter side must match the run that adds separately
        ups = [torch.eye(F).repeat_interleave(32, 0).to(dev)] * 2 + [torch.eye(32).repeat(F, F).to(dev)]
        G = rnd(1, T, F * r, dt=bf).to(dev)
        grads = []
        for fused in (False, True):
            leaf = [t.detach().clone().requires_grad_() for t in (x, w1, w2, base)]
            args = (leaf[0], leaf[1], leaf[2].t(), first, *ups, True)
            y = LoKrTile.apply(*args, leaf[3]) if fused else leaf[3] + LoKrTile.apply(*args, None)
            y.backward(G)
            grads.append([y.detach().cpu(), *(t.grad.cpu() for t in leaf)])
        check(f"{T} S{s} R{r} gradients", all(torch.equal(a, b) for a, b in zip(*grads)) and torch.equal(grads[1][4], G.cpu()), [torch.equal(a, b) for a, b in zip(*grads)])
        t0, t1, t2 = ms(lambda: base + run(None)), ms(lambda: run(base)), ms(lambda: run(None))
        print(f"ADD {T} S{s} R{r}: separate {t0:.3f} -> combined {t1:.3f} ms (adapter only {t2:.3f}) | {programs[0]['plan'] if programs else ''}", flush=True)
x, w1, w2t, base = rnd(1, 64, 6144, dt=bf).to(dev), rnd(F, F).to(dev), rnd(W, W).to(dev), rnd(1, 64, 6144, dt=bf).to(dev)
kb = lokr_sizes.plan(w1, w2t.contiguous(), x).kb
for name, b in (("shape", base[:, :32]), ("format", base.float()), ("width", rnd(1, 64, 1536, dt=bf).to(dev))):
    try:
        mm_mix(x, w2t, w1, q=F, out_shape=(1, 64, 6144), kb=kb, addend=b)
        check(f"refuses {name}", False)
    except pk.Unsupported:
        check(f"refuses {name}", True)
view = rnd(1, 128, 6144, dt=bf).to(dev)[:, 64:]  # a sliced view is copied before reading
check("sliced base output", torch.equal(mm_mix(x, w2t, w1, q=F, out_shape=(1, 64, 6144), kb=kb, addend=view).cpu(), (view + mm_mix(x, w2t, w1, q=F, out_shape=(1, 64, 6144), kb=kb)).cpu()))
print("checks", n, "failed", len(bad), bad[:6], "fallbacks", dict(kohakutt.fallback_counts() or {}), flush=True)
sys.exit(bool(bad))
