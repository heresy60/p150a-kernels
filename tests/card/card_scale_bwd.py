"""23e scale_bwd against the stock backward of h + a * z and a * z + b: bits and time. python card_scale_bwd.py [steps]"""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

import p150a_kernels as pk
from p150a_kernels.ops import elementwise as ops

dev, bf, gen = kohakutt.device(0), torch.bfloat16, torch.Generator().manual_seed(31)
steps = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "0").split(",")]
rnd = lambda *s, k=1.0: torch.randn(*s, generator=gen) * k
uneven = lambda *s, w=12: torch.ldexp(rnd(*s), torch.randint(-w, w + 1, s, generator=gen))
bad, n = [], 0
torch.set_grad_enabled(False)


def stock(d, z, a):
    return d * a, (d * z).sum_to_size(a.shape), d.sum_to_size(a.shape)


def check(name, d, z, a):
    global n
    d, z, a = (v.to(bf).to(dev) for v in (d, z, a))
    want = [v.cpu() for v in stock(d, z, a)]
    for step in steps:
        for shift in (False, True):
            for part, p, q in zip(("d * a", "sum d * z", "sum d"), (v.cpu() for v in ops.scale_bwd(d, z, a, shift, step=step)), want):
                n += 1
                off = (p.view(torch.int16) != q.view(torch.int16)) & ~(p.isnan() & q.isnan())
                if off.any() or p.shape != q.shape or p.dtype != q.dtype:
                    bad.append((name, step, shift, part))
                    i = off.flatten().nonzero()[:3, 0]
                    print("DIFF", name, "step", step, "shift", shift, part, f"{off.double().mean().item():.2%}", p.flatten()[i].tolist(), q.flatten()[i].tolist(), flush=True)


for t, c in ((4160, 6144), (1088, 6144), (1024, 6144), (4096, 6144), (4160, 4608), (4160, 3584), (4128, 4096), (512, 6144), (96, 6144)):
    check(f"{t}x{c}", rnd(1, t, c, k=1e-3), rnd(1, t, c, k=3), rnd(1, 1, c, k=0.5))
    check(f"{t}x{c} uneven", uneven(1, t, c), uneven(1, t, c), uneven(1, 1, c))
odd = torch.tensor([0.0, -0.0, 1e-38, -1e-38, 1e-40, 3e38, -3e38, 1.0, 2.0**-60, -(2.0**70), 1e-3, -7.5])  # signs of zero, tiny numbers, products that overflow
pick = lambda *s: odd[torch.randint(0, len(odd), s, generator=gen)]
for k in range(2):
    check(f"special values {k}", pick(1, 1088, 6144), pick(1, 1088, 6144), pick(1, 1, 6144))
zero = rnd(1, 1088, 6144)
zero[:, 64:900] = 0
check("rows of zeros", zero, rnd(1, 1088, 6144), rnd(1, 1, 6144))


def ms(f, k=8):
    f(), f()
    best = 9e9
    for _ in range(3):
        kohakutt.synchronize()
        t = time.perf_counter()
        for _ in range(k):
            f()
        kohakutt.synchronize()
        best = min(best, (time.perf_counter() - t) * 1e3 / k)
    return best


for t in (1088, 4160):
    d, z, a = rnd(1, t, 6144, k=1e-3).to(bf).to(dev), rnd(1, t, 6144).to(bf).to(dev), rnd(1, 1, 6144).to(bf).to(dev)
    for shift in (False, True):
        old = ms(lambda: stock(d, z, a) if shift else (d * a, (d * z).sum_to_size(a.shape)))
        print(f"time (1, {t}, 6144) shift {shift} stock {old:.3f} ms | step -> ms", {s: round(ms(lambda: ops.scale_bwd(d, z, a, shift, step=s)), 3) for s in (steps if len(steps) > 1 else (0,))}, flush=True)

x = lambda *s: torch.zeros(*s, dtype=bf).to(dev)
for name, args in (("few columns", (x(1, 4160, 1536), x(1, 4160, 1536), x(1, 1, 1536))), ("format", (x(1, 1088, 6144).float(), x(1, 1088, 6144), x(1, 1, 6144))), ("rows", (x(1, 1000, 6144), x(1, 1000, 6144), x(1, 1, 6144))),
                   ("vector", (x(1, 1088, 6144), x(1, 1088, 6144), x(1, 1088, 6144))), ("small", (x(1, 32, 6144), x(1, 32, 6144), x(1, 1, 6144)))):
    n += 1
    try:
        ops.scale_bwd(*args)
        bad.append(("not refused", name))
    except pk.Unsupported:
        pass
print("checks", n, "failed", len(bad), bad[:12], flush=True)
sys.exit(bool(bad))
