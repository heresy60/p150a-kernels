"""gated_add way 1: does the card give the bits of a CPU, and does the drift of the stock sum disappear? python card_residual_rounding.py
Every pair of 128 x 128 mantissas, exponent differences from 0 to 20 with both signs, special values, and a chain of 80 residuals."""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

from p150a_kernels.ops import elementwise as ops

dev, bf = kohakutt.device(0), torch.bfloat16
gen = torch.Generator().manual_seed(5)
failed = n = 0
TINY = 2.0 ** -126


def check(name, ok, detail=""):
    global failed, n
    n += 1
    failed += not ok
    print("ok  " if ok else "FAIL", name, detail, flush=True)


def cpu(h, g, z):
    return h + g * z  # bf16 on the CPU: each step rounds to nearest even


def differ(a, b):
    """Elements with other bits. +0 and -0 are equal, and so are two nan."""
    a, b = a.cpu(), b.cpu()
    return int(((a != b) & ~(a.isnan() & b.isnan())).sum())


up = lambda *t: [v.to(bf).to(dev) for v in t]
mant = 1 + torch.arange(128) / 128
rows, cols = mant.repeat(8)[:, None], mant.repeat(8)[None]  # 1024 x 1024: every pair 64 times
sign = lambda *s: torch.where(torch.rand(*s, generator=gen) < 0.5, -1.0, 1.0)
old = new = 0
one = torch.ones(1, 1, 1024)
for d in range(-20, 21):  # h + 1 * z with an exponent difference of d
    h, z = (rows * sign(1024, 1024))[None], (cols * 2.0 ** d * sign(1024, 1024))[None]
    want = cpu(h.to(bf), one.to(bf), z.to(bf))
    old += differ(ops.gated_add(*up(h, one, z)), want)
    new += differ(ops.gated_add(*up(h, one, z), way=1), want)
check("sum of every pair of mantissas, 41 exponent differences", new == 0, f"{new} of {41 << 20} elements differ from the CPU (way 0: {old})")
for name, s in (("one tile", (32, 32)), ("batch", (2, 64, 6144)), ("rows not a multiple of 32", (3, 40, 100)), ("512 x 512 photo", (1, 1088, 3072)), ("1024 x 1024 photo", (1, 4160, 3072))):
    h, z, g = torch.randn(*s, generator=gen) * 4, torch.randn(*s, generator=gen), torch.randn(*(1 for _ in s[:-1]), s[-1], generator=gen)
    want = cpu(*(t.to(bf) for t in (h, g, z)))
    got = [ops.gated_add(*up(h, g, z), way=1, block=b) for b in (0, 3)]
    check(f"{name} {s}", all(differ(t, want) == 0 for t in got), str([differ(t, want) for t in got]))
odd = torch.tensor([0.0, -0.0, 1.0, -1.0, 3e38, -3e38, float("inf"), -float("inf"), float("nan"), 1e-30, -1e-30, 255.0, 1e20, -1e20, 7e-3, 2.0])
h, z = odd.repeat(16)[:, None].expand(256, 512)[None], odd.repeat_interleave(2).repeat(16)[None, None].expand(1, 256, 512)
g = torch.tensor([1.0, -0.5, 0.0, 1e10]).repeat_interleave(128)[None, None]
want = cpu(*(t.to(bf) for t in (h.contiguous(), g, z.contiguous())))
got = ops.gated_add(*up(h.contiguous(), g, z.contiguous()), way=1).cpu()
off = (got != want) & ~(got.isnan() & want.isnan())
check("finite special values", not (off & want.isfinite()).any(), f"{int((off & want.isfinite()).sum())} differ; where the CPU gives inf or nan {int((off & ~want.isfinite()).sum())} of {int((~want.isfinite()).sum())} differ, way 0: {int(((lambda o: (o != want) & ~(o.isnan() & want.isnan()))(ops.gated_add(*up(h.contiguous(), g, z.contiguous())).cpu()) & ~want.isfinite()).sum())}")
# 80 residuals of random sign on a large base, as in a model with 40 blocks. The exact sum is kept in fp64
g = torch.ones(1, 1, 3072)
base = torch.randn(1, 256, 3072, generator=gen) * 4
steps = [torch.randn(1, 256, 3072, generator=gen) * 0.2 for _ in range(80)]
exact = base.to(bf).double() + sum(s.to(bf).double() for s in steps)
drift = {}
for w in (0, 1):
    x, G = up(base, g)
    for s in steps:
        x = ops.gated_add(x, G, *up(s), way=w)
    e = x.cpu().double() - exact
    drift[w] = 100 * float((e * exact).sum() / exact.square().sum())
check("drift of a chain of 80 residuals", abs(drift[1]) < abs(drift[0]) / 5, f"size {drift[0]:+.3f}% with way 0, {drift[1]:+.3f}% with way 1")


def ms(f, k=20):
    f(), f(), kohakutt.synchronize()
    t = time.perf_counter()
    for _ in range(k):
        f()
    kohakutt.synchronize()
    return (time.perf_counter() - t) * 1e3 / k


for t in (1088, 4160):
    h, g, z = up(torch.randn(1, t, 3072), torch.randn(1, 1, 3072), torch.randn(1, t, 3072))
    laps = {k: [] for k in ((0, 0), (1, 0), (1, 6), (1, 12))}
    for lap in range(7):
        for k in (list(laps) if lap % 2 else list(laps)[::-1]):
            laps[k].append(ms(lambda: ops.gated_add(h, g, z, way=k[0], block=k[1])))
    print(f"time (1, {t}, 3072), (way, block) -> median (lowest, highest) ms", {k: f"{sorted(v)[3]:.3f} ({min(v):.3f}, {max(v):.3f})" for k, v in laps.items()}, flush=True)
print("checks", n, "failed", failed, flush=True)
sys.exit(bool(failed))
