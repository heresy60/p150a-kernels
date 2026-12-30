"""Is the norm and rotary kernel bit-identical to the stock steps, forward and backward? python card_norm_rotate.py [time]
"time" also prints the time of 30 calls each, alternating with the stock steps in tile order (retile, F.rms_norm, rotate)."""
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
sys.path[:0] = [R + "/python", R + "/benchmarks"]
import kohakutt
import torch
import torch.nn.functional as F

from p150a_kernels.autograd import norm as an
from p150a_kernels.autograd import retile, rotate
from p150a_kernels.config import Unsupported
from p150a_kernels.ops import norm as ops
from p150a_kernels.reference import norm as ref
from p150a_kernels.runtime import launch as core

dev, bf = kohakutt.device(0), torch.bfloat16
gen = torch.Generator().manual_seed(33)
bad, n = [], 0
rnd = lambda *s, k=1.0: (torch.randn(*s, generator=gen) * k).to(bf)
bits = lambda t: t.contiguous().view(torch.int16)


def check(name, got, want):
    """Bit comparison. Any nan equals any other nan."""
    global n
    n += 1
    a, b = got.detach().cpu(), want.detach().cpu()
    off = (bits(a) != bits(b)) & ~(a.isnan() & b.isnan())
    if off.any() or got.dtype != want.dtype or got.shape != want.shape:
        bad.append(name)
        i = off.flatten().nonzero()[:3, 0]
        print("DIFF", name, int(off.sum()), "of", off.numel(), a.flatten()[i].tolist(), b.flatten()[i].tolist(), flush=True)


def tables(rows):
    a = torch.rand(rows, 64, generator=gen) * 6.28
    return a.cos().to(dev), a.sin().to(dev)


def both(name, x, d, w, c, s, eps=1e-6):
    x, d, w = x.to(dev), d.to(dev), w.to(dev)
    check(f"{name} forward", ops.norm_rotate(x, w, c, s, eps), ref.norm_rotate(x, w, c, s, eps))
    check(f"{name} backward", ops.norm_rotate_bwd(d, x, w, c, s, eps), ref.norm_rotate_bwd(d, x, w, c, s, eps))


weight = lambda dtype=bf: (1 + 0.3 * torch.randn(128, generator=gen)).to(dtype)
# With at least as many tile rows of heads as cores, the stock norm keeps a row on one core and sums in the order of the kernel.
for rows, heads in ((1088, 24), (4160, 24), (1024, 12), (1120, 48), (4160, 2), (32, 128)):
    c, s = tables(rows)
    for dtype in (bf, torch.float32):  # the second time also with new values and new addresses
        both(f"{rows} {heads} {dtype}", rnd(1, rows, heads * 128, k=3), rnd(1, rows, heads * 128, k=1e-3), weight(dtype), c, s)
# One head: every core needs as many table rows as it has tile rows of x. The largest share that fits in L1 (74 at 110 cores), and one row more, which is refused
cores = core.grid_key()[0] * core.grid_key()[1]
empty = lambda *s, dtype: torch.empty(s, dtype=dtype, device="meta")
for share in range(1, 200):
    long = 32 * share * cores
    try:
        core.describe(ops.norm_rotate_bwd, *[empty(1, long, 128, dtype=bf)] * 2, empty(128, dtype=torch.float32), *[empty(long, 64, dtype=torch.float32)] * 2, card=core.card())
    except Unsupported:
        break
x, d, w, (c, s) = rnd(1, 32 * share * cores, 128, k=3), rnd(1, 32 * share * cores, 128, k=1e-3), weight(torch.float32), tables(32 * share * cores)
try:
    ops.norm_rotate_bwd(d.to(dev), x.to(dev), w.to(dev), c, s)
    check("too many table rows are refused", torch.ones(1, dtype=bf), torch.zeros(1, dtype=bf))
except Unsupported:
    n += 1
fits = 32 * (share - 1) * cores
both(f"{share - 1} table rows per core", x[:, :fits], d[:, :fits], w, c[:fits], s[:fits])
del x, d
c, s = tables(1024)
every = torch.arange(65536).to(torch.int32).sub(32768).to(torch.int16).view(bf)
# The squares stay in the range of fp32, and the results above 1e-30: below about 1e-34 the stock rotation can round the wrong way (the kernel gives the correctly rounded value there).
every = torch.where(every.isfinite() & (every.abs() < 1e12) & ((every.abs() > 1e-12) | (every == 0)), every, torch.ones((), dtype=bf))
E = every[torch.randperm(65536, generator=gen)].repeat(24).reshape(1, 1024, 1536)
small = rnd(1, 1024, 1536, k=3)
both("every value in x", E, small, weight(), c, s)
both("every value in the gradient", small, E, weight(), c, s)
for name, x in (("zero", torch.zeros(1, 1024, 1536, dtype=bf)), ("tiny", rnd(1, 1024, 1536, k=1e-12)), ("one value", F.one_hot(torch.randint(0, 1536, (1, 1024), generator=gen), 1536).to(bf) * 90)):
    both(name, x, small, weight(), c, s)
both("eps 1e-5", small, rnd(1, 1024, 1536), weight(), c, s, 1e-5)
wide = rnd(1, 1024, 3072).to(dev)  # a view that does not start at the first tile
w = weight().to(dev)
check("view", ops.norm_rotate(wide[..., 1536:], w, c, s), ref.norm_rotate(wide[..., 1536:].clone(), w, c, s, 1e-6))
x, d = rnd(1, 1024, 1536).to(dev), rnd(1, 1024, 1536).to(dev)
a = x.clone().requires_grad_()
y = an.NormRotate.apply(a, w, c, s)
y.backward(d)
check("autograd output", y, ref.norm_rotate(x, w, c, s, 1e-6))
check("autograd gradient", a.grad, ref.norm_rotate_bwd(d, x, w, c, s, 1e-6))

# Fewer rows than cores: the stock sum runs in another order, so compare the errors with fp64 instead.
c, s = tables(64)
x, d, w = rnd(1, 64, 384, k=3), rnd(1, 64, 384), weight()
args = [t.cpu().double() for t in (w, c, s)]
on = [t.to(dev) for t in (x, d, w)]
for name, got, stock, want in (("forward", ops.norm_rotate(on[0], on[2], c, s), ref.norm_rotate(on[0], on[2], c, s, 1e-6), ref.norm_rotate(x.double(), *args, 1e-6)),
                               ("backward", ops.norm_rotate_bwd(on[1], on[0], on[2], c, s), ref.norm_rotate_bwd(on[1], on[0], on[2], c, s, 1e-6), ref.norm_rotate_bwd(d.double(), x.double(), *args, 1e-6))):
    e, o = ((t.cpu().double() - want).norm().item() / want.norm().item() for t in (got, stock))
    n += 1
    print(f"few rows {name}: error against fp64 stock {o:.3e} kernel {e:.3e}")
    if not e <= o * 1.05:
        bad.append(f"few rows {name}")
if "time" in sys.argv[1:]:
    from abba import abba

    for rows, heads in ((1088, 24), (4160, 24), (4160, 48), (4160, 12)):
        c, s = tables(rows)
        order = lambda t: t.reshape(rows // 32, 1, 32, 128).expand(rows // 32, heads, 32, 128).reshape(-1, 128).clone(memory_format=torch.contiguous_format)
        cos, sin, back = order(torch.cat([c, c], -1)), order(torch.cat([-s, s], -1)), order(torch.cat([s, -s], -1))
        x, d, w = rnd(1, rows, heads * 128, k=3).to(dev), rnd(1, rows, heads * 128).to(dev), weight().to(dev)
        chain = lambda t: rotate.Rotate.apply(F.rms_norm(retile.Stack.apply(t, heads, bf).reshape(-1, 128), (128,), w, 1e-6), cos, sin, back, t.shape)
        a = x.clone().requires_grad_()
        y = chain(a)
        for name, stock, kernel in (("forward", lambda: chain(x), lambda: ops.norm_rotate(x, w, c, s)), ("backward", lambda: torch.autograd.grad(y, a, d, retain_graph=True)[0], lambda: ops.norm_rotate_bwd(d, x, w, c, s))):
            o = abba(stock, kernel, 30)
            print("time %s %d tokens, %d heads | %.3f±%.3f -> %.3f±%.3f ms (%+.1f%%)" % (name, rows, heads, o["a_med"], o["a_mad"], o["b_med"], o["b_mad"], -o["cut"]), flush=True)
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
