"""Is the SiTU kernel bit-identical to the stock steps, forward and backward? python card_situ.py [time]
h and g each run through all 65,536 bf16 values. "time" also prints the time of 30 calls each, alternating with the stock steps."""
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
sys.path[:0] = [R + "/python", R + "/benchmarks"]
import kohakutt
import torch

from p150a_kernels.autograd import elementwise as ae
from p150a_kernels.ops import elementwise as ops
from p150a_kernels.reference import elementwise as ref
from p150a_kernels.runtime import launch as core

dev, bf = kohakutt.device(0), torch.bfloat16
gen = torch.Generator().manual_seed(26)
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


def both(name, h, g, d, *args):
    x, d = torch.cat([h, g], -1).to(dev), d.to(dev)
    check(f"{name} forward", ops.situ(x, *args), ref.situ(x, *args))
    check(f"{name} backward", ops.situ_bwd(d, x, *args), ref.situ_bwd(d, x, *args))


every = torch.arange(65536).to(torch.int32).sub(32768).to(torch.int16).view(bf)  # all bit patterns of bf16
shape = (1, 1024, 1024)  # 16 rounds of all values
E = every.repeat(16).reshape(shape)
special = torch.tensor([0.0, -0.0, 4, -4, 25, -25, 6.75, -6.75, -7, 1e-3, 1e-20, -1e-38, 1e-40, 1e30, -3e38, float("inf")]).to(bf).repeat_interleave(65536).reshape(shape)
scales = torch.tensor([1, -1, 1e-3, -1e-3, 0, -0.0, 1e-20, 1e20, 1e-37, -1e-37, 7, -0.1, 255, 1e3, 1e-10, 3e38]).to(bf).repeat_interleave(65536).reshape(shape)
both("every h, random g", E, rnd(*shape, k=4), rnd(*shape, k=1e-3))
both("random h, every g", rnd(*shape, k=20), E, rnd(*shape, k=1e-3))
both("every h, special g", E, special, rnd(*shape))
both("special h, every g", special, E, rnd(*shape))
both("every h, every g, special gradient", E, E.flip(-1), scales)
both("random h and g, every gradient", rnd(*shape, k=20), rnd(*shape, k=4), E)
for s in [(1, 32, 32), (32, 32), (3, 40, 64), (2, 3, 100, 96), (1, 1120, 8192), (1, 1000, 8192)]:  # rows need not be a multiple of 32
    for k in range(2):  # the second time with new values and new addresses
        both(f"{s} {k}", rnd(*s, k=20), rnd(*s, k=4), rnd(*s, k=1e-3))
cores = core.grid_key()[0] * core.grid_key()[1]
for c in (1, 2, 3, 5, 13, 97, cores - 1, cores, cores + 1, 4 * cores + 3):  # around the steps of the core count, in one row and in one column
    both(f"{c} tiles in a row", rnd(32, 32 * c, k=20), rnd(32, 32 * c, k=4), rnd(32, 32 * c))
    both(f"{c} rows of tiles", rnd(32 * c, 32, k=20), rnd(32 * c, 32, k=4), rnd(32 * c, 32))
for args in ((10.0, 4.0), (25.0, 3.0), (16.0, 1.0), (10.1, 3.3), (0.3, 0.7), (1e3, 1e-3)):  # powers of two, short and full mantissas, above and below 1
    both(f"parameters {args}", rnd(1, 512, 1024, k=20), rnd(1, 512, 1024, k=4), rnd(1, 512, 1024), *args)
    both(f"every h and g, parameters {args}", E, E.flip(-1), rnd(*shape), *args)
# a view that does not start at the first tile
wide = torch.cat([rnd(1, 64, 128, k=9), rnd(1, 64, 128, k=9)], -1).to(dev)
check("view", ops.situ(wide[..., 128:]), ref.situ(wide[..., 128:].clone()))
# gradient hookup against autograd through the stock steps
x, d = rnd(1, 1120, 16384, k=8).to(dev), rnd(1, 1120, 8192, k=1e-3).to(dev)
want = ref.situ(x), ref.situ_bwd(d, x)
for fwd, bwd, kept in ((1, 1, None), (1, 0, None), (0, 1, None), (0, 0, None), (1, 1, want[0])):
    a = x.clone().requires_grad_()
    y = ae.SiTU.apply(a, 25.0, 4.0, bool(fwd), bool(bwd), kept)
    y.backward(d)
    check(f"autograd {fwd} {bwd} {kept is None} output", y, want[0])
    check(f"autograd {fwd} {bwd} {kept is None} gradient", a.grad, want[1])
if "time" in sys.argv[1:]:
    from abba import abba

    for t in (1088, 4160):
        x, d = rnd(1, t, 16384, k=8).to(dev), rnd(1, t, 8192, k=1e-3).to(dev)
        for name, stock, kernel in (("forward", lambda: ref.situ(x), lambda: ops.situ(x)), ("backward", lambda: ref.situ_bwd(d, x), lambda: ops.situ_bwd(d, x))):
            o = abba(stock, kernel, 30)
            print("time %s %d tokens, width 8192 | %.3f±%.3f -> %.3f±%.3f ms (%+.1f%%)" % (name, t, o["a_med"], o["a_mad"], o["b_med"], o["b_mad"], -o["cut"]), flush=True)
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
