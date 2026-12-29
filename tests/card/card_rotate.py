"""rotate and its gradient against the stock operations. python card_rotate.py
Bits are compared as integers, so 0 and -0 differ."""
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

from p150a_kernels.autograd import retile
from p150a_kernels.autograd import rotate as R
from p150a_kernels.runtime import launch as core

dev, bf, fp = kohakutt.device(0), torch.bfloat16, torch.float32
gen = torch.Generator().manual_seed(37)
cores = core.grid_key()[0] * core.grid_key()[1]
bad, n = [], 0


def bits(t):
    t = t.cpu().contiguous()
    return t.view(torch.int16 if t.dtype == bf else torch.int32)


def check(name, got, want):
    global n
    n += 1
    if got.dtype != want.dtype or got.shape != want.shape or not torch.equal(bits(got), bits(want)):
        bad.append(name)
        print("DIFF", name, got.dtype, tuple(got.shape), want.dtype, tuple(want.shape), flush=True)


swap = lambda t: torch.cat([t[..., 64:], t[..., :64]], -1)
rnd = lambda *s: (torch.randn(*s, generator=gen) * 3).to(bf)
on = lambda *t: [v.to(dev) for v in t]


def table(rows):
    a = torch.rand(rows, 64, generator=gen) * 6.28
    return torch.cat([a.cos()] * 2, -1), torch.cat([-a.sin(), a.sin()], -1)


def stock(x, cos, sin):
    """The stock steps for x of shape (rows, 128)."""
    h = x.to(fp)
    return (h * cos + swap(h) * sin).to(bf)


# Group counts around the steps of the core count, and with a remainder on every core
for g in (1, 2, 3, 4, 5, 7, 8, 13, 48, 49, 96, 97, cores - 1, cores, cores + 1, 17 * cores + 3):
    x = rnd(32 * g, 128)
    x.view(-1)[:4] = torch.tensor([0.0, -0.0, 1.0, -1.0], dtype=bf)
    x, c, s = on(x, *table(32 * g))
    check(f"{g} groups", R.rotate(x, c, s, x.shape), stock(x, c, s))
for t, heads in ((64, 6), (1088, 12), (1088, 48), (1120, 40)):  # (t * heads, 128) in tile order <-> (1, t, heads * 128)
    rows, name = t * heads, f"{t} tokens, {heads} heads"
    x, c, s = on(rnd(rows, 128), *table(rows))
    want = stock(x, c, s).cpu()
    wide = retile.unstack(x.cpu().reshape(-1, heads * 32, 128), heads, (1, t, heads * 128), bf)
    check(name + ", rows to wide", R.rotate(x, c, s, (1, t, heads * 128)), retile.unstack(want.reshape(-1, heads * 32, 128), heads, (1, t, heads * 128), bf))
    check(name + ", wide to rows", R.rotate(wide.to(dev), c, s, (rows, 128)), want)
    seen = wide.view(t, heads, 128).contiguous().to(dev).view(1, t, heads * 128)  # contiguous from 0, but stored with other tiles
    check(name + ", seen from another shape", R.rotate(seen, c, s, (rows, 128)), want)
    one = torch.rand(1, 128, generator=gen).to(dev)
    check(name + ", expanded tables", R.rotate(x, one.expand(rows, 128), one.expand(rows, 128), (rows, 128)), stock(x, one, one))
    v, g, back = x.clone().requires_grad_(), rnd(1, t, heads * 128).to(dev), swap(s)
    R.Rotate.apply(v, c, s, back, (1, t, heads * 128)).backward(g)
    check(name + ", gradient", v.grad, stock(retile.stack(g.cpu(), heads, bf).reshape(-1, 128).to(dev), c, back))
big, (c, s) = rnd(1152, 128).to(dev), on(*table(1088))
check("front part", R.rotate(big[:1088], c, s, (1088, 128)), stock(big[:1088].clone(), c, s))
check("back part", R.rotate(big[64:], c, s, (1088, 128)), stock(big[64:].clone(), c, s))
check("back part of the tables", R.rotate(big[:1024], c[64:], s[64:], (1024, 128)), stock(big[:1024].clone(), c[64:].clone(), s[64:].clone()))
check("fp32 x takes the stock formula", R.rotate(big[:1088].to(fp), c, s, (1088, 128)), big[:1088].to(fp) * c + swap(big[:1088].to(fp)) * s)
for name, f in {"tables of another length": lambda: R.rotate(big, c, s, (1152, 128)), "tables that differ": lambda: R.rotate(big[:1088], c, s[64:], (1088, 128)), "bf16 sine": lambda: R.rotate(big[:1088], c, s.to(bf), (1088, 128)),
                "another size": lambda: R.rotate(big[:1088], c, s, (1024, 128))}.items():
    n += 1
    try:
        f()
        bad.append(name)
        print("not refused:", name)
    except ValueError:
        pass
back = dict(kohakutt.fallback_counts() or {})
if back:
    bad.append(f"fallbacks to the CPU {back}")
print("checks", n, "failed", len(bad), bad[:6])
sys.exit(bool(bad))
