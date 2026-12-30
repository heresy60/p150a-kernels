"""retile and what is built on it (stack, unstack, their gradients), and addcast, against the stock operations. python card_tiles.py
Bits are compared as integers, so 0 and -0 differ and equal nan patterns are equal."""
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

from p150a_kernels import Unsupported
from p150a_kernels.autograd import addcast as A
from p150a_kernels.autograd import retile as R
from p150a_kernels.runtime import launch as core

dev, bf, fp = kohakutt.device(0), torch.bfloat16, torch.float32
gen = torch.Generator().manual_seed(29)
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
        print("DIFF", name, got.dtype, tuple(got.shape), want.dtype, tuple(want.shape), int((bits(got) != bits(want)).sum()) if got.shape == want.shape and got.dtype == want.dtype else "", flush=True)


def stock(x, dtype):
    """The stock conversion. bf16 -> bf16 also goes through the registers, as in the kernel: only nan, -0 and values below 3e-36 change."""
    return x if x.dtype == dtype == fp else x.to(fp).to(dtype)


def stacked(x, m):
    """Stacks the m slices of the last axis of [1, T, W] on the CPU."""
    return torch.cat(x.cpu().reshape(x.shape[1] // 32, 32, x.shape[2]).chunk(m, -1), -2)


every = torch.arange(65536).sub(32768).to(torch.int16).view(bf)  # all bit patterns of bf16
edges = torch.tensor([0, 1 << 31, 1, 0x007FFFFF, 0x00800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x7F7FFFFF, 0x3F808000, 0x3F818000, 0x3F808001, 0xBF808000, 0x7F7F8000, 0x00808000]).to(torch.int32)


def values(dtype, count):
    """count tiles: for bf16 all of its values over and over, for fp32 the edges and then random bits."""
    if dtype == bf:
        return every.repeat(count * 1024 // 65536 + 1)[: count * 1024].clone()
    x = torch.randint(-(1 << 31), 1 << 31, (count * 1024,), generator=gen).to(torch.int32)
    x[:16] = edges
    return x.view(fp)


# Tile counts around one batch, around the steps of the core count, and with a remainder on every core
counts = [1, 2, 3, 4, 5, 7, 8, 9, 20, 4 * 96 - 1, 4 * 96, 4 * 96 + 4, 4 * cores - 1, 4 * cores, 4 * cores + 1, 17 * cores + 3]
for a in (bf, fp):
    for b in (bf, fp):
        for c in counts:
            x = values(a, c).reshape(1, 32, 32 * c).to(dev)
            got, want = R.retile(x, [c, 32, 32], b), stock(x, b)
            check(f"{a} -> {b}, {c} tiles", got, stacked(want, c).reshape(c, 32, 32))
            check(f"{a} -> {b}, {c} tiles, back", R.retile(got, [1, 32, 32 * c], b), stock(want, b))
for tokens, width, m in ((1088, 6144, 8), (4160, 6144, 8), (1088, 16384, 8), (1120, 5120, 40)):  # as in training
    c = tokens * width // 1024
    x, h = values(bf, c).reshape(1, tokens, width).to(dev), values(fp, c).reshape(tokens // 32, m * 32, width // m).to(dev)
    up, down = R.stack(x, m, fp), R.unstack(h, m, (1, tokens, width), bf)
    check(f"stack {tokens} x {width} in {m}", up, stacked(x.to(fp), m))
    check(f"unstack {tokens} x {width} in {m}", down, torch.cat(h.to(bf).cpu().chunk(m, -2), -1).reshape(1, tokens, width))

# The same programs again with other addresses and sizes in between, and the results read only at the end
xs = [torch.randn(1, t, 2048, generator=gen).to(bf) for t in (512, 480, 512, 32, 480, 1024, 512, 32)]
on = [x.to(dev) for x in xs]
outs = [(x, R.stack(y, 4, fp)) for _ in range(3) for x, y in zip(xs, on)]
for i, (x, y) in enumerate(outs):
    check(f"sizes and addresses in turns {i}", y, stacked(x.to(fp), 4))

x, host = on[0], xs[0]
for name, view in {"front part": lambda t: t[:, :448], "back part": lambda t: t[:, 64:], "transposed": lambda t: t.transpose(1, 2), "expanded": lambda t: t[:, :32].expand(4, 32, 2048).reshape(1, 128, 2048)}.items():
    check(name, R.stack(view(x), 2, fp), stacked(view(host).to(fp), 2))
# Gradients: an fp32 gradient comes back in the bf16 of the input, rounded like the stock conversion of the card (which differs from the CPU when a value is exactly in the middle)
g = torch.randn(1, 512, 2048, generator=gen).to(dev)
t = x.clone().requires_grad_()
R.Stack.apply(t, 8, fp).backward(g.view(16, 256, 256))
check("gradient of Stack", t.grad, torch.cat(g.view(16, 256, 256).to(bf).cpu().chunk(8, -2), -1).reshape(1, 512, 2048))
t = x.clone().view(16, 256, 256).requires_grad_()
R.Unstack.apply(t, 8, (1, 512, 2048), fp).backward(g)
check("gradient of Unstack", t.grad, stacked(g.to(bf), 8))

for name, f in {"another tile count": lambda: R.retile(x, [1, 512, 1024], fp), "not a multiple of 32": lambda: R.retile(x, [1, 65536, 16], fp), "format": lambda: R.retile(x, [1, 1024, 1024], torch.int32),
                "one dimension": lambda: R.retile(x.reshape(-1), [1024, 32, 32], fp), "empty": lambda: R.retile(x[:, :0], [0, 32, 2048], fp)}.items():
    n += 1
    try:
        f()
        bad.append(name)
        print("not refused:", name)
    except Unsupported:
        pass
# addcast: the sum in fp32, rounded to bf16 once
def added(name, y, d):
    check("addcast " + name, A.add(y, d), (y.to(fp) + d).to(bf))


for c in counts:
    y = values(bf, c)
    near = y.float() * torch.randn(len(y), generator=gen) * 2.0 ** torch.randint(-12, 2, (len(y),), generator=gen)  # of a similar size as y, so that the rounding matters
    for name, d in (("all bits", values(fp, c)), ("similar sizes", near)):
        added(f"{c} tiles, {name}", y.reshape(1, 32, 32 * c).to(dev), d.reshape(1, 32, 32 * c).to(dev))
z, e, one = torch.randn(1, 1152, 2048, generator=gen).to(bf).to(dev), torch.randn(1, 1088, 2048, generator=gen).to(dev), torch.randn(1, 1, 2048, generator=gen).to(bf).to(dev)
for name, y, d in (("front part", z[:, :1088], e), ("back part", z[:, 64:], e), ("back part of d", z[:, :1024], e[:, 64:]), ("transposed", z[:, :1088].transpose(1, 2), e.transpose(1, 2)), ("expanded", one.expand(1, 1088, 2048), e), ("two dimensions", z[0, :1088], e[0])):
    added(name, y, d)
for name, y, d in (("not whole tiles", z[:, :1080], e[:, :1080]), ("bf16 d", z, z), ("empty", z[:, :0], e[:, :0])):  # not for the kernel: stock operations, but also rounded once
    check("addcast " + name, A.add(y, d), (y.to(fp) + d).to(bf) if d.dtype == fp else y + d)
    try:
        core.call("add_cast", y, d)
        bad.append("not refused: " + name)
    except core.Unsupported:
        pass
y, d, g = z[:, :1088].clone().requires_grad_(), e.clone().requires_grad_(), torch.randn(1, 1088, 2048, generator=gen).to(bf).to(dev)
A.AddCast.apply(y, d).backward(g)
check("gradient of AddCast for y", y.grad, g)
check("gradient of AddCast for d", d.grad, g.to(fp))
back = dict(kohakutt.fallback_counts() or {})
if back:
    bad.append(f"fallbacks to the CPU {back}")
print("checks", n, "failed", len(bad), bad[:6])
sys.exit(bool(bad))
