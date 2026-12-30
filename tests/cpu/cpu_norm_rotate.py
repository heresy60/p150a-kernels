"""Norm and rotary embedding of a query or key without a card: the reference against autograd in fp64, the table form, how many table rows a core needs, the refusals. python cpu_norm_rotate.py"""
import os
import sys

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), p) for p in ("../../python", "../card")]
import norm_rotate_dsl as tile
import torch
import torch.nn.functional as F

from p150a_kernels.autograd import norm as an
from p150a_kernels.config import Unsupported
from p150a_kernels.ops import norm as ops
from p150a_kernels.reference import norm as ref
from p150a_kernels.runtime import launch as core

g = torch.Generator().manual_seed(33)
bad, n = [], 0


def check(name, good, note=""):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, note)


def tables(rows, dtype=torch.float32):
    a = torch.rand(rows, 64, generator=g, dtype=torch.float64) * 6.28
    return a.cos().to(dtype), a.sin().to(dtype)


def plain(x, w, c, s, eps):
    """Written out from the definition, one head at a time."""
    out = []
    for h in x[0].split(128, -1):
        y = h / (h.square().mean(-1, keepdim=True) + eps).sqrt() * w
        a, b = y[:, :64], y[:, 64:]
        out.append(torch.cat([a * c - b * s, b * c + a * s], -1))
    return torch.cat(out, -1)[None]


for rows, heads in ((32, 1), (64, 3), (96, 12)):
    c, s = tables(rows, torch.float64)
    x, d = (torch.randn(1, rows, heads * 128, generator=g, dtype=torch.float64) for _ in "xd")
    w = 1 + 0.3 * torch.randn(128, generator=g, dtype=torch.float64)
    a = x.clone().requires_grad_()
    y = plain(a, w, c, s, 1e-6)
    y.backward(d)
    check(f"{rows} {heads} forward", torch.allclose(ref.norm_rotate(x, w, c, s, 1e-6), y.detach(), rtol=1e-12, atol=1e-13))
    check(f"{rows} {heads} backward", torch.allclose(ref.norm_rotate_bwd(d, x, w, c, s, 1e-6), a.grad, rtol=1e-10, atol=1e-13))

c, s = tables(64)
got = ops.half_tables(torch.cat([c, c], -1)[None, None], torch.cat([-s, s], -1)[None, None])
check("half tables", torch.equal(got[0], c) and torch.equal(got[1], s) and all(t.is_contiguous() and t.storage_offset() == 0 for t in got))
for name, cos, sin in (("interleaved", torch.cat([c, s], -1), torch.cat([-s, s], -1)), ("sign", torch.cat([c, c], -1), torch.cat([s, s], -1))):
    try:
        ops.half_tables(cos, sin)
        check(f"{name} tables: not refused", False)
    except Unsupported:
        check(name, True)

meta = lambda *s, dt=torch.bfloat16: torch.empty(s, dtype=dt, device="meta")
# The split gives the first cores one group more. No core may need a table row outside what it reads.
for grid in ((1, 1), (7, 1), (11, 10), (12, 10)):
    cores = grid[0] * grid[1]
    for lines in (1, 2, 34, 65, 130):
        for heads in (1, 2, 12, 24, 48):
            groups = lines * heads
            used, room = min(cores, groups), tile.table_rows(groups, heads, cores)
            base, extra = divmod(groups, used)
            spans = [((i * base + min(i, extra) + base + (i < extra) - 1) // heads) - ((i * base + min(i, extra)) // heads) + 1 for i in range(used)]
            check(f"rows {cores} {lines} {heads}", max(spans) <= room <= lines, (max(spans), room))
            text = core.describe(ops.norm_rotate, meta(1, 32 * lines, 128 * heads), meta(128), *(meta(32 * lines, 64, dt=torch.float32) for _ in "cs"), card=("blackhole", *grid, 8 * 1343488))[0].text.split()
            check(f"rows of the C++ plan {cores} {lines} {heads}", int(text[text.index("rows") + 1]) == room, text)

mw, mc, card = meta(128), meta(64, 64, dt=torch.float32), ("blackhole", 11, 10, 1343488)
ok = lambda x=None, w_=mw, c_=mc, s_=mc: ops.norm_rotate(meta(1, 64, 256) if x is None else x, w_, c_, s_)
check("the size that is changed below is taken", len(core.describe(ok, card=card)) == 1)
for name, why, f in (("format", "bf16", lambda: ok(meta(1, 64, 256, dt=torch.float32))), ("width", "128", lambda: ok(meta(1, 64, 96))), ("rows", "32", lambda: ok(meta(1, 60, 256))), ("two sequences", "", lambda: ok(meta(2, 64, 256))),
                     ("weight size", "128", lambda: ok(w_=meta(64))), ("trained weight", "frozen", lambda: ok(w_=meta(128).requires_grad_())), ("table rows", "", lambda: ok(c_=mc[:32], s_=mc[:32])),
                     ("table format", "fp32", lambda: ok(c_=mc.double(), s_=mc.double())), ("gradient shape", "", lambda: ops.norm_rotate_bwd(meta(1, 64, 128), meta(1, 64, 256), mw, mc, mc))):
    try:
        core.describe(f, card=card)
        check(f"{name}: not refused", False)
    except Unsupported as e:
        check(name, why in str(e), e)

b16 = lambda *t: torch.randn(*t, generator=g).to(torch.bfloat16)
w = b16(128)
saved = ops.norm_rotate, ops.norm_rotate_bwd
try:  # gradient hookup, with the reference in place of the device kernels
    ops.norm_rotate, ops.norm_rotate_bwd = ref.norm_rotate, ref.norm_rotate_bwd
    x, d = b16(1, 64, 256), b16(1, 64, 256)
    a = x.clone().requires_grad_()
    y = an.NormRotate.apply(a, w, c, s, 1e-6)
    y.backward(d)
    check("autograd output", torch.equal(y, ref.norm_rotate(x, w, c, s, 1e-6)))
    check("autograd gradient", torch.equal(a.grad, ref.norm_rotate_bwd(d, x, w, c, s, 1e-6)))
    free = w.clone().requires_grad_()
    try:
        an.NormRotate.apply(a, free, c, s, 1e-6)
        check("a weight that is trained: not refused", False)
    except Unsupported:
        check("a weight that is trained", True)
    with torch.no_grad():
        check("the same weight without gradients", torch.equal(an.NormRotate.apply(x, free, c, s, 1e-6), y))
finally:
    ops.norm_rotate, ops.norm_rotate_bwd = saved
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
