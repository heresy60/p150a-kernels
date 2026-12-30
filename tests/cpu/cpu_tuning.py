"""The measured layouts in configs/hardware without a card. An entry is found by the numbers of a product. If those change, or an entry is made for a size that no model has, it would just not be used:
the same values, lower speed, no message. So the sizes that the entries were made for are planned here, on tensors without values, and every entry has to be found by one of them."""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch

from p150a_kernels import core, ops
from p150a_kernels.ops import lokr
from p150a_kernels.runtime import tune

n, bad, bf, f32, b8 = 0, [], torch.bfloat16, torch.float32, torch.float8_e4m3fn  # the last one stands for bfp8 in core.describe()
r = lambda *s, dt=bf: torch.empty(*s, dtype=dt, device="meta")


def check(name, ok, note=""):
    global n
    n += 1
    if not ok:
        bad.append(name)
        print("FAIL", name, note, flush=True)


def gemm_calls(m):
    x, h, y = r(1, m, 6144), r(1, m, 32, dt=f32), r(1, m, 16384)
    for v, size, kb in ((x, 6144, 4), (x, 1536, 16), (x, 16384, 4), (y, 6144, 4)):
        yield lambda: ops.tile_map_gemm(v, r(v.shape[-1], size, dt=b8), kb=kb)
        yield lambda: ops.sum_gemm([(v, r(v.shape[-1], size, dt=b8)), (h, r(32, size, dt=f32))], out_dtype=bf, rounds=[bf, f32], kbs=[kb, 1])
    for sizes, kb in (((6144, 1536, 1536, 6144), 4), ((1536, 1536), 16), ((6144, 6144), 4), ((16384, 16384), 4)):
        yield lambda: ops.multi_gemm(x, [r(6144, size, dt=b8) for size in sizes], kb=kb)


def lokr_calls(t, f=8):
    w1 = r(f, f, dt=f32)
    for s, k, turned in ((768, 768, True), (768, 768, False), (768, 2048, True), (2048, 768, True)):
        x, g = r(1, t, f * s), r(1, t, f * k)
        w, kf, kb = r(k, s, dt=f32).t() if turned else r(s, k, dt=f32), *({768: 12, 2048: 8}[v] for v in (s, k))
        z, u = r(t // 32, f * 32, s, dt=f32), r(t // 32, f * 32, k, dt=f32)
        for save in (True, False):
            if s < k:
                yield lambda: lokr.mm_mix(g, w.t(), w1, q=f, flip=True, out_shape=x.shape, kb=kb, save_z=save)
            else:
                yield lambda: lokr.mm_mix(x, w, w1, q=f, out_shape=g.shape, kb=kf, save_z=save)
        yield (lambda: lokr.mm_mix(z, w, q=f, out_shape=g.shape, kb=kf)) if s < k else (lambda: lokr.mm_mix(u, w.t(), q=f, out_shape=x.shape, kb=kb))


table = tune.load("blackhole")
check("the files hold the entries of their own grid", len(table) >= 48 and all(k.startswith(os.path.basename(f)[:-5] + "|") for f in tune.files("blackhole") for k in tune.read(f)))
for grid in ((11, 10), (12, 10)):
    name, found = "%dx%d" % grid, set()
    for call in itertools.chain(gemm_calls(4160), lokr_calls(4160)):
        with core.watch(("blackhole", *grid, 1343488)) as plans:
            call()
        plan = plans[-1]
        entry = table.get(plan.tuning)
        check(f"{name}: a tuned size finds its entry", entry is not None, plan)
        if entry:
            found.add(plan.tuning)
            numbers = [int(v) for v in plan.name.split(",")[1:]]
            check(f"{name}: and is planned with that layout", numbers[4:10] == entry["plan"] and numbers[12] == entry["one_d"], (plan, entry))
    unused = {k for k in table if k.startswith(name + "|")} - found
    check(f"{name}: every entry is found by a real size", not unused, unused)
x, w = r(1, 4160, 6144), r(6144, 6144, dt=b8)
for name, card in (("another chip", ("next", 11, 10, 1343488)), ("a grid without entries", ("blackhole", 13, 10, 1343488))):
    plan, = core.describe(ops.tile_map_gemm, x, w, kb=4, card=card)
    check(f"{name} gets the automatic layout", plan.name.split(",")[5:11] == ["0"] * 6 and "sub" in plan.text, plan)
print("checks", n, "failed", len(bad))
sys.exit(bool(bad))
