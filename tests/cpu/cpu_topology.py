"""Without a card: checks core counts, output ownership and L1 limits of the plans on both grids (and smaller ones), and that coordinates with holes are refused."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch
from p150a_kernels import core, ops
from p150a_kernels.ops import attention_ring, elementwise, lokr, norm
from p150a_kernels.ops.retile import retile
n, bad, bf, f32, BUDGET = 0, [], torch.bfloat16, torch.float32, 1343488
def ok(name, c):
    global n; n += 1
    if not c: bad.append(name); print("DIFF", name)
two, up = lambda t: tuple(map(int, t.split("x"))), lambda a, b: -(-a // b)
t = lambda *s, dt=bf: torch.empty(s, dtype=dt, device="meta")
def text(grid, kernel, *args, **options): return core.describe(kernel, *args, card=("blackhole", *grid, BUDGET), **options)[0].text
product = lambda grid, m, k, ns, kb: text(grid, ops.multi_gemm, t(32 * m, 32 * k), [t(32 * k, 32 * v, dt=torch.float8_e4m3fn) for v in ns], kb=kb, fidelity="HiFi2")
# w2 [R, S] stored as it is or turned, in tiles
fused = lambda grid, tokens, s, r, turned, dt=bf, **o: text(grid, lokr.fused_backward, t(32 * tokens, 8 * 32 * r), t(32 * tokens, 8 * 32 * s), t(8, 8, dt=f32), t(32 * r, 32 * s, dt=f32).t() if turned else t(32 * s, 32 * r, dt=f32), fidelity="HiFi2", dx_dtype=dt, **o)
for g in ((11, 10), (12, 10), (12, 9), (3, 2), (1, 1)):
    for m, k, ns, kb in ((130, 192, [192], 4), (34, 192, [48, 48], 16), (130, 192, [512], 4), (130, 512, [192], 4), (3, 6, [4], 2), (1, 1, [1], 1), (131, 192, [47], 4)):
        s = product(g, m, k, ns, kb); f = s.split()
        cores, pc, block, reps = two(f[f.index("cores") + 1]), two(f[f.index("pc") + 1]), two(f[f.index("block") + 1]), two(f[f.index("block") + 3]); cb = int(re.search(r"cb (\d+)", s)[1]); nt = sum(ns); name = (g, m, k, ns)
        ok(("inside the grid", *name), cores[0] <= g[0] and cores[1] <= g[1] and cb <= BUDGET)
        (gx, gy), (pm, pn) = cores, pc  # in 1D all cores share one axis
        ok(("covers every output", *name, s), up(m, pm) * up(nt, pn) <= gx * gy and (f[0] != "2d" or up(m, pm) <= gy and up(nt, pn) <= gx or up(m, pm) <= gx and up(nt, pn) <= gy))
        ok(("blocks cover the share of a core", *name, s), block[0] * reps[0] >= pc[0] and block[1] * reps[1] >= pc[1])
ok("a different plan per grid", product((11, 10), 130, 192, [192], 4) != product((12, 10), 130, 192, [192], 4))
for g in ((11, 10), (12, 10)):
    for tokens, s, r in ((130, 24, 24), (130, 24, 6), (34, 64, 24), (130, 64, 24)):
        v = fused(g, tokens, s, r, True); c, w, h, tg, sc, co = map(int, re.search(r"groups (\d+) x \((\d+)x(\d+)\) t/group (\d+) s/core (\d+) consumers (\d+)", v).groups())
        ok(("lokr_fused covers all tokens and S columns", g, tokens, s, r, v), c * tg >= tokens and co * sc >= s and c * w * h <= g[0] * g[1] and co <= w * h)
for s, r, block in ((12, 12, 12), (24, 24, 12), (15, 15, 5), (40, 15, 5), (48, 16, 8), (18, 18, 9), (32, 32, 8), (13, 13, 1)):  # any width works: the R block is the largest divisor up to 12
    v = [re.search(r"s/core (\d+) .* chunk (\d+)x(\d+) reduce (\S+) cb (\d+)", fused((11, 10), 34, s, r, False, dt, group_rows=1, half=1)).groups() for dt in (bf, f32)]
    ok(("R block", s, r, v), all(int(u[2]) == block for u in v))
    ok(("an fp32 dX takes 2 * chunk * s/core tiles of 2 KB more", s, r, v), v[0][:4] == v[1][:4] and int(v[1][4]) - int(v[0][4]) == 2 * int(v[0][1]) * int(v[0][0]) * 2048)
tile_kernels = {  # name -> (fewest tiles or groups of a core, a call with n of them)
    "retile": (4, lambda n: (retile, t(32, 32 * n), (32 * n, 32), f32)), "add_cast": (4, lambda n: (core.call, "add_cast", t(32 * n, 32), t(32 * n, 32, dt=f32))),
    "rotate": (1, lambda n: (core.call, "rotate", t(32 * n, 128), t(32 * n, 128, dt=f32), t(32 * n, 128, dt=f32), (32 * n, 128))), "situ": (1, lambda n: (elementwise.situ, t(32 * n, 64))),
    "norm_rotate": (1, lambda n: (norm.norm_rotate, t(32, 128 * n), t(128), t(32, 64, dt=f32), t(32, 64, dt=f32)))}
for g in ((11, 10), (12, 10), (3, 2), (1, 1)):  # the core count is rounded up to a fixed step, and every tile or group is given out once. With 1 at least, rounding up can leave cores without work (5 groups on 6 cores)
    steps = [v for v in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96) if v < g[0] * g[1]] + [g[0] * g[1]]
    for op, (least, call) in tile_kernels.items():
        wrong = []
        for tiles in (*range(1, 600), 6528, 24960, 66560):
            c, base, extra = map(int, re.search(r"cores (\d+) (?:tiles|groups) (\d+)\+(\d+)", text(g, *call(tiles))).groups())
            if c != next((v for v in steps if v >= tiles // least), steps[-1]) or base * c + extra != tiles or extra >= c or not base and least > 1: wrong.append((tiles, c, base, extra))
        ok((op, "gives out every tile", g, wrong[:3]), not wrong)
for g in ((12, 10), (6, 5), (12, 10)):  # a layout found on one grid may not be used on another
    numbers = [int(v) for v in core.describe(attention_ring.precise, *[t(8, 1088, 128, dt=f32)] * 4, card=("blackhole", *g, BUDGET))[0].name.split(",")[1:]]
    cores = list(zip(numbers[15::2], numbers[16::2]))  # numbers[14] rings of numbers[13] cores, then their coordinates
    ok(("ring layout belongs to the grid", g, len(cores)), len(cores) == numbers[13] * numbers[14] == len(set(cores)) and all(x < g[0] and y < g[1] for x, y in cores) and len(cores) > g[0] * g[1] / 2)
full = lambda x, y: [(i, j) for i in range(x) for j in range(y)]
ok("11x10", core.rectangle(full(11, 10)) == (11, 10)); ok("12x10", core.rectangle(full(12, 10)) == (12, 10))
for name, w in (("hole", [c for c in full(12, 10) if c != (4, 7)]), ("part of the last column missing", full(12, 10)[:-1]), ("duplicate", full(2, 2) + [(0, 0)])):
    try: core.rectangle(w); ok(name, False)
    except core.Unsupported: ok(name, True)
print(f"checks {n} failed {len(bad)}"); sys.exit(bool(bad))
