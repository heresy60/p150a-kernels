"""Without a card: checks core counts, output ownership and L1 limits of the plans on both grids (and smaller ones), and that coordinates with holes are refused."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch
from p150a_kernels import core, ops
o, n, bad = core.ops(), 0, []
def ok(name, c):
    global n; n += 1
    if not c: bad.append(name); print("DIFF", name)
two = lambda t: tuple(map(int, t.split("x")))
for g in ((11, 10), (12, 10), (12, 9), (3, 2), (1, 1)):
    for m, k, ns, kb in ((130, 192, [192], 4), (34, 192, [48, 48], 16), (130, 192, [512], 4), (130, 512, [192], 4), (3, 6, [4], 2), (1, 1, [1], 1), (131, 192, [47], 4)):
        text = o.explain("gemm", ops._spec(m, [ops._seg(k, [k], 2048, 1088, kb=kb)], ns, torch.bfloat16, fidelity="HiFi2"), *g, core.BUDGET); f = text.split()
        cores, pc, block, reps = two(f[f.index("cores") + 1]), two(f[f.index("pc") + 1]), two(f[f.index("block") + 1]), two(f[f.index("block") + 3]); cb = int(re.search(r"cb (\d+)", text)[1]); nt = sum(ns); name = (g, m, k, ns)
        ok(("inside the grid", *name), cores[0] <= g[0] and cores[1] <= g[1] and cb <= core.BUDGET)
        up = lambda a, b: -(-a // b); (gx, gy), (pm, pn) = cores, pc  # in 1D all cores share one axis
        ok(("covers every output", *name, text), up(m, pm) * up(nt, pn) <= gx * gy and (f[0] != "2d" or up(m, pm) <= gy and up(nt, pn) <= gx or up(m, pm) <= gx and up(nt, pn) <= gy))
        ok(("blocks cover the share of a core", *name, text), block[0] * reps[0] >= pc[0] and block[1] * reps[1] >= pc[1])
a = [o.explain("gemm", ops._spec(130, [ops._seg(192, [192], 2048, 1088, kb=4)], [192], torch.bfloat16, fidelity="HiFi2"), *g, core.BUDGET) for g in ((11, 10), (12, 10))]
ok("a different plan per grid", a[0] != a[1])
for g in ((11, 10), (12, 10)):
    for t, s, r in ((130, 24, 24), (130, 24, 6), (34, 64, 24), (130, 64, 24)):
        text = o.explain("lokr_fused", [1, t, 8, 8, r, s, 1, 2048, 2048, 2048, 0, 0, -1], *g, core.BUDGET); v = re.search(r"groups (\d+) x \((\d+)x(\d+)\) t/group (\d+) s/core (\d+) consumers (\d+)", text); c, w, h, tg, sc, co = map(int, v.groups())
        ok(("13 covers all tokens and S columns", g, t, s, r, text), c * tg >= t and co * sc >= s and c * w * h <= g[0] * g[1] and co <= w * h)
for s, r, block in ((12, 12, 12), (24, 24, 12), (15, 15, 5), (40, 15, 5), (48, 16, 8), (18, 18, 9), (32, 32, 8), (13, 13, 1)):  # any width works: the R block is the largest divisor up to 12
    v = [re.search(r"s/core (\d+) .* chunk (\d+)x(\d+) reduce (\S+) cb (\d+)", o.explain("lokr_fused", [1, 34, 8, 8, r, s, 0, 2048, 2048, db, 1, 1, -1], 11, 10, core.BUDGET)).groups() for db in (2048, 4096)]
    ok(("R block", s, r, v), all(int(u[2]) == block for u in v))
    ok(("an fp32 dX takes 2 * chunk * s/core tiles of 2 KB more", s, r, v), v[0][:4] == v[1][:4] and int(v[1][4]) - int(v[0][4]) == 2 * int(v[0][1]) * int(v[0][0]) * 2048)
full = lambda x, y: [(i, j) for i in range(x) for j in range(y)]
ok("11x10", core.rectangle(full(11, 10)) == (11, 10)); ok("12x10", core.rectangle(full(12, 10)) == (12, 10))
for name, w in (("hole", [c for c in full(12, 10) if c != (4, 7)]), ("part of the last column missing", full(12, 10)[:-1]), ("duplicate", full(2, 2) + [(0, 0)])):
    try: core.rectangle(w); ok(name, False)
    except core.Unsupported: ok(name, True)
print(f"checks {n} failed {len(bad)}"); sys.exit(bool(bad))
