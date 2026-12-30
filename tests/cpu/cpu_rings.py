"""The rings of cpp/ops/attention/rings.cpp against the search in Python they were ported from (ring_search.py): every core count from 3 on three grids, and the ranking of the plans.
The order of the cores decides the last digits of the gradients. python cpu_rings.py"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
sys.path.insert(0, os.path.join(R, "python"))
import ring_search as old
import torch

from p150a_kernels import core
from p150a_kernels.ops import attention_ring as ring

bad, n = [], 0


def check(name, good, note=""):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, note)


for gx, gy in ((11, 10), (12, 10), (13, 10), (5, 4)):
    for cores in range(3, gx * gy + 1):
        got = core.ops().rings(cores, gx, gy)
        want = old.default(cores, gx, gy)
        check(f"rings of {cores} on {gx}x{gy}", got == [v for r in want for c in r for v in c] and old.check(want, gx, gy))
for cores in (0, 2, 111):
    try:
        core.ops().rings(cores, 11, 10)
        check(f"rings of {cores} cores", False)
    except RuntimeError as e:
        check(f"rings of {cores} cores", f"no rings of {cores}" in str(e), e)

meta = lambda *s, dt=torch.float32: torch.empty(*s, dtype=dt, device="meta")
for gx, gy in ((11, 10), (12, 10), (13, 10)):
    for length in (65, 97, 333, 512, 832, 1077, 1088, 4097, 4160, 4192, 16384):
        for kv, share in ((1, 1), (2, 3), (8, 1), (12, 4), (24, 1), (40, 1), (48, 1)):
            for laps in (1, 2):
                q, k = (meta(h, length, 128, dt=torch.bfloat16 if laps == 1 else torch.float32) for h in (kv * share, kv))
                run = (lambda: ring.ordinary(q, q, k, k, q, meta(kv * share, length), fidelity="HiFi2")) if laps == 1 else (lambda: ring.precise(q, q, k, k))
                try:
                    numbers = [int(v) for v in core.describe(run, card=("blackhole", gx, gy, 1343488))[0].name.split(",")[1:]]
                except core.Unsupported:
                    numbers = None
                order = old.plans(-(-length // 32), kv, share, laps == 1, gx, gy)
                name = f"{length} tokens, {kv}x{share} heads, {laps} laps on {gx}x{gy}"
                if numbers is None:
                    check(name + ": nothing fits", length > 4192)
                    continue
                cores, rounds = numbers[13], numbers[5]
                want = old.default(cores, gx, gy)
                check(name, (cores, rounds) in order and numbers[15:] == [v for r in want for c in r for v in c], (cores, rounds))
                room = core.describe(run, card=("blackhole", gx, gy, 1 << 30))[0].name.split(",")[1:]
                check(name + " with room for every plan: the best one", (int(room[13]), int(room[5])) == order[0], order[0])
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
