"""norm_rotate in C++ against the DSL version it was ported from (norm_rotate_dsl.py), forward and backward. python card_norm_rotate_dsl.py [time]
Bits are compared as integers, so 0 and -0 and different nan differ. "time" also prints the time until the card has finished, both versions in turns."""
import os
import statistics
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

import norm_rotate_dsl as dsl
from p150a_kernels.ops import norm as cpp
from p150a_kernels.runtime import launch as core

torch.set_grad_enabled(False)
dev, bf, fp = kohakutt.device(0), torch.bfloat16, torch.float32
gen = torch.Generator().manual_seed(71)
cores = core.grid_key()[0] * core.grid_key()[1]
bad, n = [], 0


def bits(t):
    return t.cpu().contiguous().view(torch.int16)


def check(name, got, want):
    global n
    n += 1
    if got.dtype != want.dtype or got.shape != want.shape or not torch.equal(bits(got), bits(want)):
        bad.append(name)
        print("DIFF", name, int((bits(got) != bits(want)).sum()) if got.shape == want.shape else (tuple(got.shape), tuple(want.shape)), "of", want.numel(), flush=True)


def rnd(*s, k=1.0, dtype=bf):
    return (torch.randn(*s, generator=gen) * k).to(dtype)


def tables(rows):
    a = torch.rand(rows, 64, generator=gen) * 6.28
    return a.cos().to(dev), a.sin().to(dev)


def weight(dtype=bf):
    return (1 + 0.3 * torch.randn(128, generator=gen)).to(dtype).to(dev)


def both(name, x, d, w=None, table=None, eps=1e-6):
    x, d, w, (c, s) = x.to(dev), d.to(dev), weight() if w is None else w, table or tables(x.shape[-2])
    check(f"{name} forward", cpp.norm_rotate(x, w, c, s, eps), dsl.norm_rotate(x, w, c, s, eps))
    check(f"{name} backward", cpp.norm_rotate_bwd(d, x, w, c, s, eps), dsl.norm_rotate_bwd(d, x, w, c, s, eps))


# (tokens, heads). With one head a core needs many table rows, with many heads one or two. First from many rows to few, then back, on the same cores
sizes = [(32 * 11 * cores, 1), (32 * 3 * cores, 1), (4160, 2), (4160, 48), (4160, 24), (4160, 12), (1120, 48), (1088, 24), (1024, 12), (32, 128), (4160, 2), (32 * 11 * cores, 1)]
# Group counts around the steps of the core count. Some of them leave cores without work, which still have to empty their buffers
sizes += [(32 * g, 1) for g in (1, 2, 3, 4, 5, 7, 8, 13, 47, 49, 96, 97, cores - 1, cores, cores + 1)] + [(32, h) for h in (2, 5, 7, 50, 97)] + [(64, 5), (96, 7), (160, 13)]
sizes += [(32 * 40 * cores, 1), (32 * cores, 1)]  # with more table rows (74 fit in L1) the program of the DSL version is too large for the card, see card_norm_rotate.py
for i, (rows, heads) in enumerate(sizes):
    both(f"{rows} tokens {heads} heads", rnd(1, rows, heads * 128, k=3), rnd(1, rows, heads * 128, k=1e-3), weight(fp if i % 2 else bf))

every = torch.arange(65536).to(torch.int32).sub(32768).to(torch.int16).view(bf)  # nan, inf and denormal values too
E = every[torch.randperm(65536, generator=gen)].repeat(24).reshape(1, 1024, 1536)
special = torch.tensor([0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan"), 1e-40, -1e-40, 1e30, -3e38, 1e-20]).to(bf)
S = special[torch.randint(0, len(special), (1, 1024, 1536), generator=gen)]
calm = rnd(1, 1024, 1536, k=3)
few = torch.where(torch.rand(1, 1024, 1536, generator=gen) < 0.002, S, calm)  # so that most heads stay finite and some do not
t = tables(1024)
for eps in (1e-6, 1e-5, 0.0, 0.1):
    both(f"every value in x, eps {eps}", E, calm, table=t, eps=eps)
    both(f"every value in the gradient, eps {eps}", calm, E, table=t, eps=eps)
    both(f"some special values, eps {eps}", few, few.flip(1), table=t, eps=eps)
for name, x in (("zero", torch.zeros(1, 1024, 1536, dtype=bf)), ("tiny", rnd(1, 1024, 1536, k=1e-12)), ("large", rnd(1, 1024, 1536, k=1e15)), ("all special", S)):
    both(name, x, calm, table=t)
both("weight of zeros", calm, calm, w=torch.zeros(128, dtype=bf).to(dev), table=t)
wide, w = rnd(1, 1024, 3072).to(dev), weight()
check("view", cpp.norm_rotate(wide[..., 1536:], w, *t), dsl.norm_rotate(wide[..., 1536:], w, *t, 1e-6))

# Many calls queued at once without waiting: other sizes, table rows, directions, eps and addresses may not leak from one call into the next
jobs = []
for _ in range(4):
    for i in torch.randperm(8, generator=gen).tolist():
        rows, heads, back, eps = ((32 * 11 * cores, 1, 0, 1e-6), (32 * 3 * cores, 1, 0, 1e-6), (1120, 48, 0, 1e-6), (1120, 48, 1, 1e-6), (4160, 12, 1, 1e-5), (4160, 12, 1, 1e-6), (32 * 5, 1, 0, 1e-6), (32 * 6, 1, 1, 1e-6))[i]
        jobs.append((back, rnd(1, rows, heads * 128, k=1e-3).to(dev), rnd(1, rows, heads * 128, k=3).to(dev), weight(), *tables(rows), eps))
run = lambda m, back, d, *a: m.norm_rotate_bwd(d, *a) if back else m.norm_rotate(*a)
got = [run(cpp, *j) for j in jobs]
kohakutt.synchronize()
for i, (j, y) in enumerate(zip(jobs, got)):
    check(f"queued call {i} {tuple(j[1].shape)} {'backward' if j[0] else 'forward'}", y, run(dsl, *j))

if "time" in sys.argv[1:]:
    def lap(f, k):
        kohakutt.synchronize()
        t0 = time.perf_counter()
        for _ in range(k):
            f()
        kohakutt.synchronize()
        return (time.perf_counter() - t0) * 1e3 / k
    for rows, heads, k in ((32, 1, 100), (1088, 24, 60), (4160, 24, 40), (4160, 48, 30)):
        x, d, w, (c, s) = rnd(1, rows, heads * 128, k=3).to(dev), rnd(1, rows, heads * 128, k=1e-3).to(dev), weight(), tables(rows)
        for side, a in (("forward", (0, d, x, w, c, s, 1e-6)), ("backward", (1, d, x, w, c, s, 1e-6))):
            run(cpp, *a), run(dsl, *a)
            pairs = []
            for r in range(16):
                v = [lap(lambda: run(m, *a), k) for m in ((dsl, cpp) if r % 2 else (cpp, dsl))]
                pairs.append(v if r % 2 else v[::-1])
            diff = sorted(b - a for a, b in pairs)
            print(f"time {rows} tokens {heads} heads {side}: DSL {statistics.median(a for a, _ in pairs):.4f} ms, C++ {statistics.median(b for _, b in pairs):.4f} ms, difference median {statistics.median(diff):+.4f}, middle half {diff[4]:+.4f} to {diff[11]:+.4f}", flush=True)
print("checks", n, "failed", len(bad), bad[:8])
sys.exit(bool(bad))
