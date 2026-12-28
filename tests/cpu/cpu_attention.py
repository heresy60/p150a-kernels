"""Accurate attention backward without a card: the reference formula against autograd, the mask layout, the refusals. python cpu_attention.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch

from p150a_kernels.backends.kohakutt.tiles import softmax_bwd as tile
from p150a_kernels.config import BUDGET
from p150a_kernels.ops import attention as ops
from p150a_kernels.reference import attention as ref

g = torch.Generator().manual_seed(30)
bad, n = [], 0
r = lambda *s, k=1.0: torch.randn(*s, generator=g, dtype=torch.float64) * k


def check(name, good, note=""):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, note)


def by_autograd(grad, q, k, v, scale, keys):
    q, k, v = (t.clone().requires_grad_() for t in (q, k, v))
    m = q.shape[0] // k.shape[0]
    s = q @ k.repeat_interleave(m, 0).mT * scale
    if keys is not None:
        s = s.masked_fill(~keys, float("-inf"))
    (s.softmax(-1) @ v.repeat_interleave(m, 0)).backward(grad)
    return q.grad, k.grad, v.grad


for heads, kv, length, d in ((4, 4, 40, 32), (6, 2, 33, 64), (8, 1, 64, 32)):
    for masked in (False, True):
        keys = (torch.rand(length, generator=g) < 0.7) if masked else None
        t = r(heads, length, d), r(heads, length, d, k=2), r(kv, length, d, k=2), r(kv, length, d)
        for scale in (None, 0.3):
            want = by_autograd(*t, d ** -0.5 if scale is None else scale, keys)
            for chunk in (None, 1):
                got = ref.attention_backward(*t, scale=scale, keys=keys, chunk=chunk)
                check(f"reference {heads} {kv} {length} masked {masked} scale {scale} chunk {chunk}", all(torch.allclose(a, b, rtol=1e-9, atol=1e-11) for a, b in zip(got, want)))
for ahead in (2e4, 1e8):  # hidden keys that every query likes better than all the others, by this much
    d, q, k, v = r(4, 40, 32), r(4, 40, 32), r(2, 40, 32), r(2, 40, 32)
    keys = torch.arange(40) % 5 != 2
    q[..., 0], k[..., 0] = 10, torch.where(keys, 0.0, ahead / 10)
    want, got = by_autograd(d, q, k, v, 1.0, keys), ref.attention_backward(d, q, k, v, scale=1.0, keys=keys)
    check(f"hidden keys {ahead:.0e} ahead", all(torch.allclose(a, b, rtol=1e-9, atol=1e-11) for a, b in zip(got, want)) and not got[1][:, ~keys].any() and not got[2][:, ~keys].any())
drop = torch.arange(96.0)
c = tile.compact(drop)
check("mask layout", c.shape == (12, 32) and all(torch.equal(c[4 * j + i], drop[32 * j:32 * j + 32]) for j in range(3) for i in range(4)))
for w in range(1, 200):
    b = tile.read_block(w)
    check(f"read block {w}", 1 <= b <= 13 and -(-w // b) * b - w < b)
check("L1: 4160 tokens with a mask fit, 5000 do not", tile.pages(130, True) * 4096 <= BUDGET < tile.pages(157, False) * 4096)
f = lambda *s: torch.zeros(*s, dtype=torch.float32)
for name, t in (("format", (f(4, 64, 32), f(4, 64, 32), f(4, 64, 32), f(4, 64, 32).bfloat16())), ("heads", (f(4, 64, 32), f(4, 64, 32), f(3, 64, 32), f(3, 64, 32))), ("tokens", (f(4, 64, 32), f(4, 64, 32), f(4, 32, 32), f(4, 32, 32))),
                ("gradient shape", (f(4, 32, 32), f(4, 64, 32), f(4, 64, 32), f(4, 64, 32))), ("head width", (f(4, 64, 40),) * 4), ("too many tokens", (f(1, 6400, 32),) * 4)):
    try:
        ops.attention_backward(*t)
        check(f"refuses {name}", False)
    except ops.Unsupported:
        check(f"refuses {name}", True)
from p150a_kernels.config import FIDELITY  # noqa: E402
from p150a_kernels.ops import attention_ring as ring  # noqa: E402

lse = f(4, 64)
kept = lambda level: ring.Rows(lse, torch.tensor(FIDELITY[level]))
for name, given, more, asked in (("nothing says what the forward ran in", lse, {}, None), ("another fidelity than the forward", kept("HiFi2"), {"fidelity": "HiFi3"}, None),
                                 ("P150A_ATTENTION_ORDINARY against rows", kept("HiFi3"), {}, "HiFi2"), ("P150A_ATTENTION_ORDINARY against fidelity=", lse, {"fidelity": "HiFi2"}, "HiFi3")):
    os.environ.pop("P150A_ATTENTION_ORDINARY", None)
    os.environ.update({"P150A_ATTENTION_ORDINARY": asked} if asked else {})
    try:
        ring.ordinary(*(f(4, 64, 32).bfloat16() for _ in range(5)), given, **more)
        check(f"ordinary ring: {name} is an error", False)
    except ValueError as e:
        check(f"ordinary ring: {name} is an error", not isinstance(e, ops.Unsupported), e)
os.environ.pop("P150A_ATTENTION_ORDINARY", None)
for level in ("LoFi", "HiFi4"):
    try:
        ring.ordinary(*(f(4, 64, 32).bfloat16() for _ in range(5)), kept(level))
        check(f"ordinary ring: {level} is refused", False)
    except ops.Unsupported as e:
        check(f"ordinary ring: {level} is refused", "not tested in " + level in str(e), e)
try:
    ring.precise(*(f(4, 64, 32),) * 4, fidelity="HiFi2")
    check("precise ring: only HiFi4", False)
except ops.Unsupported as e:
    check("precise ring: only HiFi4", "not tested" in str(e), e)
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
