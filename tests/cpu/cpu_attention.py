"""Accurate attention backward without a card: the reference formula against autograd, the refusals. python cpu_attention.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch

from p150a_kernels.config import FIDELITY, Unsupported
from p150a_kernels.ops import attention as ops
from p150a_kernels.ops import attention_ring as ring
from p150a_kernels.reference import attention as ref
from p150a_kernels.runtime import launch as core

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
hidden = torch.zeros(40, dtype=torch.bool)
check("nothing may be looked at: all gradients are 0", not any(t.any() for t in ref.attention_backward(r(4, 40, 32), r(4, 40, 32), r(2, 40, 32), r(2, 40, 32), keys=hidden)))
for ahead in (2e4, 1e8):  # hidden keys that every query likes better than all the others, by this much
    d, q, k, v = r(4, 40, 32), r(4, 40, 32), r(2, 40, 32), r(2, 40, 32)
    keys = torch.arange(40) % 5 != 2
    q[..., 0], k[..., 0] = 10, torch.where(keys, 0.0, ahead / 10)
    want, got = by_autograd(d, q, k, v, 1.0, keys), ref.attention_backward(d, q, k, v, scale=1.0, keys=keys)
    check(f"hidden keys {ahead:.0e} ahead", all(torch.allclose(a, b, rtol=1e-9, atol=1e-11) for a, b in zip(got, want)) and not got[1][:, ~keys].any() and not got[2][:, ~keys].any())
f = lambda *s: torch.empty(s, dtype=torch.float32, device="meta")  # tensors without values: the shapes and formats are what is refused, and not a tensor on the CPU
plan = lambda kernel, *args, **options: core.describe(kernel, *args, card=("blackhole", 11, 10, 1343488), **options)
check("the size that is changed below is taken", len(plan(ops.attention_backward, *(f(4, 96, 32),) * 4)) == 1)
shapes, short = "g and q are [H, L, D], k and v [KV, L, D]", "needs 65 tokens or more"
for name, t, keys, why in (("format", (f(4, 96, 32), f(4, 96, 32), f(4, 96, 32), f(4, 96, 32).bfloat16()), None, shapes), ("heads", (f(4, 96, 32), f(4, 96, 32), f(3, 96, 32), f(3, 96, 32)), None, shapes),
                           ("tokens", (f(4, 96, 32), f(4, 96, 32), f(4, 95, 32), f(4, 95, 32)), None, shapes), ("gradient shape", (f(4, 95, 32), f(4, 96, 32), f(4, 96, 32), f(4, 96, 32)), None, shapes),
                           ("nothing", (f(4, 0, 32),) * 4, None, shapes), ("head width", (f(4, 96, 40),) * 4, None, "multiple of 32"), ("keys", (f(4, 96, 32),) * 4, torch.ones(95, dtype=torch.bool, device="meta"), "bool per token"),
                           ("1 token", (f(4, 1, 32),) * 4, None, "1 tokens: "), ("64 tokens", (f(4, 64, 32),) * 4, None, "64 tokens: "), ("64 tokens with keys", (f(4, 64, 32),) * 4, torch.ones(64, dtype=torch.bool, device="meta"), short)):
    try:
        plan(ops.attention_backward, *t, keys=keys)
        check(f"refuses {name}", False)
    except Unsupported as e:
        check(f"refuses {name}", why in str(e) and (short in str(e)) == ("token" in name and name != "tokens"), e)
for scale in (float("inf"), float("nan")):
    try:
        plan(ops.attention_backward, *(f(4, 96, 32),) * 4, scale=scale)
        check(f"refuses the scale {scale}", False)
    except Unsupported as e:
        check(f"refuses the scale {scale}", "finite" in str(e), e)

lse = f(4, 64)
kept = lambda level: ring.Rows(lse, torch.tensor(FIDELITY[level]))
for name, given, more, asked in (("nothing says what the forward ran in", lse, {}, None), ("another fidelity than the forward", kept("HiFi2"), {"fidelity": "HiFi3"}, None),
                                 ("P150A_ATTENTION_ORDINARY against rows", kept("HiFi3"), {}, "HiFi2"), ("P150A_ATTENTION_ORDINARY against fidelity=", lse, {"fidelity": "HiFi2"}, "HiFi3")):
    os.environ.pop("P150A_ATTENTION_ORDINARY", None)
    os.environ.update({"P150A_ATTENTION_ORDINARY": asked} if asked else {})
    try:
        plan(ring.ordinary, *(f(4, 64, 32).bfloat16() for _ in range(5)), given, **more)
        check(f"ordinary ring: {name} is an error", False)
    except ValueError as e:
        check(f"ordinary ring: {name} is an error", not isinstance(e, Unsupported), e)
os.environ.pop("P150A_ATTENTION_ORDINARY", None)
one, two = (lambda s: plan(ring.ordinary, *(f(4, 64, 32).bfloat16() for _ in range(5)), kept("HiFi2"), s)), (lambda s: plan(ring.precise, *(f(4, 64, 32),) * 4, s))
for name, way, scale, why in (("one lap", one, 0.0, "scale"), ("one lap", one, 1e-60, "scale"), ("one lap", one, float("nan"), "scale"), ("one lap", one, float("-inf"), "scale"), ("one lap", one, 1e60, "scale"), ("one lap", one, 0.1, "64 tokens"),
                              ("two laps", two, 1e60, "scale"), ("two laps", two, 0.0, "64 tokens")):  # 64 tokens: got past the scale
    try:
        way(scale)
        check(f"{name}, scale {scale}", False)
    except Exception as e:  # noqa: BLE001
        check(f"{name}, scale {scale}", isinstance(e, Unsupported) and why in str(e), repr(e))
for level in ("LoFi", "HiFi4"):
    try:
        plan(ring.ordinary, *(f(4, 64, 32).bfloat16() for _ in range(5)), kept(level))
        check(f"ordinary ring: {level} is refused", False)
    except Unsupported as e:
        check(f"ordinary ring: {level} is refused", "not tested in " + level in str(e), e)
try:
    plan(ring.precise, *(f(4, 64, 32),) * 4, fidelity="HiFi2")
    check("precise ring: only HiFi4", False)
except Unsupported as e:
    check("precise ring: only HiFi4", "not tested" in str(e), e)
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
