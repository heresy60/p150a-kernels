"""Accurate attention backward on the card against fp64 on the CPU. It may not be less accurate than the same formula built from stock operations. python card_attention.py [time]"""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

from p150a_kernels.config import Unsupported
from p150a_kernels.ops import attention as ops
from p150a_kernels.ops import attention_ring as ring
from p150a_kernels.reference import attention as ref

dev = kohakutt.device(0)
gen = torch.Generator().manual_seed(30)
bad, n, D = [], 0, 128
r = lambda *s, k=1.0: torch.randn(*s, generator=gen) * k
rel = lambda a, b: ((a.cpu().double() - b).norm() / b.norm()).item()
torch.set_grad_enabled(False)


def check(name, good, *note):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, *note, flush=True)


def inputs(heads, kv, length):
    """Every other query looks mostly at token 5."""
    q, k, v, d = r(heads, length, D, k=3), r(kv, length, D, k=3), r(kv, length, D), r(heads, length, D, k=1e-3)
    k[:, 5] = q.view(kv, -1, D).mean(1) * 40
    q[:, ::2] += 0.3 * k[:, 5].repeat_interleave(heads // kv, 0)[:, None]
    return d, q, k, v


# short last tiles, hidden keys, the smallest size, k and v shared by several query heads
for heads, kv, length, masked in ((4, 4, 65, False), (4, 4, 96, True), (4, 4, 256, False), (8, 2, 320, True), (4, 4, 333, False), (6, 3, 333, True), (24, 24, 1088, False)):
    t = inputs(heads, kv, length)
    keys = torch.arange(length) % 97 > 11 if masked else None
    card, kc = [x.to(dev) for x in t], keys.to(dev) if masked else None
    want = ref.attention_backward(*(x.double() for x in t), keys=keys)
    with kohakutt.numerics(fidelity="HiFi4"):
        stock = ref.attention_backward(*card, keys=kc)
    got = ops.attention_backward(*card, keys=kc)
    name = f"backward {heads} {kv} {length} {masked}"
    for part, a, b, w in zip(("dq", "dk", "dv"), got, stock, want):
        check(f"{name} {part}", a.shape == w.shape and rel(a, w) < max(1.05 * rel(b, w), 1e-3), rel(a, w), "stock", rel(b, w))
    if masked:
        check(f"{name} no gradient for hidden keys", not got[1].cpu()[:, ~keys].any() and not got[2].cpu()[:, ~keys].any())
    check(f"{name} chunk changes nothing", all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(got, ops.attention_backward(*card, keys=kc, chunk=1))))
# hidden keys that every query likes better than all the others, by this much. As accurate as with zeros in their place, where nothing can leak
for heads, kv, length, ahead in ((8, 2, 320, 2e4), (6, 3, 333, 2e4), (4, 4, 256, 1e8)):
    d, q, k, v = inputs(heads, kv, length)
    keys = torch.arange(length) % 97 > 11
    q[..., 0], k[..., 0] = 10, torch.where(keys, 0.0, ahead / 10 * D ** 0.5)
    zeros = k * keys[:, None]
    want = ref.attention_backward(*(x.double() for x in (d, q, zeros, v)), keys=keys)
    for name, f in (("kernel", ops.attention_backward), ("stock", ref.attention_backward)):
        with kohakutt.numerics(fidelity="HiFi4"):
            got, calm = ([t.cpu() for t in f(*(x.to(dev) for x in (d, q, kk, v)), keys=keys.to(dev))] for kk in (k, zeros))
        errors, least = ([rel(a, w) for a, w in zip(y, want)] for y in (got, calm))
        check(f"hidden keys {ahead:.0e} ahead, {name}", all(e < 1.05 * m + 1e-6 for e, m in zip(errors, least)) and not got[1][:, ~keys].any() and not got[2][:, ~keys].any())
        print(f"hidden keys {ahead:.0e} ahead, {heads} heads, {length} tokens, {name}: errors", " ".join(f"{e:.2e}" for e in errors), "| with zeros", " ".join(f"{e:.2e}" for e in least), flush=True)
g, q, k, v = (torch.zeros(4, 96, D, device=dev) for _ in range(4))
for name, why, f in (("95 and 96 tokens", "g and q are", lambda: ops.attention_backward(g, q, k[:, :95], v[:, :95])), ("bf16", "g and q are", lambda: ops.attention_backward(g, q.to(torch.bfloat16), k, v)),
                     ("keys", "keys is a bool", lambda: ops.attention_backward(g, q, k, v, keys=torch.ones(95, dtype=torch.bool))), ("width", "multiple of 32", lambda: ops.attention_backward(*(t[..., :100] for t in (g, q, k, v)))),
                     ("64 tokens", "64 tokens: a ring has at least 3 cores", lambda: ops.attention_backward(*(t[:, :64] for t in (g, q, k, v)))), ("64 tokens, called directly", "needs 65 tokens or more", lambda: ring.precise(*(t[:, :64] for t in (g, q, k, v))))):
    try:
        f()
        check(f"refuses {name}", False)
    except Unsupported as e:
        check(f"refuses {name}", why in str(e), e)
# large scores that differ little between the keys: a plain product gets the order of the keys wrong
t = (r(4, 512, D, k=1e-3), r(4, 512, D, k=8) + 6 * r(1, 1, D), r(4, 512, D, k=8) + 6 * r(1, 1, D), r(4, 512, D))
want = ref.attention_backward(*(x.double() for x in t))
with kohakutt.numerics(fidelity="HiFi4"):
    got, stock = (f.attention_backward(*(x.to(dev) for x in t)) for f in (ops, ref))
errors = [[rel(a, w) for a, w in zip(y, want)] for y in (got, stock)]
check("large common offset", all(a < 0.5 * b for a, b in zip(*errors)), errors)
print("large common offset: kernel", " ".join(f"{e:.2e}" for e in errors[0]), "| stock", " ".join(f"{e:.2e}" for e in errors[1]), flush=True)
for heads, length in ((4, 96), (6, 333)):
    for dtype in (torch.bfloat16, torch.float32):
        c = r(1, length, heads * D).to(dtype)
        h = ops.split_heads(c.to(dev), heads)
        check(f"split_heads {heads} {length} {dtype}", torch.equal(h.cpu(), c.float().unflatten(-1, (heads, D))[0].transpose(0, 1)))
        check(f"join_heads {heads} {length} {dtype}", torch.equal(ops.join_heads(h, dtype).cpu(), c))
hidden = torch.zeros(96, dtype=torch.bool, device=dev)
check("nothing may be looked at: all gradients are 0", not any(t.cpu().any() for t in ops.attention_backward(*(x.to(dev) for x in inputs(4, 4, 96)), keys=hidden)))
for name in ("-inf", "nan"):  # with one lap also if the forward gave a softmax over nothing
    some = [x.to(dev, torch.bfloat16) for x in inputs(4, 4, 96)]
    grads = ring.ordinary(*some, torch.full_like(some[1], float("nan")), torch.full((4, 96), float(name), device=dev), keys=hidden, fidelity="HiFi2")
    check(f"nothing may be looked at, one lap, lse {name}: all gradients are 0", all((t.cpu() == 0).all() for t in grads))
if "time" in sys.argv[1:]:
    with kohakutt.numerics(fidelity="HiFi4"):
        for heads, kv, chunk in ((24, 24, 8), (48, 12, 4)):
            card = [x.to(dev) for x in inputs(heads, kv, 4160)]
            for name, f in (("stock steps", ref), ("kernel", ops)):
                ms = []
                for _ in range(6):
                    kohakutt.synchronize()
                    t0 = time.perf_counter()
                    f.attention_backward(*card, chunk=chunk)
                    kohakutt.synchronize()
                    ms.append((time.perf_counter() - t0) * 1e3)
                print(f"time {heads} heads, {kv} k/v heads, 4160 tokens, {name}: {sorted(ms[1:])[2]:.1f} ms", flush=True)
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
