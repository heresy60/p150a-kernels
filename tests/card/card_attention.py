"""Accurate attention backward on the card against fp64 on the CPU. It may not be less accurate than the same formula built from stock operations. python card_attention.py [time]"""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

from p150a_kernels.backends import registry
from p150a_kernels.ops import attention as ops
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


# P and dS from tables whose exact answer is known: much more accurate than the stock steps, also in the rows that look at one token only
tile = registry.backend().softmax_bwd
for heads, length, masked in ((2, 64, False), (3, 256, True), (1, 1088, True), (2, 352, False)):
    s, t = r(heads, length, length, k=30), r(heads, length, length, k=1e-3)
    s[:, ::3, 5] += 200
    s[0, 1] = 0
    t[:, :, 5] += 0.1
    drop = torch.zeros(length)
    drop[length // 3:length // 2 if masked else 0] = ops.DROP
    p = (s.double() * 0.09 + drop.double()).softmax(-1)
    ds = p * (t.double() - (p * t.double()).sum(-1, True)) * 0.09
    a, b = tile.softmax_bwd(s.to(dev), t.to(dev), 0.09, tile.compact(drop.to(dev)) if masked else None)
    check(f"tables {heads} {length} {masked}", rel(a, p) < 3e-6 and rel(b, ds) < 1e-4 and rel(b[:, ::3], ds[:, ::3]) < 1e-4, rel(a, p), rel(b, ds))


def inputs(heads, kv, length):
    """Every other query looks mostly at token 5."""
    q, k, v, d = r(heads, length, D, k=3), r(kv, length, D, k=3), r(kv, length, D), r(heads, length, D, k=1e-3)
    k[:, 5] = q.view(kv, -1, D).mean(1) * 40
    q[:, ::2] += 0.3 * k[:, 5].repeat_interleave(heads // kv, 0)[:, None]
    return d, q, k, v


with kohakutt.numerics(fidelity="HiFi4"):
    for heads, kv, length, chunk, masked in ((4, 4, 256, None, False), (8, 2, 320, 1, True), (4, 4, 333, 2, False), (6, 3, 333, None, True), (24, 24, 1088, 8, False)):
        t = inputs(heads, kv, length)
        keys = torch.ones(length, dtype=torch.bool)
        keys[40:75] = not masked
        keys = keys if masked else None
        card, kc = [x.to(dev) for x in t], None if keys is None else keys.to(dev)
        want = ref.attention_backward(*(x.double() for x in t), keys=keys)
        got, stock = (f.attention_backward(*card, keys=kc, chunk=chunk) for f in (ops, ref))
        name = f"backward {heads} {kv} {length} {chunk} {masked}"
        for part, a, b, w in zip(("dq", "dk", "dv"), got, stock, want):
            check(f"{name} {part}", a.shape == w.shape and rel(a, w) < max(1.05 * rel(b, w), 1e-3), rel(a, w), "stock", rel(b, w))
        if masked:
            check(f"{name} no gradient for hidden keys", not got[1][:, 40:75].cpu().any() and not got[2][:, 40:75].cpu().any())
# the ring kernel, called directly and through the switch: not less accurate than the steps above, a short last tile and hidden keys included
from p150a_kernels.ops import attention_ring as ring  # noqa: E402
from p150a_kernels.config import Unsupported  # noqa: E402

for heads, kv, length, masked in ((8, 2, 320, True), (4, 4, 333, False), (6, 3, 333, True), (24, 24, 1088, False)):
    t = inputs(heads, kv, length)
    keys = torch.arange(length) % 97 > 11
    card, kc = [x.to(dev) for x in t], keys.to(dev) if masked else None
    want = ref.attention_backward(*(x.double() for x in t), keys=keys if masked else None)
    with kohakutt.numerics(fidelity="HiFi4"):
        old = ops.attention_backward(*card, keys=kc)
    got = ring.precise(*card, keys=kc)
    ring.ON = True
    same = all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(got, ops.attention_backward(*card, keys=kc)))
    ring.ON = False
    name = f"ring {heads} {kv} {length} {masked}"
    check(f"{name} switch", same and ops.USED["ring"], dict(ops.USED))
    for part, a, b, w in zip(("dq", "dk", "dv"), got, old, want):
        check(f"{name} {part}", a.shape == w.shape and rel(a, w) < max(1.1 * rel(b, w), 5e-3), rel(a, w), "steps", rel(b, w))
    if masked:
        check(f"{name} no gradient for hidden keys", not got[1].cpu()[:, ~keys].any() and not got[2].cpu()[:, ~keys].any())
# hidden keys that every query likes better than all the others, by this much. As accurate as with zeros in their place, where nothing can leak
for heads, kv, length, ahead in ((8, 2, 320, 2e4), (6, 3, 333, 2e4), (4, 4, 256, 1e8)):
    d, q, k, v = inputs(heads, kv, length)
    keys = torch.arange(length) % 97 > 11
    q[..., 0], k[..., 0] = 10, torch.where(keys, 0.0, ahead / 10 * D ** 0.5)
    zeros = k * keys[:, None]
    want = ref.attention_backward(*(x.double() for x in (d, q, zeros, v)), keys=keys)
    for name, f in (("steps", ops.attention_backward), ("stock", ref.attention_backward), ("ring", ring.precise)):
        with kohakutt.numerics(fidelity="HiFi4"):
            got, calm = ([t.cpu() for t in f(*(x.to(dev) for x in (d, q, kk, v)), keys=keys.to(dev))] for kk in (k, zeros))
        errors, least = ([rel(a, w) for a, w in zip(y, want)] for y in (got, calm))
        check(f"hidden keys {ahead:.0e} ahead, {name}", all(e < 1.05 * m + 1e-6 for e, m in zip(errors, least)) and not got[1][:, ~keys].any() and not got[2][:, ~keys].any())
        print(f"hidden keys {ahead:.0e} ahead, {heads} heads, {length} tokens, {name}: errors", " ".join(f"{e:.2e}" for e in errors), "| with zeros", " ".join(f"{e:.2e}" for e in least), flush=True)
g, q, k, v = (torch.zeros(4, 64, D, device=dev) for _ in range(4))
for name, f in (("63 and 64 tokens", lambda: ring.precise(g, q, k[:, :63], v)), ("bf16", lambda: ring.precise(g, q.to(torch.bfloat16), k, v)), ("keys", lambda: ring.precise(g, q, k, v, keys=torch.ones(63, dtype=torch.bool))),
                ("width", lambda: ring.precise(*(t[..., :100] for t in (g, q, k, v)))), ("one tile", lambda: ring.precise(*(t[:, :32] for t in (g, q, k, v))))):
    try:
        f()
        check(f"ring refuses {name}", False)
    except Unsupported:
        check(f"ring refuses {name}", True)
# large scores that differ little between the keys: the plain product gets the order of the keys wrong
q, k = r(4, 512, D, k=8) + 30 * r(1, 1, D), r(4, 512, D, k=8) + 30 * r(1, 1, D)
want = q.double() @ k.double().mT
with kohakutt.numerics(fidelity="HiFi4"):
    split, plain = ops._scores(q.to(dev), k.to(dev)), q.to(dev) @ k.to(dev).mT
check("score product", rel(split, want) < 0.5 * rel(plain, want), rel(split, want), "plain", rel(plain, want))
for heads, length in ((4, 96), (6, 333)):
    for dtype in (torch.bfloat16, torch.float32):
        c = r(1, length, heads * D).to(dtype)
        h = ops.split_heads(c.to(dev), heads)
        check(f"split_heads {heads} {length} {dtype}", torch.equal(h.cpu(), c.float().unflatten(-1, (heads, D))[0].transpose(0, 1)))
        check(f"join_heads {heads} {length} {dtype}", torch.equal(ops.join_heads(h, dtype).cpu(), c))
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
