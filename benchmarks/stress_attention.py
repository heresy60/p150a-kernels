"""Accurate attention backward under unusual inputs, and the same input many times. python stress_attention.py edge|repeat"""
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../python"))
import kohakutt
import torch

from p150a_kernels.ops import attention as ops
from p150a_kernels.reference.attention import attention_backward as reference

torch.set_grad_enabled(False)
dev, gen, D = kohakutt.device(0), torch.Generator().manual_seed(7), 128
r = lambda *s, k=1.0: torch.randn(*s, generator=gen) * k
bad = []


def compare(name, t, keys=None, **kw):
    """Errors of dq, dk, dv: kernel and the same formula from stock operations, against fp64."""
    want = reference(*(x.double() for x in t), keys=keys, chunk=1)
    card, kc = [x.to(dev) for x in t], None if keys is None else keys.to(dev)
    row = []
    for f in (ops.attention_backward, reference):
        got = [y.cpu().double() for y in f(*card, keys=kc, **kw)]
        row.append([((a - b).norm() / b.norm().clamp_min(1e-30)).item() if b.any() else a.abs().max().item() for a, b in zip(got, want)])
        if not all(y.isfinite().all() for y in got):
            row[-1].append("NOT FINITE")
    worse = [a > 1.1 * b and a > 1e-3 for a, b in zip(row[0][:3], row[1])]
    if any(worse) or len(row[0]) > 3:
        bad.append(name)
    print("RES", f"{name:44s}", "kernel", " ".join(f"{v:.1e}" if isinstance(v, float) else v for v in row[0]), "| stock", " ".join(f"{v:.1e}" if isinstance(v, float) else v for v in row[1]), "<-- worse" if any(worse) else "", flush=True)


if sys.argv[1] == "edge":
    make = lambda h, kv, n, sq=3.0: (r(h, n, D, k=1e-3), r(h, n, D, k=sq), r(kv, n, D, k=3), r(kv, n, D))
    with kohakutt.numerics(fidelity="HiFi4"):
        for n in (65, 95, 96, 97, 1000):
            compare(f"{n} tokens", make(4, 2, n))
        for n in (4141, 4640):
            compare(f"{n} tokens", make(2, 1, n))
        for k in (1e-4, 1.0, 30.0, 1e3, 1e5):
            compare(f"scores x {k:g}", make(4, 2, 320, 3 * k))
        t = make(4, 2, 320)
        compare("all keys equal", (t[0], t[1], t[2][:, :1].expand(-1, 320, -1).contiguous(), t[3]))
        compare("query zero", (t[0], torch.zeros_like(t[1]), t[2], t[3]))
        compare("gradient zero", (torch.zeros_like(t[0]), *t[1:]))
        compare("gradient x 1e-20", (t[0] * 1e-20, *t[1:]))
        compare("gradient x 1e10", (t[0] * 1e10, *t[1:]))
        keys = torch.zeros(320, dtype=torch.bool)
        hidden = ops.attention_backward(*(x.to(dev) for x in t), keys=keys.to(dev))  # no right answer: the softmax of nothing. The kernel gives no gradient
        print("RES", "all keys hidden: every gradient is 0", none := not any(y.cpu().any() for y in hidden), flush=True)
        bad += [] if none else ["all keys hidden"]
        keys[77] = True
        compare("one key open", t, keys.clone())
        keys[:] = torch.rand(320, generator=gen) < 0.5
        compare("half of the keys open", t, keys)
        off = r(2, 1, D, k=60)
        compare("large common offset in the keys", (t[0], t[1], t[2] + off, t[3]))
        base = [y.cpu() for y in ops.attention_backward(*(x.to(dev) for x in make(8, 4, 333)))]
        t = [x.to(dev) for x in make(8, 4, 333)]
        base = [y.cpu() for y in ops.attention_backward(*t)]
        for c in (1, 2, 3):
            same = all(torch.equal(a, b.cpu()) for a, b in zip(base, ops.attention_backward(*t, chunk=c)))
            print("RES", f"chunk {c}: same bits {same}", flush=True)
            bad += [] if same else [f"chunk {c}"]
        for what in (float("nan"), float("inf")):  # a broken input must not come out as a harmless number
            for i, part in enumerate(("gradient", "q", "k", "v")):
                t = [x.clone() for x in make(2, 2, 96)]
                t[i][0, 40, 5] = what
                got = ops.attention_backward(*(x.to(dev) for x in t))
                stock = reference(*(x.to(dev) for x in t))
                cpu = reference(*(x.double() for x in t))
                seen, old, want = (sum((~y.isfinite()).sum().item() for y in z) for z in (got, stock, cpu))
                print("RES", f"{what} in {part}: non-finite outputs kernel {seen}, stock {old}, fp64 {want}", flush=True)
                if old and not seen:  # the matrix unit itself can hide a broken input, also in the stock steps
                    bad.append(f"{what} in {part} hidden")
else:
    with kohakutt.numerics(fidelity="HiFi4"):
        shapes = {"1088 tokens, 8 heads": (8, 4, 1088, None, 1200), "333 tokens, 6 heads": (6, 3, 333, None, 1200), "4160 tokens, 16 heads": (16, 4, 4160, 4, 120)}
        data = {n: [x.to(dev) for x in (r(h, t, D, k=1e-3), r(h, t, D, k=3), r(kv, t, D, k=3), r(kv, t, D))] for n, (h, kv, t, _, _) in shapes.items()}
        run = lambda n: ops.attention_backward(*data[n], chunk=shapes[n][3])
        first, wrong, left = {n: run(n) for n in shapes}, dict.fromkeys(shapes, 0), {n: s[4] for n, s in shapes.items()}
        w = r(1024, 1024).to(dev)
        while any(left.values()):  # the shapes take turns, with other programs in between
            for n in shapes:
                for _ in range(min(left[n], 10 if shapes[n][2] < 4000 else 1)):
                    wrong[n] += sum(int((a != b).sum().item()) for a, b in zip(run(n), first[n]))
                    left[n] -= 1
                w = (w @ w).softmax(-1)
        for n, s in shapes.items():
            print("RES", f"{n}: {s[4]} times, different elements {wrong[n]}", flush=True)
            bad += [n] if wrong[n] else []
print("RES failed", len(bad), bad)
