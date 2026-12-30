"""modulate and scale_bwd at the sizes that the Kohaku-TT backend refuses because its stock operations add in another order there (backends/kohakutt/stock.py). The common library takes them.
There is no result with the same bits to compare with, so every output is compared with fp64: its error may be at most 1.05 times that of the stock operations. python card_small.py"""
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

import p150a_kernels as pk
from p150a_kernels.backends import registry
from p150a_kernels.ops import elementwise as ops

dev, bf, gen = kohakutt.device(0), torch.bfloat16, torch.Generator().manual_seed(41)
rnd = lambda *s, k=1.0: torch.randn(*s, generator=gen) * k
uneven = lambda *s, w=8: torch.ldexp(rnd(*s), torch.randint(-w, w + 1, s, generator=gen))
backend, bad, n, worst = registry.backend(), [], 0, {}
refuses = backend.other_bits
torch.set_grad_enabled(False)


def check(name, ok, note=""):
    global n
    n += 1
    if not ok:
        bad.append(name)
        print("FAIL", name, note, flush=True)


def error(got, want):
    return ((got.double() - want).norm() / want.norm()).item()


def compare(size, op, parts, ours, stock, exact):
    for part, o, s, e in zip(parts, ours, stock, exact, strict=True):
        o, s = o.cpu(), s.cpu()
        a, b = error(o, e), error(s, e)
        ratio = a / b if b else float(a > 0) * 9e9 + 1
        check(f"{op} {part} {size}", bool(o.isfinite().all()) and o.dtype == bf and o.shape == e.shape and ratio <= 1.05, f"error {a:.3e}, stock {b:.3e}")
        if ratio > worst.get((op, part), (0,))[0]:
            worst[op, part] = ratio, size, a, b


sizes = {"modulate": [(32, 32), (32, 96), (64, 6144), (480, 1024), (4160, 96), (1088, 448)], "scale_bwd": [(32, 32), (32, 6144), (1088, 448), (4160, 32), (4160, 96), (4160, 1536), (4160, 1760), (16384, 1024)]}
for op, all_sizes in sizes.items():
    for t, c in all_sizes:
        for kind, values in (("", rnd), (" uneven", uneven)):
            x, y, a, b = (v.to(bf) for v in (values(1, t, c), values(1, t, c), values(1, 1, c), values(1, 1, c)))
            X, Y, A, B = (v.to(dev) for v in (x, y, a, b))
            call = (lambda: [ops.modulate(X, A, B)]) if op == "modulate" else lambda shift=True: ops.scale_bwd(X, Y, A, shift)
            backend.other_bits = refuses
            try:
                call()
                check(f"{op} {t}x{c}: the backend refuses it", False)
            except pk.Unsupported:
                check(f"{op} {t}x{c}: the backend refuses it", True)
            backend.other_bits = lambda *size: None
            d = [v.double() for v in (x, y, a, b)]
            if op == "modulate":
                compare(f"{t}x{c}{kind}", op, ("a * n + b",), call(), [A * X + B], [d[2] * d[0] + d[3]])
            else:
                stock, exact = (X * A, (X * Y).sum_to_size(A.shape), X.sum_to_size(A.shape)), (d[0] * d[2], (d[0] * d[1]).sum_to_size(a.shape), d[0].sum_to_size(a.shape))
                compare(f"{t}x{c}{kind}", op, ("d * a", "sum d * z", "sum d"), call(), stock, exact)
                compare(f"{t}x{c}{kind} without shift", op, ("d * a", "sum d * z"), call(False), stock[:2], exact[:2])  # another device program
backend.other_bits = refuses
for (op, part), (ratio, size, a, b) in worst.items():
    print(f"{op:10s} {part:10s} largest error relative to stock {ratio:.4f} at {size} ({a:.3e}, stock {b:.3e})")
print("checks", n, "failed", len(bad), bad[:8], flush=True)
sys.exit(bool(bad))
