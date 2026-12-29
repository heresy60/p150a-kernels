"""lora_down: are the LoRA down projection x A^T and its gradients (dX, dA) straight from the bf16 x bit-identical to the stock autograd on an fp32 copy of x? python card_lora_down.py [tokens]"""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch

from p150a_kernels.autograd.lora import Down
from p150a_kernels.runtime import auto, stats

dev, bf, f32 = kohakutt.device(0), torch.bfloat16, torch.float32
gen = torch.Generator().manual_seed(29)
rnd = lambda *s: torch.randn(*s, generator=gen)
bad, n = [], 0


def grads(f, x, a, g):
    x, a = x.detach().requires_grad_(), a.detach().requires_grad_()
    y = f(x, a)
    return y.detach(), *torch.autograd.grad(y, (x, a), g)


def ms(f, k=6):
    f(), f()
    kohakutt.synchronize()
    t = time.perf_counter()
    for _ in range(k):
        f()
    kohakutt.synchronize()
    return (time.perf_counter() - t) * 1e3 / k


plain = lambda x, a: torch.nn.functional.linear(x.to(f32), a)
for t in [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "4160,1088").split(",")]:
    for k, r in ((6144, 128), (6144, 64), (6144, 32), (16384, 32)):
        x = (rnd(1, t, k) * (rnd(1, 1, k) * 1.5).exp()).to(bf).to(dev)  # input whose columns differ widely in magnitude
        a, g = (rnd(r, k) * k**-0.5).to(dev), (rnd(1, t, r) * 1e-3).to(dev)
        grads(Down.apply, torch.zeros_like(x), a, torch.zeros_like(g))  # must pick the right layout even if a call with nothing but zeros comes first (the text of an empty caption)
        zero = grads(Down.apply, x, a, torch.zeros_like(g))  # and one with a zero gradient, as in the first step
        old, new = grads(plain, x, a, g), grads(Down.apply, x, a, g)
        for what, p, q in (("output", old[0], new[0]), ("dX", old[1], new[1]), ("dA", old[2], new[2]), ("dX of a zero gradient", torch.zeros_like(zero[1]), zero[1]), ("dA of a zero gradient", torch.zeros_like(zero[2]), zero[2])):
            n += 1
            if p.dtype != q.dtype or p.shape != q.shape or not torch.equal(p, q) or not torch.isfinite(q).all():
                bad.append(f"{t} {k}->{r} {what}")
                d = (p.cpu().double() - q.cpu().double()).abs()
                print("DIFF", bad[-1], tuple(p.shape), tuple(q.shape), p.dtype, q.dtype, f"{(d > 0).sum()} elements, max {d.max():.3g}", flush=True)
        print(f"DOWN {t} tokens {k}->{r} forward+backward stock {ms(lambda: grads(plain, x, a, g)):.3f} -> {ms(lambda: grads(Down.apply, x, a, g)):.3f} ms", flush=True)
        del x, a, g, zero, old, new
picks = {(key[0], *key[-3:]): v for key, v in auto.CHOICE.items() if str(key[0]).startswith("29")}
print("chosen K blocks", picks)
bad += [f"no layout {key}" for key, v in picks.items() if not isinstance(v, int)]
print("checks", n + len(picks), "failed", len(bad), bad)
sys.exit(bool(bad))
