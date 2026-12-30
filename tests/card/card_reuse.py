"""Do existing operations and kernels give the stock result when called differently, and how much faster are they: card_reuse.py [tokens]
Bits: forward of the norm, permutation, LoRA dX addition, down projection on all cores, forward without writing Z, backward of the slice, the frozen linear layer and its recomputation.
dX of the norm and the LoKr dX addition differ slightly in the last digits, so their error against fp64 must not exceed that of the stock version."""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch
from kohakutt.block_float import block_float_

from p150a_kernels.autograd.cut import DropHead
from p150a_kernels.autograd.kept import BaseLinear, KeptLinear
from p150a_kernels.autograd.lokr import LoKrTile
from p150a_kernels.ops import gemm_add, lora_down, lora_down_bwd, lora_dx, permute, rms_norm
from p150a_kernels.runtime import auto

dev, bf, f32, F = kohakutt.device(0), torch.bfloat16, torch.float32, torch.nn.functional
gen = torch.Generator().manual_seed(11)
rnd = lambda *s, k=1.0, dt=bf: (torch.randn(*s, generator=gen) * k).to(dt).to(dev)
frozen = lambda n, k, turned=False: block_float_(rnd(k, n, k=0.02)).t() if turned else block_float_(rnd(n, k, k=0.02))  # turned: base weight stored transposed
bad, lost, n = [], [], 0


def ms(f, k=6):
    f()
    kohakutt.synchronize()
    t = time.perf_counter()
    for _ in range(k):
        f()
    kohakutt.synchronize()
    return (time.perf_counter() - t) * 1e3 / k


def same(name, now, new, repeat=6):
    global n
    p, q = now(), new()
    p, q = (v if isinstance(v, tuple) else (v,) for v in (p, q))
    n += 1
    ok = len(p) == len(q) and all(u.dtype == v.dtype and u.shape == v.shape and torch.equal(u.cpu(), v.cpu()) and torch.isfinite(v).all() for u, v in zip(p, q))
    if not ok:
        bad.append(name)
    x, y = ms(now, repeat), ms(new, repeat)
    print(f"REUSE {name:42s} {x:7.3f} -> {y:7.3f} ms ({y - x:+.3f}) bits {'same' if ok else 'DIFFERENT'}", flush=True)


def grad(f, x, g):
    v = x.detach().requires_grad_()
    y = f(v)
    y.backward(g)
    return y.detach(), v.grad


err = lambda y, want: ((y.cpu().double() - want).norm() / want.norm()).item()
sizes = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "4160,1088").split(",")]
for t in sizes:
    # Norm. Input whose columns and rows differ widely in magnitude
    for name, m, d in (("block", t, 6144), ("q", t * 48, 128), ("k", t * 12, 128)):
        x = (torch.randn(m, d, generator=gen) * (torch.randn(1, d, generator=gen) * 1.5).exp() * (torch.randn(m, 1, generator=gen) * 1.5).exp()).to(bf)
        x, g, w = (x[None] if name == "block" else x), rnd(*((1, m, d) if name == "block" else (m, d)), k=1e-3), rnd(d, k=0.1, dt=f32) + 1.0
        c = x.to(dev)
        old, new = lambda v: F.rms_norm(v.float(), (d,), weight=w, eps=1e-5).to(bf), lambda v: rms_norm(v, w, 1e-5)
        same(f"{t} norm {name}", lambda: old(c), lambda: new(c))
        a, b = grad(old, c, g), grad(new, c, g)
        v = x.double().requires_grad_()  # reference: the same formula in fp64
        s = (v.pow(2).mean(-1, True) + 1e-5).rsqrt()
        (v * s * w.cpu().double()).backward(g.cpu().double())
        e, moved = [err(q[1], v.grad) for q in (a, b)], err(b[1], a[1].cpu().double())
        n += 1
        if not e[1] <= e[0] * 1.002:
            bad.append(f"{t} norm {name} dX error")
        print(f"REUSE {t} norm {name} dX: error against fp64 stock {e[0]:.6e} candidate {e[1]:.6e}, difference between them {moved:.1e}, forward+backward {ms(lambda: grad(old, c, g)):.3f} -> {ms(lambda: grad(new, c, g)):.3f} ms", flush=True)
        del x, g, w, c, a, b, v, s
    # Permutation of LoKr to_k. Includes very large and small values and zeros
    x, base = torch.randn(1, t, 1536, generator=gen), rnd(1, t, 1536)
    x[..., ::7] *= 1e30
    x[..., 1::7] *= 1e-25
    x[..., 2::7] = 0
    order = torch.cat([torch.cat([torch.arange(0, 128, 2), torch.arange(1, 128, 2)]) + 128 * h for h in range(12)])
    x, fwd, back = x.to(bf).to(dev), order.to(dev), torch.argsort(order).to(dev)
    same(f"{t} permutation", lambda: x.index_select(-1, fwd), lambda: permute(x, fwd))
    same(f"{t} inverse permutation", lambda: x.index_select(-1, back), lambda: permute(x, back))
    same(f"{t} base + permutation", lambda: base + x.index_select(-1, fwd), lambda: permute(x, fwd, base))
    del x, base
    # lora_down on all cores
    for k, r in ((16384, 32), (6144, 32), (6144, 64), (6144, 128)):
        x, a = rnd(1, t, k), rnd(r, k, k=0.01, dt=f32)
        same(f"{t} down projection {k}->{r}", lambda: lora_down(x, a), lambda: lora_down(x, a, True))
    del x, a
    # adding the adapter dX to the base dX
    for name, out, k, turned in (("to_out", 6144, 6144, False), ("ff.down", 6144, 16384, False), ("to_out stored transposed", 6144, 6144, True), ("ff.down stored transposed", 6144, 16384, True)):
        auto.CHOICE.clear()  # choose again for each storage direction
        w, x, a, g, dh = frozen(out, k, turned), rnd(1, t, k), rnd(32, k, k=0.01, dt=f32), rnd(1, t, out, k=1e-3), rnd(1, t, 32, k=1e-2, dt=f32)
        same(f"{t} LoRA dX {name}", lambda: g @ w + lora_down_bwd(dh, x, a, (True, False))[0], lambda: lora_dx(g, dh, x, a, w))
        lost += [f"{t} {name} {k}: {v}" for k, v in auto.CHOICE.items() if not isinstance(v, int)]
        if name.startswith("ff.down"):
            acc = rnd(1, t, k, k=1e-3)
            p, q = (g @ w + acc).cpu(), gemm_add(g, w, acc).cpu()
            want = (g[0, :256].cpu().double() @ w.cpu().double() + acc[0, :256].cpu().double())  # first 256 tokens only
            e, off, n = [err(v[0, :256], want) for v in (p, q)], (p != q).sum().item(), n + 1
            print(f"REUSE {t} LoKr dX {name}: {ms(lambda: g @ w + acc):.3f} -> {ms(lambda: gemm_add(g, w, acc)):.3f} ms, different elements {off}/{p.numel()}, error against fp64 stock {e[0]:.6e} candidate {e[1]:.6e}", flush=True)
            if off > p.numel() * 1e-5 or not e[1] <= e[0] * 1.0002:
                bad.append(f"{t} LoKr dX {name}")
            lost += [f"{t} {name} {k}: {v}" for k, v in auto.CHOICE.items() if not isinstance(v, int)]
            del acc
        del w, x, a, g, dh
    # LoKr forward without writing Z
    eye = lambda m: torch.eye(m).repeat_interleave(32, 0).to(dev)
    up, mask = eye(8), torch.eye(32).repeat(8, 8).to(dev)
    for name, s, r in (("q, gate, to_out", 768, 768), ("k, v", 768, 192), ("ff.down", 2048, 768)):
        x, w1, w2, b = rnd(1, t, 8 * s).requires_grad_(), rnd(8, 8, k=0.3, dt=f32).requires_grad_(), rnd(r, s, k=0.01, dt=f32).requires_grad_(), rnd(1, t, 8 * r)
        f = lambda drop: LoKrTile.apply(x, w1, w2.t(), False, up, up, mask, True, b, drop)
        same(f"{t} LoKr first forward {name}", lambda: f(False).detach(), lambda: f(True).detach())
        n += 1
        try:
            f(True).sum().backward()
            bad.append(f"{name}: a backward on a dropped Z does not stop")
        except RuntimeError as e:
            if "Z that was not saved" not in str(e):
                raise
        del x, w1, w2, b
    # frozen linear layer: forward and dX, and the same for the recomputation, which returns the kept output
    for name, out, k, turned in (("q", 6144, 6144, False), ("k, stored transposed", 1536, 6144, True)):
        x, w, g = rnd(1, t, k), frozen(out, k, turned), rnd(1, t, out, k=1e-3)
        kept, stock = F.linear(x, w), lambda: grad(lambda v: F.linear(v, w), x, g)
        same(f"{t} frozen linear {name}", stock, lambda: grad(lambda v: BaseLinear.apply(v, w), x, g), 3)
        same(f"{t} frozen linear {name}, recomputed", stock, lambda: grad(lambda v: KeptLinear.apply(v, w, kept), x, g), 3)
        del x, w, g, kept
    # backward of the slice that drops the text tokens
    x, g = rnd(1, t, 6144), rnd(1, t - 64, 6144)
    same(f"{t} slice forward + backward", lambda: grad(lambda v: v[:, 64:], x, g), lambda: grad(lambda v: DropHead.apply(v, 64), x, g), 3)
    del x, g
picks = {" ".join(map(str, k)): v for k, v in auto.CHOICE.items()}
lost += [k for k, v in picks.items() if not isinstance(v, int)]
print("chosen layouts", picks)
print("checks", n, "failed", len(bad) + len(lost), bad, lost)
sys.exit(bool(bad or lost))
