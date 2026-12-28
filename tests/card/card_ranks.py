"""LoRA ranks on the card against fp64: the output, dX, dA and dB may be off by at most as much as with the stock operations plus 2%.
Every rank runs a first step with B = 0 and then one with B != 0, with everything the first step has remembered. At scale 1 the output must have the bits of the stock operations.
Ranks 8 and 16 come as slices of wider tensors, whose tiles hold other values in the hidden part.

python card_ranks.py TOKENS [RANKS] [--sizes K:N,K:N] [--bits FILE]     --bits: as in card_scale.py, for rank 32 at scale 1"""
import argparse
import json
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "15")
os.environ["KTT_GEMM"] = "1"
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), d) for d in ("../../python", "../regression")]
import kohakutt
import torch
from bitcompare import digest
from record import ran
from torch.nn import functional as F

from p150a_kernels import addcast, auto
from p150a_kernels.autograd import lora
from p150a_kernels.ops import gemm
from p150a_kernels.runtime import launch as core

p = argparse.ArgumentParser()
p.add_argument("tokens"), p.add_argument("ranks", nargs="?", default="8,16,32,64,96,128"), p.add_argument("--sizes", default="6144:6144"), p.add_argument("--scales", default="1,0.5,0.3333333333333333"), p.add_argument("--bits")
args = p.parse_args()
dev, bad, bits, checks = kohakutt.device(0), [], {}, 0
bf, f32 = torch.bfloat16, torch.float32
gen = torch.Generator()
rnd = lambda *s, by=1.0, dt=f32: (torch.randn(*s, generator=gen) * by).to(dt)
names = ("y", "dX", "dA", "dB")


def grads(f, leaves, g):
    leaves = [v.detach().requires_grad_() for v in leaves]
    y = f(*leaves)
    y.backward(g)
    assert all(v.grad.shape == v.shape for v in leaves)
    return [v.cpu() for v in (y.detach(), *(v.grad for v in leaves))]


def hidden(m, rows):
    """How many values other than zero are in the hidden part of the tiles of m, whose rows (or columns) are cut off within a tile: I @ m, read to the end of the tile."""
    n = m.shape[1] if rows else m.shape[0]
    seg = gemm._seg(1, [1], core.tile_bytes(eye), core.tile_bytes(m), kb=1)
    y = gemm._launch([eye, m], gemm._spec(1, [seg], [n // 32], f32, fidelity="HiFi4", w_nk=not rows), [(32, n)], f32)[0].cpu()
    r = m.shape[0 if rows else 1]
    assert torch.allclose(y[:r], (m if rows else m.t()).cpu(), rtol=1e-2, atol=1e-4), "hidden() does not read the tiles of m"
    return int((y[r:] != 0).sum())


eye = torch.eye(32, dtype=f32).to(dev)


def size(t, k, n):
    global checks
    gen.manual_seed(23)
    x, w, g = rnd(1, t, k, dt=bf), rnd(n, k, by=k**-0.5, dt=bf), rnd(1, t, n, by=1e-3, dt=bf)
    xd, gd = x[0].double(), g[0].double()
    y0, gx0 = xd @ w.double().t(), gd @ w.double()
    X, W, G = x.to(dev), w.to(dev), g.to(dev)
    for r in map(int, args.ranks.split(",")):
        wide = -r % 32 + r
        a, b = rnd(wide, k, by=k**-0.5), rnd(n, wide, by=0.05)
        A, trained = a.to(dev)[:r].contiguous(), b.to(dev)[:, :r].contiguous()
        a, b = a[:r].double(), b[:, :r].double()
        if r % 32:
            left = hidden(A, True), hidden(trained, False)
            print(f"rank {r}: values in the hidden part of A and B: {left}")
            bad.extend([] if min(left) else [f"rank {r}: the hidden part of A or B is empty, so this test shows nothing about it: {left}"])
            ran()  # hidden() has its own fidelity
        for on, off, when in ((trained * 0, b * 0, "B = 0"), (trained, b, "B != 0")):
            for scale in map(float, args.scales.split(",")):
                h, dh = xd @ a.t(), scale * (gd @ off)
                want = y0 + scale * (h @ off.t()), gx0 + dh @ a, dh.t() @ xd, scale * (gd.t() @ h)

                def stock(x, a, b):
                    d = F.linear(F.linear(x.to(f32), a), b)
                    return addcast.AddCast.apply(F.linear(x, W), d if scale == 1 else d * scale)

                tiles = lora.whole_tiles
                kb = lora.sum_layout(X, lambda: F.linear(X.to(f32), tiles(A, 0)), tiles(on, 1), W)
                if kb is None:
                    bad.append(f"no layout for rank {r}, {t} tokens {k}->{n}")
                    continue
                ways = {"UpAdd": lambda x, a, b: lora.UpAdd.apply(F.linear(x, W), F.linear(x.to(f32), a), lora.scaled(b, scale)),
                        "SumUp": lambda x, a, b: lora.SumUp.apply(x, lora.Down.apply(x, tiles(a, 0)), lora.scaled(tiles(b, 1), scale), W, kb, True),
                        "SumUpDown": lambda x, a, b: lora.SumUpDown.apply(x, tiles(a, 0), lora.scaled(tiles(b, 1), scale), W, kb, True, True)}
                err = lambda got: [((q[0] if q.dim() == 3 else q).double() - v).norm().item() / (v.norm().item() or 1) for q, v in zip(got, want, strict=True)]
                old = grads(stock, (X, A, on), G)
                limit = err(old)
                for name, way in ways.items():
                    new = grads(way, (X, A, on), G)
                    e, title = err(new), f"rank {r} scale {scale} {when} {name} {t} tokens {k}->{n}"
                    wrong = [q for q, u, v in zip(names, limit, e, strict=True) if not v <= u * 1.02 + 1e-12]
                    if scale == 1 and not torch.equal(old[0], new[0]):
                        wrong.append("bits of y")
                    if scale == 1 and r == 32:
                        bits[title] = [digest(v) for v in new]
                    checks += 1
                    bad.extend([f"{title}: {wrong}"] if wrong else [])
                    print("FAIL" if wrong else "PASS", title, "| kb", kb, "| fp64 error stock -> kernels", ", ".join(f"{q} {u:.2e} -> {v:.2e}" for q, u, v in zip(names, limit, e)), *(["|", wrong] if wrong else []), flush=True)


for t in map(int, args.tokens.split(",")):
    for s in args.sizes.split(","):
        size(t, *map(int, s.split(":")))
now, record = kohakutt.current_numerics().fidelity, ran()
print("the programs ran in", sorted(record))
if not {("gemm", now), ("lora_up_bwd", now)} <= record <= {("gemm", now), ("lora_up_bwd", now), ("contract", "HiFi4")}:  # dB of the two programs is always in HiFi4
    bad.append(f"a program did not run in {now}")
print("ways of the up backward", *(f"{k[1:]}: {v}" for k, v in auto.CHOICE.items() if k[0] == "LoRA up backward"), sep="\n  ")
if args.bits and not os.path.exists(args.bits):
    json.dump(bits, open(args.bits, "w"), indent=1)
elif args.bits:
    old = json.load(open(args.bits))
    print("rank 32 bits equal to", args.bits, sum(old.get(k) == v for k, v in bits.items()), "of", len(bits))
    bad.extend([f"bits differ: {k}" for k in bits.keys() | old.keys() if old.get(k) != bits.get(k)])
print("checks", checks, "failed", len(bad), bad)
sys.exit(bool(bad))
