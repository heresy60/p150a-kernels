"""Adapter scale and large ranks on the card, against fp64. Every gradient may be off by at most as much as with the stock operations plus 2% (dW1 and dW2, which group the tokens differently: 10%).
A scale that is missing or applied twice shows up as an error of 0.5 or 1. At scale 1 the output must also have the bits of the stock operations.

python card_scale.py TOKENS [RANKS] [--scales 1,0.5] [--bits FILE]
--bits FILE: every output and gradient at scale 1. Writes FILE if it does not exist, otherwise all bits have to match it. Write it with one version of the package and compare with the next."""
import argparse
import json
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "15")
os.environ["KTT_GEMM"] = "1"
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), d) for d in ("../../python", "../regression")]
from types import SimpleNamespace

import kohakutt
import torch
from bitcompare import digest
from torch.nn import functional as F

from p150a_kernels import addcast, auto, retile
from p150a_kernels.autograd import lokr, lora
from p150a_kernels.reference.lokr import stacked

p = argparse.ArgumentParser()
p.add_argument("tokens"), p.add_argument("ranks", nargs="?", default="64,128,256"), p.add_argument("--scales", default="1,0.5,0.3"), p.add_argument("--bits")
args = p.parse_args()
dev, bad, bits = kohakutt.device(0), [], {}
gen = torch.Generator()
scaled = getattr(lora, "scaled", None)  # not in 0.3.1, which --bits can still record
bf, f32 = torch.bfloat16, torch.float32
rnd = lambda *s, by=1.0, dt=f32: (torch.randn(*s, generator=gen) * by).to(dt)


def grads(f, leaves, g):
    leaves = [v.detach().clone().requires_grad_() for v in leaves]
    y = f(*leaves)
    y.backward(g)
    return [v.cpu() for v in (y.detach(), *(v.grad for v in leaves))]


def compare(title, names, truth, stock, ours, leaves, g, scale, slack={}):
    want = grads(truth, [v.double() for v in leaves], g.double())
    on = [v.to(dev) for v in leaves]
    old, new = grads(stock, on, g.to(dev)), grads(ours, on, g.to(dev))
    err = lambda got: [((p.double() - q).norm() / q.norm()).item() for p, q in zip(got, want, strict=True)]
    a, b = err(old), err(new)
    ok = all(q <= p * slack.get(n, 1.02) + 1e-9 for n, p, q in zip(names, a, b, strict=True))
    if scale == 1:
        bits[title] = [digest(v) for v in new]
        ok = ok and torch.equal(old[0], new[0])
    bad.extend([] if ok else [title])
    print("PASS" if ok else "FAIL", title, "| fp64 error stock -> kernels", ", ".join(f"{n} {p:.2e} -> {q:.2e}" for n, p, q in zip(names, a, b)), "| bits equal", [torch.equal(p, q) for p, q in zip(old, new)], flush=True)


def times(b, scale):
    return b if scale == 1 else scaled(b, scale)


def lora_case(t, k, n, rank, scale):
    gen.manual_seed(17)  # the same input whatever ran before
    x, a, b = rnd(1, t, k, dt=bf), rnd(rank, k, by=k**-0.5), rnd(n, rank, by=0.05)
    w, g = rnd(n, k, by=0.02, dt=bf), rnd(1, t, n, by=1e-3, dt=bf)
    wd, wt, names = w.double().t(), w.to(dev), ("y", "dX", "dA", "dB")
    truth = lambda x, a, b: x @ wd + scale * (x @ a.t() @ b.t())

    def stock(x, a, b):
        d = F.linear(F.linear(x.to(f32), a), b)
        return addcast.AddCast.apply(F.linear(x, wt), d if scale == 1 else d * scale)

    ways = {"UpAdd": lambda x, a, b: lora.UpAdd.apply(F.linear(x, wt), F.linear(x.to(f32), a), times(b, scale))}
    if rank == 32:
        with torch.no_grad():
            X, H, B = x.to(dev), F.linear(x.to(dev).to(f32), a.to(dev)), b.to(dev)
            kb = auto.pick("card_scale", (t, n, k), lambda: addcast.add(F.linear(X, wt), F.linear(H, B)), lambda c: lora.summed(X, H, B, wt, c))
        if kb is None:
            bad.append(f"no bit-identical layout for the summed ways, {t} tokens")
        else:
            ways["SumUp"] = lambda x, a, b: lora.SumUp.apply(x, lora.Down.apply(x, a), times(b, scale), wt, kb, True)
            ways["SumUpDown"] = lambda x, a, b: lora.SumUpDown.apply(x, a, times(b, scale), wt, kb, True, True)
    for name, ours in ways.items():
        compare(f"LoRA {name} {t} tokens {k}->{n} rank {rank} scale {scale}", names, truth, stock, ours, (x, a, b), g, scale)


def lokr_case(t, s, r, scale, factor=8):
    gen.manual_seed(18)
    x, w1, w2 = rnd(1, t, factor * s, dt=bf), rnd(factor, factor, by=0.2), rnd(r, s, by=0.02)
    w, g = rnd(factor * r, factor * s, by=0.02, dt=bf), rnd(1, t, factor * r, by=1e-3, dt=bf)
    up, mask = torch.eye(factor).repeat_interleave(32, 0).to(dev), torch.eye(32).repeat(factor, factor).to(dev)
    wd, wt = w.double().t(), w.to(dev)

    def truth(x, w1, w2):
        return x @ wd + scale * torch.einsum("pq,rs,tqs->tpr", w1, w2, x.reshape(t, factor, s)).reshape(1, t, -1)

    given = {} if scale == 1 else {"scale": scale}
    layer = lambda w1, w2: SimpleNamespace(factor=lambda n: {"w1": w1, "w2": w2}[n], scale=scale, up_l=up, up_m=up, tile_mask=mask, rows=None, reorder=None)
    stock = lambda x, w1, w2: F.linear(x, wt) + stacked(x, w1 * scale, w2, up, up, mask, retile.Stack.apply, retile.Unstack.apply)
    ways = {"with base": lambda x, w1, w2: lokr.forward_lokr(layer(w1, w2), x, True, F.linear(x, wt), **given), "whole layer": lambda x, w1, w2: lokr.forward_lokr(layer(w1, w2), x, True, weight=wt, **given)}
    for name, ours in ways.items():
        compare(f"LoKr {name} {t} tokens {factor * s}->{factor * r} scale {scale}", ("y", "dX", "dW1", "dW2"), truth, stock, ours, (x, w1, w2), g, scale, {"dW1": 1.1, "dW2": 1.1})


for t in (int(v) for v in args.tokens.split(",")):
    for scale in (float(v) for v in args.scales.split(",")):
        lora_case(t, 6144, 6144, 32, scale)
        lokr_case(t, 768, 768, scale)
        lokr_case(t, 768, 2048, scale)  # w1 is mixed on the input side
    for rank in (int(v) for v in args.ranks.split(",") if v != "0"):
        lora_case(t, 6144, 6144, rank, 0.5)
way = {k[1:]: v for k, v in auto.CHOICE.items() if k[0] == "LoRA up backward"}
print("LoRA up backward", *(f"{k}: {v}" for k, v in way.items()), sep="\n  ")
if args.ranks != "0":  # rank 32 must keep its one program, and one of the large ranks has to need two
    ok = "two programs" in way.values() and "stock operations" not in way.values() and all(v == "one program" for k, v in way.items() if k[-5] == 32)  # (.., rank, three dtypes, contiguous)
    bad.extend([] if ok else ["ways of the up backward"])
if args.bits and not os.path.exists(args.bits):
    json.dump(bits, open(args.bits, "w"), indent=1)
    print("wrote", args.bits, len(bits))
elif args.bits:
    old = json.load(open(args.bits))
    same = [k for k in bits if old.get(k) == bits[k]]
    print("bits equal to", args.bits, len(same), "of", len(bits))
    bad.extend([f"bits differ: {k}" for k in bits.keys() | old.keys() if k not in same])
print("failed", len(bad), bad)
sys.exit(bool(bad))
