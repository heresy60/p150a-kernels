"""Pairs the references (reference/) with the kernels on the same input: build(case, dev) -> (reference, strict, auto, check). Uses no model files.
Used by the selftest and bench commands and the external consumer test. Pass criteria: tile_map_gemm, sum_gemm and multi_gemm are bit-identical to the stock device operations. For lokr, lokr_fused and lora_up_bwd the error against float64
is at most 1.05 times that of the stock combination (dX of lokr_fused is bit-identical to the separate version)."""
import torch

from . import ops
from .autograd import lokr
from .reference import lokr as lokr_reference
from .reference import lora as lora_reference
from .reference.cases import DEFAULT, DT  # noqa: F401
from .reference.check import bits, errors
from .runtime.launch import tiles


def build(case, dev, seed=150, bases=None):
    g = torch.Generator().manual_seed(seed)
    if case["op"] == "lokr_fused":
        base = bases[case["base"]]
        case = {**base, "op": "lokr_fused"}
    dt = DT[case["dtype"]]
    r = lambda *s, k=1.0: (torch.randn(*s, generator=g) * k).to(dt)
    if case["op"] == "tile_map_gemm":
        if case["map"] == "head_merge":
            xs, mp = [r(case["b"], case["h"], case["t"], case["d"])], "head_merge"
            k = case["h"] * case["d"]
        else:
            xs, mp, k = [r(*case["leading"], v) for v in case["ks"]], case["map"], sum(case["ks"])
        xs, w = [x.to(dev) for x in xs], r(k, case["n"]).to(dev)
        f = lambda m: lambda: ops.tile_map_gemm(xs, w, mapping=mp, mode=m)
    elif case["op"] == "sum_gemm":
        ps = [(r(*case["leading"], k).to(dev), r(k, case["n"]).to(dev)) for k in case["ks"]]
        f = lambda m: lambda: ops.sum_gemm(ps, mode=m)
    elif case["op"] == "multi_gemm":
        x, ws = r(*case["leading"], case["k"]).to(dev), [r(case["k"], n).to(dev) for n in case["ns"]]
        f = lambda m: lambda: ops.multi_gemm(x, ws, mode=m)
    elif case["op"] == "lora_up_bwd":
        c, n, k = case["scale"], case["n"], case["rank"]
        G, H, B = r(*case["leading"], n), r(*case["leading"], k), torch.randn(k, n, generator=g)
        t = [v.to(dev) for v in (G, H, B)]
        truth = lora_reference.truth(G, H, B, c)

        def run(m):
            def go():
                up = t[0] if c == 1 else t[0] * c  # scale the incoming gradient first, like the stock version
                if m != "strict":
                    return ops.lora_up_bwd(up, t[1], t[2], mode="reference")  # bits do not match, so auto uses the stock version
                m_, more = up.shape[-2], -up.shape[-2] % 32  # pad with zero rows if not a multiple of 32
                wide = [torch.nn.functional.pad(v, (0, 0, 0, more)) if more else v for v in (up, t[1])]
                dh, db = ops.lora_up_bwd(*wide, t[2])
                return dh[..., :m_, :], db
            return go
        return run("reference"), run("strict"), run("auto"), lambda a, b: errors(truth, ("dH", "dB"), a, b)
    else:
        return build_lokr(case, dev, r, g)
    return f("reference"), f("strict"), f("auto"), bits


def build_lokr(case, dev, r, g):
    """y = scale * kron(w1, w2) x. If the token count is not a multiple of 32, zero rows are added and removed from the result."""
    (t,), (p, q), (rr, s), c, fused = case["leading"], case["a"], case["b"], case["scale"], case["op"] == "lokr_fused"
    x, up = r(t, q * s), r(t, p * rr)
    w1, w2 = torch.randn(p, q, generator=g) * 0.3, torch.randn(rr, s, generator=g) * 0.05
    full = tiles(t) * 32
    X, U, A, B = (v.to(dev) for v in (x, up, w1, w2))
    eye, mask = lokr_reference.spread, torch.eye(32).repeat(p, q).to(dev)
    truth = lokr_reference.truth(x, w1, w2, up, c)

    composed = lambda: lokr_reference.composed(X, A, B, U, c, mask)

    def ours(mcast):
        def go():
            xx, a, b = (v.detach().clone().requires_grad_() for v in (X, A, B))
            wide = torch.nn.functional.pad(xx, (0, 0, 0, full - t)) if full != t else xx
            y = lokr.LoKrTile.apply(wide, a, b.t(), False, eye(p, dev), eye(q, dev), mask, mcast)[:t] * c
            y.backward(U)
            return y.detach(), xx.grad, a.grad, b.grad
        return go

    def check(a, b):
        good, text = errors(truth, ("y", "dX", "dW1", "dW2"), composed(), b)
        if fused:
            same = torch.equal(a[1].cpu(), b[1].cpu())
            good, text = good and same, f"dX same bits as the separate version {same} | " + text
        return good, text
    return (ours(False) if fused else composed), ours(fused), (ours(False) if fused else composed), check
