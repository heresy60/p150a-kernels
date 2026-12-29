"""Records, for each kernel, the output bits (hashes) on fixed inputs, the programs that really ran and their plans. It uses the package PYTHONPATH points to, so run it before (A) and
after (B) a change and compare with bitcompare.py. Calls no model code.   python ops_dump.py RESULT.json"""
import json
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
os.environ["KTT_GEMM"] = "1"
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import kohakutt
import torch
from bitcompare import digest
from kohakutt.block_float import block_float_

import p150a_kernels as pk
from p150a_kernels import addcast, auto, core, lokr as L, lora as LO, retile, rotate
from p150a_kernels.ops import elementwise as EL, norm as N

dev, g, bf, f32 = kohakutt.device(0), torch.Generator().manual_seed(150), torch.bfloat16, torch.float32
start, cases = time.time(), {}


def r(*s, dt=bf, k=1.0):
    return (torch.randn(*s, generator=g) * k).to(dt).to(dev)


def case(name, f, must=True):
    core.reset_stats()
    try:
        out = f()
        out = [digest(t) for t in (out if isinstance(out, (tuple, list)) else [out])]
    except (ValueError, RuntimeError) as e:
        out = [type(e).__name__, str(e).splitlines()[0][:120]]
    cases[name] = {"out": out, "programs": {s["program"]: [s["calls"], s["plan"]] for s in core.stats()}, "must_run": must}


def lokr_step(x, w1, w2t, first, mcast, up):
    def f():
        xx, a, b = x.detach().requires_grad_(), w1.detach().requires_grad_(), w2t.detach().requires_grad_()
        y = L.LoKrTile.apply(xx, a, b, first, eye, eye, mask, mcast)
        y.backward(up)
        return y, xx.grad, a.grad, b.grad
    return f


eye, mask = torch.eye(8).repeat_interleave(32, 0).to(dev), torch.eye(32).repeat(8, 8).to(dev)
for T in (96, 1088, 4160):  # token counts: small, 512, 1024
    kb = 4 if T > 2000 else 16
    with torch.no_grad():
        x, h = r(1, T, 6144), r(1, T, 32, dt=f32)
        w = {n: block_float_(r(6144, n, k=.02)) for n in (6144, 1536)}
        case(f"16 concat {T}", lambda: pk.tile_map_gemm([x[..., :3072], x[..., 3072:]], w[6144], kb=kb))
        q = r(1, 48, T, 128)
        case(f"16 head {T}", lambda: pk.tile_map_gemm(q, w[6144], mapping="head_merge", kb=kb))
        for n in (6144, 1536):
            b = r(32, n, dt=f32, k=.01)
            case(f"1 {n} {T}", lambda: pk.sum_gemm([(x, w[n]), (h, b)], out_dtype=bf, rounds=[bf, f32], kbs=[kb if n == 6144 else 16, 1]))
            case(f"5 {n} {T}", lambda: LO.lora_up_bwd(r(1, T, n), h, b))
            case(f"5 stored transposed {n} {T}", lambda: LO.lora_up_bwd(r(1, T, n), h, r(n, 32, dt=f32).t()))
        v = block_float_(r(6144, 1536, k=.02))
        case(f"19 KV {T}", lambda: pk.multi_gemm(x, [w[1536], v], kb=16))
        case(f"19 auto {T}", lambda: pk.multi_gemm(x, [w[1536], v], mode="auto"), must=False)
        case(f"16 auto {T}", lambda: pk.tile_map_gemm(q, w[6144], mapping="head_merge", mode="auto"), must=False)
        y, d = r(1, T, 6144), r(1, T, 6144, dt=f32)
        case(f"addcast {T}", lambda: addcast.add(y, d), must=False)
        case(f"retile {T}", lambda: [z := retile.stack(y, 8, f32), retile.unstack(z, 8, y.shape, bf)], must=False)
        cos, sin = r(T * 48, 128, dt=f32), r(T * 48, 128, dt=f32)
        case(f"rotate {T}", lambda: [z := rotate.rotate(x, cos, sin, (T * 48, 128)), rotate.rotate(z, cos, sin, x.shape)], must=False)
        del w, v, x, h, q, y, d, cos, sin
    for S, R in ((768, 768), (768, 192), (768, 2048), (2048, 768)):
        X, G, w1 = r(1, T, 8 * S), r(1, T, 8 * R), r(8, 8, dt=f32, k=.3)
        for stored, w2t in (("RS", r(R, S, dt=f32, k=.02).t()), ("SR", r(S, R, dt=f32, k=.02))):
            for mc in (False, True):
                case(f"{'3+13' if mc else '3'} {S}->{R} {stored} {T}", lokr_step(X, w1, w2t, S < R, mc, G))
        with torch.no_grad():
            u = L.mix(G, w1, flip=True)
            case(f"3 mix {S}->{R} {T}", lambda: [L.mix(X, w1), u])
            case(f"3 gram {S}->{R} {T}", lambda: [L.token_gram(X, u, m=S, n=R), L.slice_gram(G, L.mix(X, w1), p=8, q=8, r=S) if S == R else None])
            if S >= R:
                case(f"13 {S}->{R} {T}", lambda: L.fused_backward(G, X, w1, w2t))
    with torch.no_grad():
        for half in (2048, 8192):
            x, d = r(1, T, 2 * half, k=4), r(1, T, half)
            case(f"situ {half} {T}", lambda: [EL.situ(x), EL.situ(x, 2.7, 0.9), EL.situ_bwd(d, x), EL.situ_bwd(d, x, 2.7, 0.9)], must=False)
        for heads in (12, 48):
            x, d, w, cos, sin = r(1, T // 32 * 32, heads * 128, k=3), r(1, T // 32 * 32, heads * 128), r(128), r(T // 32 * 32, 64, dt=f32), r(T // 32 * 32, 64, dt=f32)
            case(f"norm_rotate {heads} {T}", lambda: [N.norm_rotate(x, w, cos, sin), N.norm_rotate_bwd(d, x, w, cos, sin)], must=False)
        del x, d, w, cos, sin
with torch.no_grad():
    a, w = r(64, 64), r(64, 32)
    case("refuses: K 40", lambda: pk.tile_map_gemm(r(64, 40), r(40, 32)), must=False)
    case("refuses: repeated permutation", lambda: pk.tile_map_gemm([a], w, mapping=[0, 0]), must=False)
    case("refuses: scale 0.5", lambda: LO.lora_up_bwd(r(1, 64, 192), r(1, 64, 32, dt=f32), r(32, 192, dt=f32), scale=0.5), must=False)
    case("refuses: unknown mode", lambda: pk.tile_map_gemm(a, w, mode="fast"), must=False)
env = {"package": os.path.dirname(pk.__file__), "grid": list(core.grid_key()), "auto": {str(k): v for k, v in auto.CHOICE.items()}, "fallback": dict(kohakutt.fallback_counts() or {}), "seconds": round(time.time() - start, 1)}
json.dump({"env": env, "cases": cases}, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print("cases", len(cases), "should have run a dedicated program but did not", [k for k, v in cases.items() if v["must_run"] and not v["programs"]], "|", {k: v for k, v in env.items() if k != "auto"}, flush=True)
