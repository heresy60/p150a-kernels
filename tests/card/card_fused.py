"""lokr_fused: bits of dX against the separate programs, error of dW2, time. FACTOR=16 python card_fused.py TOKENS (default factor 8)"""
import os, sys, time
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "15"); os.environ["KTT_GEMM"] = "1"
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch, p150a_kernels as pk
from p150a_kernels import lokr as L
from p150a_kernels.autograd import lokr_sizes
dev = kohakutt.device(0); g = torch.Generator().manual_seed(5); bf = torch.bfloat16; torch.set_grad_enabled(False)
rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item()
def ms(f, n=6):
    f(); f(); kohakutt.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    kohakutt.synchronize(); return (time.perf_counter() - t) * 1e3 / n
bad, F = 0, int(os.environ.get("FACTOR", 8))
for T in [int(v) for v in sys.argv[1].split(",")]:
    for S, R, tr in ((768, 768, 0), (768, 768, 1), (768, 192, 0), (2048, 768, 0), *(((480, 480, 0), (1536, 512, 0), (576, 576, 1)) if F == 8 else ())):  # the last three: R is not a multiple of 12 tiles
        S, R = S * 8 // F, R * 8 // F
        a, b = torch.randn(F, F, generator=g) * .3, torch.randn(R, S, generator=g) * .02
        x, gy = torch.randn(1, T, F * S, generator=g).to(bf), torch.randn(1, T, F * R, generator=g).to(bf); X, G, w1 = x.to(dev), gy.to(dev), a.to(dev); w2t = b.t().contiguous().to(dev) if tr else b.to(dev).t()
        kb = lokr_sizes.plan(w1, w2t, X).kb_back
        def split():
            u = L.mix(G, w1, flip=True); return L.mm_mix(u, w2t.t(), q=F, out_shape=x.shape, kb=kb), L._gram(X, u, w2t)
        dx, dw = [v.cpu() for v in split()]; true = torch.einsum("pq,tpr->tqr", a.double(), gy[0].double().unflatten(-1, (F, R))); tw = torch.einsum("tqs,tqr->sr", x[0].double().unflatten(-1, (F, S)), true); t0 = ms(split)
        for k in (dict(), dict(suppliers=1)):
            try: fx, fw = [v.cpu() for v in L.fused_backward(G, X, w1, w2t, **k)]
            except RuntimeError as e: print("FUSED", T, S, R, k, str(e)[-70:].strip()); continue
            t1 = ms(lambda: L.fused_backward(G, X, w1, w2t, **k)); ok = torch.equal(dx, fx) and rel(fw, tw) <= rel(dw, tw) * 1.02; bad += not ok
            print(f"FUSED {T} S{S} R{R} transposed{tr} {k} {'PASS' if ok else 'DIFF'} dX same bits {torch.equal(dx, fx)} dW2 f64 separate {rel(dw, tw):.3e} 13 {rel(fw, tw):.3e} | {t0:.3f} -> {t1:.3f} ms ({100 * (t1 / t0 - 1):+.0f}%) | {[v['plan'] for v in pk.stats() if v['plan'].startswith('fused')][-1]}", flush=True)
print("failed", bad)
