"""Tunes the plans of the LoKr GEMMs (the values do not change). FACTOR=16 python tune_lokr.py TOKENS [S,R ...] (default factor 8)"""
import os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30"); os.environ["KTT_GEMM"] = "1"; os.environ["P150A_TUNED"] = "0"
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch, p150a_kernels as pk
from p150a_kernels import lokr as L, ops, tune
from p150a_kernels.autograd import lokr_sizes
dev = kohakutt.device(0); torch.set_grad_enabled(False); bf, f32 = torch.bfloat16, torch.float32; T, F = int(sys.argv[1]), int(os.environ.get("FACTOR", 8))
def r(*s, dt=bf): return torch.randn(*s).to(dt).to(dev)
def go(name, f):
    f(); a, b, k, n = tune.tune(f, ops.LAST[0], top=5); print("TUNE %d %s | %.3f -> %.3f ms (%+.1f%%) candidates %d %s" % (T, name, a, b, 100 * (b / a - 1), n, k), flush=True)
for S, R, *P in [tuple(map(int, v.split(","))) for v in sys.argv[2:]] or ((768, 768), (768, 768, 1), (768, 2048), (2048, 768)):
    x, G, w1, w2t = r(1, T, F * S), r(1, T, F * R), r(F, F, dt=f32), (r(S, R, dt=f32) if P else r(R, S, dt=f32).t()); way = lokr_sizes.plan(w1, w2t, x); kf, kr = way.kb, way.kb_back
    if S < R:
        z = L.mix(x, w1); go(f"S{S} R{R} fwd U@w2T", lambda **k: L.mm_mix(z, w2t, q=F, out_shape=G.shape, kb=kf, **k))
        for sv in (True, False): go(f"S{S} R{R} dX mix save{sv}", lambda **k: L.mm_mix(G, w2t.t(), w1, q=F, flip=True, out_shape=x.shape, kb=kr, save_z=sv, **k))
    else:
        for sv in (True, False): go(f"S{S} R{R} fwd mix save{sv}", lambda **k: L.mm_mix(x, w2t, w1, q=F, out_shape=G.shape, kb=kf, save_z=sv, **k))
        u = L.mix(G, w1, flip=True); go(f"S{S} R{R} dX U@w2", lambda **k: L.mm_mix(u, w2t.t(), q=F, out_shape=x.shape, kb=kr, **k))
