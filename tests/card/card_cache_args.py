"""Do two layouts that differ only in the number of arguments keep their values when run alternately (the program cache must not mix them up)? Smallest sizes, 32 to 64 tokens."""
import os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch
from p150a_kernels import lokr as L
dev = kohakutt.device(0); g = torch.Generator().manual_seed(1); torch.set_grad_enabled(False); bf = torch.bfloat16; bad = 0
for T in (64, 160):
    S = R = 192; X, G = [torch.randn(1, T, 8 * S, generator=g).to(bf).to(dev) for _ in "ab"]; w1, w2t = torch.randn(8, 8, generator=g).to(dev), torch.randn(R, S, generator=g).to(dev).t()
    ref = L.mm_mix(L.mix(G, w1, flip=True), w2t.t(), q=8, out_shape=X.shape, kb=3).cpu(); base = None
    for gr in (5, 1, 4, 2, 3, 1, 5):
        dx, dw = [v.cpu() for v in L.fused_backward(G, X, w1, w2t, group_rows=gr)]; base = dw if base is None else base
        ok = torch.equal(dx, ref) and (dw - base).norm() / base.norm() < 1e-5; bad += not ok; print("CACHE", T, "gr", gr, "PASS" if ok else "DIFF", flush=True)
print("failed", bad)
