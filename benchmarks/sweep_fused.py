"""Sweep of the lokr_fused layouts (group rows, slice height, supply mode). FACTOR=16 python sweep_fused.py TOKENS (default factor 8)"""
import os, sys, time
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "15")
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch
from p150a_kernels import core, lokr as L
import kohakutt.kernels as kk
F = int(os.environ.get("FACTOR", 8)); dev = kohakutt.device(0); bf = torch.bfloat16; torch.set_grad_enabled(False); gx, gy = kk.grid()
def ms(f, n=5):
    f(); f(); kohakutt.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    kohakutt.synchronize(); return (time.perf_counter() - t) * 1e3 / n
for T in [int(v) for v in sys.argv[1].split(",")]:
    for S, R in [(k // F, n // F) for k, n in ((6144, 6144), (6144, 1536), (16384, 6144))]:
        X, G, w1, w2t = torch.randn(1, T, F * S).to(bf).to(dev), torch.randn(1, T, F * R).to(bf).to(dev), torch.randn(F, F).to(dev), torch.randn(R, S).to(dev).t(); res = []
        for gr in range(1, 4):
            for qh in (8, 4, 2, 1):
                for sup in (0, 1):
                    try: p = core.ops().explain("lokr_fused", [1, T // 32, F, F, R // 32, S // 32, 0, 2048, 2048, 2048, gr, qh, sup], gx, gy, 1343488)
                    except (RuntimeError, ValueError): continue
                    res.append((ms(lambda: L.fused_backward(G, X, w1, w2t, group_rows=gr, half=qh, suppliers=sup)), gr, qh, sup, p.split("groups")[1]))
        auto = ms(lambda: L.fused_backward(G, X, w1, w2t)); print("SWEEP", T, S, R, "automatic %.3f" % auto, core.ops().explain("lokr_fused", [1, T // 32, F, F, R // 32, S // 32, 0, 2048, 2048, 2048, 0, 0, -1], gx, gy, 1343488).split("groups")[1])
        for r in sorted(res)[:3]: print("SWEEP", T, S, R, "%.3f gr %d qh %d sup %d %s" % r, flush=True)
