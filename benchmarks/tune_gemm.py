"""Tunes the plans of real shapes. python benchmarks/tune_gemm.py [tokens]"""
import os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30"); os.environ["KTT_GEMM"] = "1"; os.environ["P150A_TUNED"] = "0"
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, R + "/python")
import kohakutt, torch, p150a_kernels as pk
from p150a_kernels import ops, tune
from kohakutt.block_float import block_float_
dev = kohakutt.device(0); torch.set_grad_enabled(False); bf, f32 = torch.bfloat16, torch.float32; M = int(sys.argv[1]) if len(sys.argv) > 1 else 4160
def r(*s, dt=bf): return torch.randn(*s).to(dt).to(dev)
def W(k, n): return block_float_(r(k, n))
kb = 4 if M > 2000 else 16; KB = {6144: kb, 1536: 16, 16384: 4}; x = r(1, M, 6144); h = r(1, M, 32, dt=f32)
def go(name, f):
    f(); a, b, k, n = tune.tune(f, ops.LAST[0]); print("TUNE %s | %.3f -> %.3f ms (%+.1f%%) candidates %d %s" % (name, a, b, 100 * (b / a - 1), n, k), flush=True)
for n in (6144, 1536, 16384):
    w = W(6144, n); go(f"GEMM 6144->{n}", lambda **k: pk.tile_map_gemm(x, w, kb=KB[n], **k)); b = r(32, n, dt=f32)
    go(f"sum 6144->{n}", lambda **k: pk.sum_gemm([(x, w), (h, b)], out_dtype=bf, rounds=[bf, f32], kbs=[KB[n], 1], **k))
for ns, k0 in (((6144, 1536, 1536, 6144), kb), ((1536, 1536), 16), ((6144, 6144), kb), ((16384, 16384), 4)):
    ws = [W(6144, n) for n in ns]; go(f"group {ns}", lambda **k: pk.multi_gemm(x, ws, kb=k0, **k)); del ws
y = r(1, M, 16384); w = W(16384, 6144); go("GEMM 16384->6144", lambda **k: pk.tile_map_gemm(y, w, kb=kb, **k)); b = r(32, 6144, dt=f32)
go("sum 16384->6144", lambda **k: pk.sum_gemm([(y, w), (h, b)], out_dtype=bf, rounds=[bf, f32], kbs=[kb, 1], **k))
