"""First step on the card: one core and one tile -> several K -> several cores. A position pattern checks the tile order, random values compare bits with the KTT GEMM."""
import os, sys, time
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt, torch
import p150a_kernels as pk
dev = kohakutt.device(0); g = torch.Generator().manual_seed(150); bf = torch.bfloat16
def r(*s, dt=bf): return torch.randn(*s, generator=g).to(dt)
def rel(a, b): return ((a.double() - b.double()).norm() / b.double().norm()).item()
for m, k, n, grid in ((32, 32, 32, (1, 1)), (32, 128, 64, (1, 1)), (96, 256, 160, (2, 3)), (1088, 768, 1536, None)):
    x, w = r(m, k), r(k, n); eye = torch.eye(k, n).to(bf)
    y = pk.tile_map_gemm(x.to(dev), w.to(dev), grid=grid).cpu(); p = pk.tile_map_gemm(x.to(dev), eye.to(dev), grid=grid).cpu()
    ref = (x.to(dev) @ w.to(dev)).cpu(); q = min(k, n)
    print(m, k, n, grid, "identity matrix", torch.equal(p[:, :q], x[:, :q]), "same bits as KTT", torch.equal(y, ref), "f64 error %.2e / KTT %.2e" % (rel(y, x.double() @ w.double()), rel(ref, x.double() @ w.double())), flush=True)
print([s["plan"] for s in pk.stats()][:6])
