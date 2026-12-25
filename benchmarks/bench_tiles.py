"""The tile kernels retile, addcast and rotate against the stock operations: bits and time. No build needed. python benchmarks/bench_tiles.py [tokens]"""
import json, os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [R + "/python", R + "/benchmarks"]
import kohakutt, torch
from p150a_kernels.backends.kohakutt.tiles import addcast, retile, rotate
from abba import abba
dev = kohakutt.device(0); g = torch.Generator().manual_seed(7); torch.set_grad_enabled(False); bf, f32 = torch.bfloat16, torch.float32
M, heads, C = int(sys.argv[1]) if len(sys.argv) > 1 else 4160, 48, 6144
def r(*s, dt=bf, k=1.0): return (torch.randn(*s, generator=g) * k).to(dt)
def swap(x): return torch.cat([x[..., 64:], x[..., :64]], -1)
def error(y, exact): return ((y.cpu().double() - exact).norm() / exact.norm()).item()
out = {}
def run(name, a, b, exact=None, reps=8):
    ya, yb = a(), b(); same = torch.equal(ya.cpu(), yb.cpu())
    e = None if exact is None else (error(ya, exact), error(yb, exact)); del ya, yb
    out[name] = o = dict(abba(a, b, reps), same=same, error=e)
    print("ROW %s | %.3f±%.3f -> %.3f±%.3f ms (%+.1f%%) same bits %s%s" % (name, o["a_med"], o["a_mad"], o["b_med"], o["b_mad"], -o["cut"], same, "" if e is None else " | error against fp64 %.3e -> %.3e" % e), flush=True)
xc = r(1, M, C); x = xc.to(dev)
for m in (8, 16):
    n = C // m; h = retile.stack(x, m, f32)
    run(f"retile stack bf16 -> fp32, {C} in {m} slices", lambda: torch.cat(x.reshape(M // 32, 32, C).to(f32).chunk(m, -1), -2), lambda: retile.stack(x, m, f32))
    run(f"retile unstack fp32 -> bf16, {C} in {m} slices", lambda: torch.cat(h.chunk(m, -2), -1).to(bf).reshape(1, M, C), lambda: retile.unstack(h, m, (1, M, C), bf)); del h
for n in (C, 16384):
    yc, dc = r(1, M, n), r(1, M, n, dt=f32, k=.05); y, d = yc.to(dev), dc.to(dev)
    run(f"addcast bf16 + fp32, width {n}", lambda: y + d.to(bf), lambda: addcast.add(y, d), yc.double() + dc.double()); del y, d
a = torch.rand(M * heads, 64, generator=g) * 6.2831853; cos, sin = (torch.cat([f(a)] * 2, -1).to(dev) for f in (torch.cos, torch.sin))
xr = r(M * heads, 128).to(dev)
def stock():
    v = xr.to(f32)
    return (v * cos + swap(v) * sin).to(bf)
run(f"rotate {heads} heads x 128", stock, lambda: rotate.rotate(xr, cos, sin, xr.shape))
os.makedirs(R + "/runs", exist_ok=True); json.dump(dict(tokens=M, rows=out), open(f"{R}/runs/bench_tiles_{M}.json", "w"), indent=1)
