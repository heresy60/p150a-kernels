"""tile_map_gemm, sum_gemm and multi_gemm at real sizes. python benchmarks/bench_gemm.py TAG tile_map_gemm,sum_gemm,multi_gemm [tokens]. A = stock combination, B = dedicated kernel."""
import json, os, re, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30"); os.environ["KTT_GEMM"] = "1"
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [R + "/python", R + "/benchmarks"]
import kohakutt, torch, p150a_kernels as pk
from p150a_kernels import addcast
from abba import abba
from kohakutt.block_float import block_float_
dev = kohakutt.device(0); g = torch.Generator().manual_seed(5); torch.set_grad_enabled(False); bf, f32 = torch.bfloat16, torch.float32
tag, which, M = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 4160
def r(*s, dt=bf, k=1.0): return (torch.randn(*s, generator=g) * k).to(dt).to(dev)
def W(k, n): return block_float_(r(k, n, k=.02))
out = {}
def run(name, a, b, reps=8):
    ya, yb = a(), b(); ya, yb = [y if isinstance(y, (tuple, list)) else (y,) for y in (ya, yb)]
    same = [torch.equal(p.cpu(), q.cpu()) for p, q in zip(ya, yb)]; del ya, yb
    out[name] = dict(abba(a, b, reps), same=same, plan=pk.stats()[-1]["plan"]); pk.reset_stats()
    o = out[name]; print("ROW %s | %.3f±%.3f -> %.3f±%.3f ms (%+.1f%%) same bits %s | %s" % (name, o["a_med"], o["a_mad"], o["b_med"], o["b_mad"], -o["cut"], all(same), o["plan"]), flush=True)
kb = 4 if M > 2000 else 16  # K blocks that KTT picks on 110 cores (tests/card/find_kb_bfp8.py). multi_gemm has one kb for the whole group, so mixing it with KV changes the KV values
KB = {6144: kb, 1536: 16}
if "tile_map_gemm" in which:
    w = W(6144, 6144); x = r(1, 48, M, 128); a, b = r(1, M, 3072), r(1, M, 3072)
    run("tile_map_gemm head merge 48x128 -> 6144", lambda: x.transpose(1, 2).flatten(2).contiguous() @ w, lambda: pk.tile_map_gemm(x, w, mapping="head_merge", kb=kb))
    run("tile_map_gemm concat 3072+3072 -> 6144", lambda: torch.cat([a, b], -1) @ w, lambda: pk.tile_map_gemm([a, b], w, kb=kb)); del x, a, b
if "sum_gemm" in which:
    x = r(1, M, 6144)
    for n in (6144, 1536):
        w, h, b = W(6144, n), r(1, M, 32, dt=f32), r(32, n, dt=f32, k=.01)
        run(f"sum_gemm base + LoRA up 6144 -> {n}", lambda: addcast.add(x @ w, h @ b), lambda: pk.sum_gemm([(x, w), (h, b)], out_dtype=bf, rounds=[bf, f32], kbs=[KB[n], 1]))
if "multi_gemm" in which:
    x = r(1, M, 6144)
    for name, ns in (("QKV+gate 6144,1536,1536,6144", (6144, 1536, 1536, 6144)), ("KV 1536,1536", (1536, 1536)), ("gate/up 16384,16384", (16384, 16384))):
        ws = [W(6144, n) for n in ns]; cat = block_float_(torch.cat([w.clone() for w in ws], 1))
        run(f"multi_gemm {name} / separate", lambda: [x @ w for w in ws], lambda: pk.multi_gemm(x, ws, kb=KB[1536] if max(ns) == 1536 else kb), 4)
        run(f"multi_gemm {name} / joined weight + split", lambda: [v.contiguous() for v in (x @ cat).split(ns, -1)], lambda: pk.multi_gemm(x, ws, kb=KB[1536] if max(ns) == 1536 else kb), 4); del ws, cat
json.dump(out, open(f"{R}/runs/bench_gemm_{tag}.json", "w"), ensure_ascii=False, indent=0)
