"""Do the LoKr and LoRA kernels and the common API refuse invalid input before it reaches the card?"""
import os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); os.environ["KTT_GEMM"] = "1"
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch
import p150a_kernels as pk
from p150a_kernels import lokr as L, lora as LO
dev = kohakutt.device(0); bf, f32 = torch.bfloat16, torch.float32; g = torch.Generator().manual_seed(3); bad = []; n = 0
r = lambda *s, dt=bf: torch.randn(*s, generator=g).to(dt).to(dev)
def refuse(name, f):
    global n; n += 1; pk.reset_stats()
    try: f(); why = "not refused"
    except (ValueError, RuntimeError) as e: why = None
    if why or pk.stats(): bad.append(name); print("DIFF", name, why, pk.stats())
x, u, a, w = r(1, 64, 8 * 64), r(1, 64, 8 * 96), r(8, 8, dt=f32), r(64, 96, dt=f32)
refuse("13 g width", lambda: L.fused_backward(r(1, 64, 8 * 64), x, a, w)); refuse("13 token count", lambda: L.fused_backward(r(1, 96, 8 * 96), x, a, w)); refuse("13 w1 bf16", lambda: L.fused_backward(u, x, r(8, 8), w)); refuse("13 tokens 33", lambda: L.fused_backward(r(1, 33, 768), r(1, 33, 512), a, w))
refuse("3 K", lambda: L.LoKrTile.apply(r(1, 64, 8 * 96), a, w, False, None, None, None, False)); refuse("3 large w1", lambda: L.mm_mix(r(1, 64, 32 * 64), w, r(32, 32, dt=f32), q=32, out_shape=(1, 64, 32 * 96))); refuse("3 S 40", lambda: L.mm_mix(r(1, 64, 320), r(40, 96, dt=f32), a, q=8, out_shape=(1, 64, 768)))
G, H, B = r(1, 64, 192), r(1, 64, 32, dt=f32), r(32, 192, dt=f32)
refuse("5 N", lambda: LO.lora_up_bwd(r(1, 64, 160), H, B)); refuse("5 leading axis", lambda: LO.lora_up_bwd(r(1, 96, 192), H, B)); refuse("5 scale", lambda: LO.lora_up_bwd(G, H, B, scale=0.5)); refuse("5 M 40", lambda: LO.lora_up_bwd(r(1, 40, 192), r(1, 40, 32, dt=f32), B))
for m in ("strict", "auto"):
    refuse(f"16 K {m}", lambda: pk.tile_map_gemm(r(64, 64), r(96, 32), mode=m)); refuse(f"16 repeated map {m}", lambda: pk.tile_map_gemm(r(64, 64), r(64, 32), mapping=[0, 0], mode=m)); refuse(f"CPU tensor {m}", lambda: pk.tile_map_gemm(torch.zeros(64, 64), r(64, 32), mode=m)); refuse(f"1 N {m}", lambda: pk.sum_gemm([(r(64, 64), r(64, 32)), (r(64, 64), r(64, 64))], mode=m)); refuse(f"19 empty list {m}", lambda: pk.multi_gemm(r(64, 64), [], mode=m)); refuse(f"length 0 {m}", lambda: pk.tile_map_gemm(torch.zeros(0, 64).to(dev), r(64, 32), mode=m))
refuse("unknown mode", lambda: pk.tile_map_gemm(r(64, 64), r(64, 32), mode="fast"))
t = r(96, 96); y = pk.tile_map_gemm(t[32:, :64], r(64, 32)); n += 1  # sliced views (offset, stride) are accepted and copied
w2 = r(64, 32); n += 1
if not torch.equal(pk.tile_map_gemm(t[32:, :64], w2).cpu(), (t[32:, :64].contiguous() @ w2).cpu()): bad.append("view"); print("DIFF view")
print(f"checks {n} failed {len(bad)} {bad}"); sys.exit(bool(bad))
