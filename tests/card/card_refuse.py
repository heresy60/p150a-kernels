"""Do the LoKr and LoRA kernels and the common API refuse invalid input before it reaches the card?"""
import os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); os.environ["KTT_GEMM"] = "1"
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch
import p150a_kernels as pk
from p150a_kernels import lokr as L, lora as LO
from p150a_kernels.config import SCALAR
from p150a_kernels.runtime import launch as core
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
def direct(name, op, tensors, spec, shape, dtype=bf):
    """A program started directly with a configuration that does not fit its tensors. The library refuses it before anything reaches the card; the error comes out when the value is read."""
    global n; n += 1
    try: core.launch(op, tensors, spec, [len(shape), *shape], [SCALAR[dtype]])[0].cpu(); why = "not refused"
    except RuntimeError as e: why = None if "p150a_kernels:" in str(e) else str(e).splitlines()[0][:120]
    if why: bad.append(name); print("DIFF", name, why)
up, gate, eps = 0x41C80000, 0x40800000, 0x358637BD; h = r(64, 128)  # 25, 4 and 1e-6 as fp32 bits
direct("situ: width", "situ", [h], [0, 4, 1, up, gate], (64, 64)); direct("situ: tile count", "situ", [h], [0, 2, 1, up, gate], (64, 64)); direct("situ: gradient missing", "situ", [h], [1, 4, 2, up, gate], (64, 128)); direct("situ: format", "situ", [r(64, 128, dt=f32)], [0, 4, 2, up, gate], (64, 64))
direct("retile: format of the output", "retile", [h], [8, 0, 1], (64, 128)); direct("retile: one tensor more", "retile", [h, h], [8, 0, 0], (64, 128)); direct("add_cast: format", "add_cast", [h, h], [8], (64, 128)); direct("rotate: tables too short", "rotate", [h, r(32, 128, dt=f32), r(32, 128, dt=f32)], [2], (64, 128))
X, W, C = r(1, 64, 256), r(128), r(64, 64, dt=f32); full = [0, 4, 2, 0, eps]
core.launch("norm_rotate", [X, W, C, C], full, [3, 1, 64, 256], [SCALAR[bf]])[0].cpu(); n += 1  # the right call, from which each of these differs in one thing
direct("norm_rotate: heads", "norm_rotate", [X, W, C, C], [0, 4, 1, 0, eps], (1, 64, 256)); direct("norm_rotate: format of the weight", "norm_rotate", [X, W, C, C], [0, 4, 2, 1, eps], (1, 64, 256)); direct("norm_rotate: width of a table", "norm_rotate", [X, W, r(32, 128, dt=f32), C], full, (1, 64, 256))
direct("norm_rotate: width before the padding", "norm_rotate", [r(1, 64, 250), W, C, C], full, (1, 64, 256)); direct("norm_rotate: gradient missing", "norm_rotate", [X, W, C, C], [1, 4, 2, 0, eps], (1, 64, 256)); direct("norm_rotate: gradient too much", "norm_rotate", [X, W, C, C, X], full, (1, 64, 256)); direct("norm_rotate: shape of the output", "norm_rotate", [X, W, C, C], full, (128, 128)); direct("norm_rotate: bf16 table", "norm_rotate", [X, W, r(64, 64), C], full, (1, 64, 256))
t = r(96, 96); y = pk.tile_map_gemm(t[32:, :64], r(64, 32)); n += 1  # sliced views (offset, stride) are accepted and copied
w2 = r(64, 32); n += 1
if not torch.equal(pk.tile_map_gemm(t[32:, :64], w2).cpu(), (t[32:, :64].contiguous() @ w2).cpu()): bad.append("view"); print("DIFF view")
print(f"checks {n} failed {len(bad)} {bad}"); sys.exit(bool(bad))
