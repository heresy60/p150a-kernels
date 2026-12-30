"""Do the LoKr and LoRA kernels and the common API refuse invalid input before it reaches the card?"""
import os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); os.environ["KTT_GEMM"] = "1"
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch
import p150a_kernels as pk
from p150a_kernels import lokr as L, lora as LO
from p150a_kernels.config import SCALAR
from p150a_kernels.ops import gemm as G_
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
def start(op, tensors, spec, *outs):
    for y in core.launch(op, tensors, spec, [v for shape, _ in outs for v in (len(shape), *shape)], [SCALAR[dtype] for _, dtype in outs]): y.cpu()
def direct(name, op, tensors, spec, shape, dtype=bf, *more):
    """A program started directly with a configuration that does not fit its tensors. The library refuses it before anything reaches the card; the error comes out when the value is read. more: (shape, dtype) of further outputs."""
    global n; n += 1
    try: start(op, tensors, spec, (shape, dtype), *more); why = "not refused"
    except RuntimeError as e: why = None if "p150a_kernels:" in str(e) else str(e).splitlines()[0][:120]
    if why: bad.append(name); print("DIFF", name, why)
up, gate, eps = 0x41C80000, 0x40800000, 0x358637BD; h = r(64, 128)  # 25, 4 and 1e-6 as fp32 bits
direct("situ: width", "situ", [h], [0, 4, 1, up, gate], (64, 64)); direct("situ: tile count", "situ", [h], [0, 2, 1, up, gate], (64, 64)); direct("situ: gradient missing", "situ", [h], [1, 4, 2, up, gate], (64, 128)); direct("situ: format", "situ", [r(64, 128, dt=f32)], [0, 4, 2, up, gate], (64, 64))
direct("retile: format of the output", "retile", [h], [8, 0, 1], (64, 128)); direct("retile: one tensor more", "retile", [h, h], [8, 0, 0], (64, 128)); direct("add_cast: format", "add_cast", [h, h], [8], (64, 128)); direct("rotate: tables too short", "rotate", [h, r(32, 128, dt=f32), r(32, 128, dt=f32)], [2], (64, 128))
X, W, C = r(1, 64, 256), r(128), r(64, 64, dt=f32); full = [0, 4, 2, 0, eps]
core.launch("norm_rotate", [X, W, C, C], full, [3, 1, 64, 256], [SCALAR[bf]])[0].cpu(); n += 1  # the right call, from which each of these differs in one thing
direct("norm_rotate: heads", "norm_rotate", [X, W, C, C], [0, 4, 1, 0, eps], (1, 64, 256)); direct("norm_rotate: format of the weight", "norm_rotate", [X, W, C, C], [0, 4, 2, 1, eps], (1, 64, 256)); direct("norm_rotate: width of a table", "norm_rotate", [X, W, r(32, 128, dt=f32), C], full, (1, 64, 256))
direct("norm_rotate: width before the padding", "norm_rotate", [r(1, 64, 250), W, C, C], full, (1, 64, 256)); direct("norm_rotate: gradient missing", "norm_rotate", [X, W, C, C], [1, 4, 2, 0, eps], (1, 64, 256)); direct("norm_rotate: gradient too much", "norm_rotate", [X, W, C, C, X], full, (1, 64, 256)); direct("norm_rotate: shape of the output", "norm_rotate", [X, W, C, C], full, (128, 128)); direct("norm_rotate: bf16 table", "norm_rotate", [X, W, r(64, 64), C], full, (1, 64, 256))
start("elementwise", [h, h], [0, 8, 0, 1, 1, 0], ((64, 128), bf)); n += 1
direct("elementwise: one tensor more", "elementwise", [h, h, h], [0, 8, 0, 1, 1, 0], (64, 128)); direct("elementwise: tile count", "elementwise", [h, h], [0, 4, 0, 1, 1, 0], (64, 64))
# The product programs. First the right call, then one that differs in one thing. The configurations are too small for the tensors, never too large, so that a library that does not refuse them stays inside the tensors
gemm = lambda m, *mix: G_._spec(m, [G_._seg(2, [2], 2048, 2048)], [1], bf, fidelity="HiFi2") + list(mix)
X, W, F, V = r(64, 64), r(64, 32), r(2, 2, dt=f32), r(32, 32, dt=f32)
start("gemm", [X, W], gemm(2), ((64, 32), bf)); start("gemm", [X, W, F, r(64, 32)], gemm(2, 2, 2, 1, 0, 1), ((64, 32), bf), ((64, 32), f32)); n += 2
direct("gemm: rows", "gemm", [X, W], gemm(1), (32, 32)); direct("gemm: weight", "gemm", [X, r(96, 32)], gemm(2), (64, 32)); direct("gemm: output", "gemm", [X, W], gemm(2), (96, 32)); direct("gemm: one tensor more", "gemm", [X, W, W], gemm(2), (64, 32))
direct("gemm: addend", "gemm", [X, W, F, r(96, 32)], gemm(2, 2, 2, 1, 0, 1), (64, 32), bf, ((64, 32), f32)); direct("gemm: mix factor", "gemm", [X, W, r(32, 64, dt=f32), W], gemm(2, 2, 2, 1, 0, 1), (64, 32), bf, ((64, 32), f32)); direct("gemm: saved product", "gemm", [X, W, F, W], gemm(2, 2, 2, 1, 0, 1), (64, 32), bf, ((96, 32), f32))
S = r(1, 64, 128); start("mix", [S, F], [1, 2, 2, 2, 2, 0, 2048, 4096], ((2, 64, 64), f32)); n += 1
direct("mix: groups", "mix", [S, F], [1, 1, 2, 2, 2, 0, 2048, 4096], (1, 64, 64), f32); direct("mix: output", "mix", [S, F], [1, 2, 2, 2, 2, 0, 2048, 4096], (3, 64, 64), f32); direct("mix: factor", "mix", [S, r(64, 32, dt=f32)], [1, 2, 2, 2, 2, 0, 2048, 4096], (2, 64, 64), f32)
start("contract", [W, W], [1, 0, 1, 1, 2, 1, 0, -1, 2048, 2048], ((32, 32), f32)); n += 1
direct("contract: tokens", "contract", [W, W], [1, 0, 1, 1, 1, 1, 0, -1, 2048, 2048], (32, 32), f32); direct("contract: second input", "contract", [W, r(96, 32)], [1, 0, 1, 1, 2, 1, 0, -1, 2048, 2048], (32, 32), f32); direct("contract: output", "contract", [W, W], [1, 0, 1, 1, 2, 1, 0, -1, 2048, 2048], (64, 32), f32)
D, fused = r(1, 64, 64), lambda t: [1, t, 2, 2, 1, 1, 0, 2048, 2048, 2048, 0, 0, -1]; dX, dB = ((1, 64, 64), bf), ((32, 32), f32)
start("lokr_fused", [D, D, F, V], fused(2), dX, dB); n += 1
direct("lokr_fused: tokens", "lokr_fused", [D, D, F, V], fused(1), (1, 32, 64), bf, dB); direct("lokr_fused: w2", "lokr_fused", [D, D, F, r(64, 32, dt=f32)], fused(2), *dX, dB); direct("lokr_fused: w1", "lokr_fused", [D, D, r(64, 32, dt=f32), V], fused(2), *dX, dB); direct("lokr_fused: dW2", "lokr_fused", [D, D, F, V], fused(2), *dX, ((64, 32), f32))
H, B, up_bwd = r(1, 64, 32, dt=f32), r(32, 64, dt=f32), lambda m: [1, m, 2, 1, 2048, 4096, 4096, 0, 0]; dH, dB = ((1, 64, 32), f32), ((32, 64), f32)
start("lora_up_bwd", [D, H, B], up_bwd(2), dH, dB); n += 1
direct("lora_up_bwd: tokens", "lora_up_bwd", [D, H, B], up_bwd(1), (1, 32, 32), f32, dB); direct("lora_up_bwd: B", "lora_up_bwd", [D, H, r(32, 96, dt=f32)], up_bwd(2), *dH, dB); direct("lora_up_bwd: dH bf16", "lora_up_bwd", [D, H, B], up_bwd(2), (1, 64, 32), bf, dB); direct("lora_up_bwd: dB", "lora_up_bwd", [D, H, B], up_bwd(2), *dH, ((64, 64), f32))
# A plan that was checked for more L1 than the card has: refused by name with that plan (K block 4), not built with another K block. Then the same product runs again in the usual budget
BUDGET = core.BUDGET
wide = r(1, 64, 4096), r(4096, 1888); usual = pk.tile_map_gemm(*wide, grid=(1, 1)).cpu()
try:
    core.BUDGET = 1495000; core.ops().set_budget(core.BUDGET); core._FITS.clear(); n += 1
    try: pk.tile_map_gemm(*wide, grid=(1, 1)).cpu(); why = "not refused"
    except RuntimeError as e: why = None if all(v in str(e) for v in ("p150a_kernels: gemm", "bytes of L1", " kb 4/128 ")) else str(e).splitlines()[0][:200]
    if why: bad.append("more than L1"); print("DIFF more than L1", why)
finally: core.BUDGET = BUDGET; core.ops().set_budget(BUDGET); core._FITS.clear()
n += 1
if not torch.equal(pk.tile_map_gemm(*wide, grid=(1, 1)).cpu(), usual): bad.append("after the refusal"); print("DIFF after the refusal")
t = r(96, 96); y = pk.tile_map_gemm(t[32:, :64], r(64, 32)); n += 1  # sliced views (offset, stride) are accepted and copied
w2 = r(64, 32); n += 1
if not torch.equal(pk.tile_map_gemm(t[32:, :64], w2).cpu(), (t[32:, :64].contiguous() @ w2).cpu()): bad.append("view"); print("DIFF view")
# Kinds of refusal through the named requests. Every wrong shape or format is exactly Unsupported and queues nothing; a wrong call is a ValueError that is not Unsupported
from kohakutt.block_float import block_float_
from p150a_kernels.ops.retile import retile
i32 = torch.ones(64, 64, dtype=torch.int32).to(dev)
for name, f in {"shape": lambda: retile(h, [64, 64], bf), "bfp8, sliced": lambda: retile(block_float_(r(128, 64))[32:96], [1, 64, 64], bf), "one dimension": lambda: retile(h, [8192], bf), "a negative size": lambda: retile(h, [-64, -128], bf), "int32": lambda: retile(i32, [64, 64], bf), "to int32": lambda: retile(h, [64, 128], torch.int32)}.items():
    n += 1; pk.reset_stats(); kind = None
    try: f()
    except Exception as e: kind = type(e)
    if kind is not pk.Unsupported or pk.stats(): bad.append(f"retile: {name}"); print("DIFF retile:", name, kind, pk.stats())
n += 1; kind = None
try: core.call("plan_retile", [64, 64], "bf17", [64, 64], "bf16", "blackhole", 11, 10, core.BUDGET)
except Exception as e: kind = type(e)
if kind is not ValueError: bad.append("a wrong call"); print("DIFF a wrong call", kind)
print(f"checks {n} failed {len(bad)} {bad}"); sys.exit(bool(bad))
