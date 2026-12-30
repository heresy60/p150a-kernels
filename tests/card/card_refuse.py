"""Do the LoKr and LoRA kernels and the common API refuse invalid input before it reaches the card?"""
import os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); os.environ["KTT_GEMM"] = "1"
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch
import p150a_kernels as pk
from p150a_kernels import lokr as L, lora as LO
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
h = r(64, 128)
t = r(96, 96); y = pk.tile_map_gemm(t[32:, :64], r(64, 32)); n += 1  # sliced views (offset, stride) are accepted and copied
w2 = r(64, 32); n += 1
if not torch.equal(pk.tile_map_gemm(t[32:, :64], w2).cpu(), (t[32:, :64].contiguous() @ w2).cpu()): bad.append("view"); print("DIFF view")
# Kinds of refusal through the named requests. Every wrong shape or format is exactly Unsupported and queues nothing; a wrong call is a ValueError that is not Unsupported
from kohakutt.block_float import block_float_
from p150a_kernels.ops import elementwise as E, norm as N
from p150a_kernels.ops.retile import retile
def kinds(kernel, want, calls):
    global n
    for name, f in calls.items():
        n += 1; pk.reset_stats(); kind = None
        try: f()
        except Exception as e: kind = type(e)
        if kind is not want or pk.stats(): bad.append(f"{kernel}: {name}"); print("DIFF", kernel, name, kind, pk.stats())
i32, b8 = torch.ones(64, 64, dtype=torch.int32).to(dev), block_float_(r(128, 64)); cpu = torch.zeros(64, 128, dtype=bf)
kinds("retile", pk.Unsupported, {"shape": lambda: retile(h, [64, 64], bf), "bfp8, sliced": lambda: retile(b8[32:96], [1, 64, 64], bf), "one dimension": lambda: retile(h, [8192], bf), "a negative size": lambda: retile(h, [-64, -128], bf),
    "int32": lambda: retile(i32, [64, 64], bf), "to int32": lambda: retile(h, [64, 128], torch.int32), "on the CPU": lambda: retile(cpu, [64, 128], bf)})
kinds("add_cast", pk.Unsupported, {"format": lambda: core.call("add_cast", h, h), "bfp8": lambda: core.call("add_cast", b8, r(128, 64, dt=f32)), "second on the CPU": lambda: core.call("add_cast", h, cpu.float())})
kinds("elementwise", pk.Unsupported, {"shapes": lambda: E.silu_bwd(h, r(64, 64)), "a block whose bytes need more than 32 bits": lambda: E.silu_bwd(h, h, block=1 << 20), "bfp8, turned": lambda: E.swiglu(b8.t(), b8.t()), "second on the CPU": lambda: E.gate(h, cpu)})
kinds("situ", pk.Unsupported, {"width": lambda: E.situ(r(64, 96)), "gradient": lambda: E.situ_bwd(h, h), "format": lambda: E.situ(r(64, 128, dt=f32)), "gate": lambda: E.situ(h, gate=float("nan"))})
C, C16, X = r(64, 64, dt=f32), r(64, 64), r(1, 64, 256); W = r(128)
N.norm_rotate(X, W, C, C).cpu(); n += 1  # the right call, from which each of these differs in one thing
kinds("norm_rotate", pk.Unsupported, {"63 rows": lambda: N.norm_rotate(r(1, 63, 256), W, r(63, 64, dt=f32), r(63, 64, dt=f32)), "width": lambda: N.norm_rotate(r(1, 64, 250), W, C, C), "bf16 table": lambda: N.norm_rotate(X, W, C16, C), "table": lambda: N.norm_rotate(X, W, r(32, 64, dt=f32), C),
    "bfp8 weight": lambda: N.norm_rotate(X, block_float_(r(32, 128))[0], C, C), "gradient": lambda: N.norm_rotate_bwd(h, X, W, C, C), "eps": lambda: N.norm_rotate(X, W, C, C, float("nan"))})
from p150a_kernels import rotate as RO
kinds("rotate", ValueError, {"tables too short": lambda: RO.rotate(h, r(32, 128, dt=f32), r(32, 128, dt=f32), (64, 128)), "output": lambda: RO.rotate(h, r(64, 128, dt=f32), r(64, 128, dt=f32), (128, 128))})
kinds("elementwise", ValueError, {"formula": lambda: core.call("elementwise", "cube", [h], [], True, False, None, 0), "number of inputs": lambda: core.call("elementwise", "swiglu", [h], [], True, False, None, 0)})
print(f"checks {n} failed {len(bad)} {bad}"); sys.exit(bool(bad))
