"""Writes down real calls of all 13 kernels as Kohaku-TT runs them: configuration, inputs and outputs, bit for bit. replay.cpp runs the same calls without Kohaku-TT, torch and Python.
Uses the package PYTHONPATH points to, on the card.   record_calls.py FOLDER
FOLDER/<call>/call.txt: "op NAME" and "spec NUMBERS", or "retile FORMAT SHAPE" for a kernel with a named request; "card CHIP COLUMNS ROWS BUDGET"; "in|out FORMAT RANK SHAPE FILE" for each tensor.
Values are row-major and little-endian, 2 bytes for bf16 and 4 for fp32. A bfp8 tensor is written as the bf16 values the card reads from it, which hold them exactly."""
import os
import shutil
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
import kohakutt
import torch
from kohakutt.block_float import block_float_

import p150a_kernels as pk
from p150a_kernels import addcast, core, lora as LO, lokr as L, rotate
from p150a_kernels.backends import registry
from p150a_kernels.config import BUDGET, HARDWARE
from p150a_kernels.ops import attention_ring as ring, elementwise as EL, norm as N
from p150a_kernels.ops.retile import retile

torch.set_grad_enabled(False)
dev, g, bf, f32 = kohakutt.device(0), torch.Generator().manual_seed(36), torch.bfloat16, torch.float32
folder, seen, done, name = sys.argv[1], set(), 0, ""
shutil.rmtree(folder, ignore_errors=True) if os.path.basename(os.path.normpath(folder)) == "replay" else os.makedirs(folder)
real_launch, real_call = core.launch, core.call


def write(op, line, inputs, outputs):
    global done
    path = f"{folder}/{done:02d}_{op}_{name.replace(' ', '_')}"
    os.makedirs(path)
    lines = [*line, f"card {HARDWARE} {core.grid_key()[0]} {core.grid_key()[1]} {BUDGET}"]
    for kind, tensors in (("in", inputs), ("out", outputs)):
        for i, t in enumerate(tensors):
            fmt = "bfp8" if core.storage_format(t) == "bfp8" else {bf: "bf16", f32: "fp32"}[t.dtype]
            t.cpu().contiguous().view(torch.int32 if t.dtype == f32 else torch.int16).numpy().tofile(f"{path}/{kind}{i}.bin")
            lines.append(f"{kind} {fmt} {t.dim()} {' '.join(map(str, t.shape))} {kind}{i}.bin")
    with open(path + "/call.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    seen.add(op)
    done += 1


def launch(op, tensors, spec, sizes, scalars):
    out = real_launch(op, tensors, spec, sizes, scalars)
    write(op, [f"op {op}", "spec " + " ".join(map(str, spec))], tensors, out)
    return out


def call(op, *args):
    out = real_call(op, *args)
    if op == "retile":
        a, sizes, dtype = args
        write(op, [f"retile {({bf: 'bf16', f32: 'fp32'})[dtype]} {' '.join(map(str, sizes))}"], [a], out)
    return out


core.launch, core.call = launch, call


def r(*s, dt=bf, k=None):
    """Random values of sizes from 1e-3 to 30, with some 0 and -0 among them. k: one size."""
    t = torch.randn(*s, generator=g) * (torch.tensor([1e-3, 1.0, 30.0])[torch.randint(3, s, generator=g)] if k is None else k)
    where = torch.randint(t.numel(), (max(2, t.numel() // 500),), generator=g)
    if t.numel() > 100:
        t.view(-1)[where[::2]], t.view(-1)[where[1::2]] = 0.0, -0.0
    return t.to(dt).to(dev)


def case(title, f):
    global name
    name = title
    return f()


x, w = r(1, 64, 128), r(128, 64)
case("concat", lambda: pk.tile_map_gemm([x[..., :96], x[..., 96:]], w))
case("permutation", lambda: pk.tile_map_gemm(x, w, mapping=[2, 0, 3, 1]))
case("head merge", lambda: pk.tile_map_gemm(r(1, 4, 64, 32), w, mapping="head_merge"))
case("sum", lambda: pk.sum_gemm([(x, w), (r(1, 64, 32, dt=f32), r(32, 64, dt=f32))], out_dtype=bf, rounds=[bf, f32]))
case("two outputs", lambda: pk.multi_gemm(x, [w, r(128, 32)]))
case("bfp8 weight", lambda: pk.tile_map_gemm(x, block_float_(r(128, 64))))
w1, w2 = r(2, 2, dt=f32, k=1), r(64, 32, dt=f32)
case("mix and Z", lambda: L.mm_mix(x, w2, w1, q=2, out_shape=(1, 64, 64), save_z=True))
case("mix and add", lambda: L.mm_mix(x, w2, w1, q=2, out_shape=(1, 64, 64), addend=r(1, 64, 64)))
u = r(1, 64, 64)
case("plain", lambda: L.mix(x, w1))
z = case("flip", lambda: L.mix(u, w1, flip=True))
case("tokens to fp32", lambda: L.token_gram(x, u, m=64, n=32))
case("tokens to bf16", lambda: L.token_gram(x, u, m=64, n=32, out_dtype=bf))
case("slices", lambda: L.slice_gram(u, z, p=2, q=2, r=32))
case("w2 as S R", lambda: L.fused_backward(u, x, w1, w2))
case("w2 as R S", lambda: L.fused_backward(u, x, w1, r(32, 64, dt=f32).t()))
for title, rank, b in (("rank 32", 32, r(32, 128, dt=f32)), ("rank 17", 17, r(17, 128, dt=f32)), ("B stored turned", 32, r(128, 32, dt=f32).t())):
    case(title, lambda: LO.lora_up_bwd(x, r(1, 64, rank, dt=f32), b))
a, b, c = (r(1, 256, 2048) for _ in range(3))
s, t = r(1, 1, 2048), r(1, 1, 2048)
case("silu bwd", lambda: EL.silu_bwd(a, b))
case("swiglu", lambda: EL.swiglu(a, b))
case("swiglu bwd", lambda: EL.swiglu_bwd(a, b, c))
case("gate", lambda: EL.gate(a, b))
case("gate bwd", lambda: EL.gate_bwd(a, b, c))
case("gated add", lambda: EL.gated_add(a, s, b))
case("modulate", lambda: EL.modulate(a, s, t))
case("without shift", lambda: EL.scale_bwd(a, b, s))
case("with shift", lambda: EL.scale_bwd(a, b, s, True))
refuses, registry.backend().other_bits = registry.backend().other_bits, lambda *size: None  # these two sizes run too, but the backend keeps them from the stock operations (backends/kohakutt/stock.py)
case("small modulate", lambda: EL.modulate(a[:, :64, :96], s[..., :96], t[..., :96]))
case("few columns", lambda: EL.scale_bwd(a[:, :, :96], b[:, :, :96], s[..., :96], True))
registry.backend().other_bits = refuses
X, D = r(1, 64, 256), r(1, 64, 256)
case("forward", lambda: EL.situ(X))
case("backward", lambda: EL.situ_bwd(D[..., :128], X))
W, C, S_ = r(128, k=1), r(64, 64, dt=f32, k=1), r(64, 64, dt=f32, k=1)
case("forward", lambda: N.norm_rotate(X, W, C, S_))
case("backward", lambda: N.norm_rotate_bwd(D, X, W, C, S_))
co, si = r(128, 128, dt=f32, k=1), r(128, 128, dt=f32, k=1)
y = case("forward", lambda: rotate.rotate(X, co, si, (128, 128)))
case("backward", lambda: rotate.rotate(y, co, si, X.shape))
y = case("forward", lambda: retile(X, [2, 64, 128], f32))
case("backward", lambda: retile(y, [1, 64, 256], bf))
case("sum", lambda: addcast.add(X, r(1, 64, 256, dt=f32)))

# attention: 128 tokens of width 64, for the one-lap kernel with the output and row statistics of a forward on the CPU
keys = torch.arange(128) % 11 > 2


def forward(q, k, v, keep):
    p = q.float().cpu() @ k.float().cpu().mT / 64 ** 0.5
    if keep is not None:
        p = p.masked_fill(~keep, -1e30)
    return (p.softmax(-1) @ v.float().cpu()).to(bf).to(dev), p.logsumexp(-1).to(dev)


for title, keep in (("two laps", None), ("two laps, hidden keys", keys)):
    t = r(4, 128, 64, dt=f32, k=1), r(4, 128, 64, dt=f32, k=1), r(2, 128, 64, dt=f32, k=1), r(2, 128, 64, dt=f32, k=1)
    case(title, lambda: ring.precise(*t, keys=None if keep is None else keep.to(dev)))
for title, keep in (("one lap", None), ("one lap, hidden keys", keys)):
    G, q, k, v = (r(4, 128, 64, k=1) for _ in range(4))
    out, lse = forward(q, k, v, keep)
    case(title, lambda: ring.ordinary(G, q, k, v, out, lse, keys=None if keep is None else keep.to(dev), fidelity="HiFi2"))
G, q, k, v = (r(96, 2, 64, k=1) for _ in range(4))
turn = lambda m: m.cpu().transpose(0, 1)
out, lse = forward(turn(q), turn(k), turn(v), torch.arange(96) < 90)
case("heads side by side", lambda: ring.ordinary(G, q, k, v, turn(out).contiguous().to(dev), lse, fidelity="HiFi2", tokens=90))
print(f"calls {done}, recorded kernels {len(seen)} / 13 {sorted(seen)}", flush=True)
sys.exit(len(seen) != 13)
