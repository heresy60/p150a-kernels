"""The configurations handed to the common library, without a card. They are plain lists of numbers, so a mistake in one does not stop the compiler.
Every program refuses a list that is too short or too long, and the real sizes of the tuning files still find their entries. A field added to the GEMM configuration changes the keys of
those files. Without this test the entries would then just not be used: same values, lower speed, no message."""
import glob
import itertools
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, ROOT + "/python")
import torch

from p150a_kernels import core, ops
from p150a_kernels.backends import registry
from p150a_kernels.ops import attention_ring, lokr
from p150a_kernels.runtime import tune

n, bad, bf, f32 = 0, [], torch.bfloat16, torch.float32


def check(name, ok, note=""):
    global n
    n += 1
    if not ok:
        bad.append(name)
        print("FAIL", name, note, flush=True)


# ---- length. One right configuration for each program and way
library = core.ops()
up, gate, eps = 0x41C80000, 0x40800000, 0x358637BD  # 25, 4 and 1e-6 as fp32 bits
product = lambda segs: ops._spec(16, [ops._seg(4, [4], 2048, 2048)] * segs, [2], bf, fidelity="HiFi2")
ring = lambda masked: attention_ring._spec(1, 2, 1, 128, 2, 1, False, masked, 1.0, 1, False, [[(0, 0), (1, 0), (1, 1), (0, 1)]])
RIGHT = {
    "gemm": [product(1), product(2), ops._spec(4, [ops._seg(2, [1, 1], 2048, 2048, map=2, table=[1 << 24, 0])], [2, 3], bf, fidelity="HiFi2")],
    "mix": [[1, 3, 8, 8, 6, 1, 2048, 4096]],
    "contract": [[1, 1, 8, 8, 18, 6, 0, -1, 2048, 4096]],
    "lokr_fused": [[1, 3, 8, 8, 6, 24, 0, 2048, 2048, 2048, 0, 0, 1]],
    "lora_up_bwd": [[1, 3, 48, 1, 2048, 4096, 4096, 0, 0]],
    "elementwise": [[0, 8, 0, 1, 1, 0]],
    "scale_bwd": [[10, 100, 1, 0]],
    "situ": [[0, 192, 64, up, gate], [1, 192, 64, up, gate]],
    "retile": [[576, 0, 1]],
    "add_cast": [[576]],
    "rotate": [[144]],
    "norm_rotate": [[0, 36, 12, 0, eps], [1, 36, 12, 0, eps]],
    "attention_ring_bwd": [ring(False), ring(True)],
}
registered = {name for f in glob.glob(ROOT + "/cpp/ops/**/*.cpp", recursive=True) for name in re.findall(r'add_op\("(\w+)"', open(f).read())}
check("every program of the library is tested here", registered == set(RIGHT), registered ^ set(RIGHT))
for op, specs in RIGHT.items():
    for i, spec in enumerate(specs):
        for tail in ([0] * 9, *([[8, 8, 1, 0, 1, 0, 0, 0, 0]] if op == "gemm" and i == 0 else [])):
            for more in range(-1, len(tail) + 1):
                want = more in ((0, 4, 5) if op == "gemm" else (0,))  # gemm may go on with the mix (4 numbers) and then the addend (1)
                try:
                    library.explain(op, (spec + tail)[: len(spec) + more], 11, 10, core.BUDGET)
                    got = "accepted"
                except (RuntimeError, ValueError) as e:
                    got = str(e).splitlines()[0]
                check(f"{op} {i}: {more:+d} numbers", (got == "accepted") == want, got)


for grid in ((11, 10), (12, 10)):  # sizes at which a stock operation gives other bits. The common library calculates them, the backend decides (backends/kohakutt/stock.py)
    for name, spec in (("scale_bwd with 1 column", [130, 1, 1, 0]), ("scale_bwd with 48 columns", [130, 48, 1, 0]), ("scale_bwd of one tile", [1, 1, 0, 0]), ("modulate of one tile", [6, 1, 0, 1, 1, 1])):
        try:
            got = library.explain(spec=spec, op=name.split()[0].replace("modulate", "elementwise"), gx=grid[0], gy=grid[1], budget=core.BUDGET)
            check(f"{name} on {grid}: accepted", "cores" in got, got)
        except (RuntimeError, ValueError) as e:
            check(f"{name} on {grid}: accepted", False, str(e).splitlines()[0])


# ---- the tuning files. The functions that made the entries run with the same sizes, on tensors without values
class Library:
    sent = []

    def explain(self, *a):
        return "plan"

    def launch(self, op, tensors, spec, sizes, dtypes):
        Library.sent.append(list(spec))
        return [torch.empty(0)] * len(dtypes)


class Backend:
    size = None
    library, grid, fidelity = (staticmethod(f) for f in (lambda: Library(), lambda: Backend.size, lambda: "HiFi2"))


registry._active, stored = ("kohakutt", Backend), set()
core.storage_format = lambda t: "bfp8" if id(t) in stored else str(t.dtype)
ops.gemm._check = lambda xs, k_aligned=True: xs[0].shape[:-1]  # the real one refuses tensors that are not on the card
r = lambda *s, dt=bf: torch.empty(*s, dtype=dt, device="meta")


def W(k, n, keep=[]):  # noqa: B006  # the list keeps the tensors, so that no id is used twice
    keep.append(r(k, n))
    stored.add(id(keep[-1]))
    return keep[-1]


def gemm_calls(m):
    x, h, y = r(1, m, 6144), r(1, m, 32, dt=f32), r(1, m, 16384)
    for v, size, kb in ((x, 6144, 4), (x, 1536, 16), (x, 16384, 4), (y, 6144, 4)):
        yield lambda: ops.tile_map_gemm(v, W(v.shape[-1], size), kb=kb)
        yield lambda: ops.sum_gemm([(v, W(v.shape[-1], size)), (h, r(32, size, dt=f32))], out_dtype=bf, rounds=[bf, f32], kbs=[kb, 1])
    for sizes, kb in (((6144, 1536, 1536, 6144), 4), ((1536, 1536), 16), ((6144, 6144), 4), ((16384, 16384), 4)):
        yield lambda: ops.multi_gemm(x, [W(6144, size) for size in sizes], kb=kb)


def lokr_calls(t, f=8):
    w1 = r(f, f, dt=f32)
    for s, k, turned in ((768, 768, True), (768, 768, False), (768, 2048, True), (2048, 768, True)):
        x, g = r(1, t, f * s), r(1, t, f * k)
        w, kf, kb = r(k, s, dt=f32).t() if turned else r(s, k, dt=f32), *({768: 12, 2048: 8}[v] for v in (s, k))
        z, u = r(t // 32, f * 32, s, dt=f32), r(t // 32, f * 32, k, dt=f32)
        for save in (True, False):
            if s < k:
                yield lambda: lokr.mm_mix(g, w.t(), w1, q=f, flip=True, out_shape=x.shape, kb=kb, save_z=save)
            else:
                yield lambda: lokr.mm_mix(x, w, w1, q=f, out_shape=g.shape, kb=kf, save_z=save)
        yield (lambda: lokr.mm_mix(z, w, q=f, out_shape=g.shape, kb=kf)) if s < k else (lambda: lokr.mm_mix(u, w.t(), q=f, out_shape=x.shape, kb=kb))


for Backend.size in ((11, 10), (12, 10)):
    name, found = "%dx%d" % Backend.size, set()
    for call in itertools.chain(gemm_calls(4160), lokr_calls(4160)):
        Library.sent.clear()
        call()
        key, spec = tune.key(ops.LAST[0]), Library.sent[-1]
        hit = tune.TABLE.get(key)
        check(f"{name}: a tuned size finds its entry", hit is not None, key)
        if hit:
            found.add(key)
            check(f"{name}: and is queued with that plan", spec[4:10] == hit["plan"] and spec[12] == hit["one_d"], (spec, hit))
    unused = {k for k in tune.TABLE if k.startswith(name + "|")} - found
    check(f"{name}: every entry is found by a real size", not unused, unused)
print("checks", n, "failed", len(bad))
sys.exit(bool(bad))
