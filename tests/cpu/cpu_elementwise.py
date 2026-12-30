"""Formulas and gradient hookup of the element-wise kernels (without a card). python cpu_elementwise.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch
from torch.nn import functional as F

from p150a_kernels.autograd import elementwise as ae
from p150a_kernels.ops import elementwise as ops
from p150a_kernels.reference import elementwise as ref

g = torch.Generator().manual_seed(23)
bad, n = [], 0


def check(name, good, note=""):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, note)


r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
u, v, G = r(4, 64, 96) * 4, r(4, 64, 96), r(4, 64, 96)
a, b = u.clone().requires_grad_(), v.clone().requires_grad_()
y = F.silu(a) * b
y.backward(G)
du, dv = ref.swiglu_bwd(G, u, v)
check("reference formula du", torch.allclose(du, a.grad, rtol=1e-12, atol=1e-14), (du - a.grad).abs().max())
check("reference formula dv", torch.equal(dv, b.grad))
check("reference formula forward", torch.equal(ref.swiglu(u, v), y.detach()))
eps = 1e-6
check("silu derivative by finite differences", torch.allclose(ref.silu_bwd(torch.ones_like(u), u), (F.silu(u + eps) - F.silu(u - eps)) / (2 * eps), atol=1e-8))

saved = ops._run
calls = []


def stand_in(pattern, tensors, need, way, block, vectors=()):  # reference formulas instead of the card. Only the call signature is the same
    calls.append((pattern, need))
    out = [ref.silu_bwd, ref.swiglu, ref.swiglu_bwd, ref.gate, ref.gate_bwd, ref.gated_add, ref.modulate][pattern](*tensors, *vectors)
    out = out if isinstance(out, tuple) else (out,)
    return [o for i, o in enumerate(out) if need >> i & 1]


ops._run = stand_in
saved_bwd, bwd_calls = ops.scale_bwd, []
ops.scale_bwd = lambda d, z, a, shift=False: bwd_calls.append(shift) or ref.scale_bwd(d, z, a, shift)
try:
    for name, f in (("SwiGLU", lambda p, q: ae.SwiGLU.apply(p, q)), ("backward only", lambda p, q: ae.SwiGLU.apply(p, q, False)), ("forward only", ae.SwiGLUForward.apply), ("silu only", lambda p, q: ae.SiLU.apply(p) * q)):
        for need in ((True, True), (True, False), (False, True)):
            p, q = u.clone().requires_grad_(need[0]), v.clone().requires_grad_(need[1])
            calls.clear()
            z = f(p, q)
            z.backward(G)
            check(f"{name} {need} output", torch.equal(z.detach(), y.detach()))
            check(f"{name} {need} du", torch.allclose(p.grad, a.grad, rtol=1e-12, atol=1e-14) if need[0] else p.grad is None)
            check(f"{name} {need} dv", torch.allclose(q.grad, b.grad, rtol=1e-12, atol=1e-14) if need[1] else q.grad is None)
            if name == "SwiGLU":
                check(f"{name} {need} only the needed gradients", calls[-1] == (ops.SWIGLU_BWD, need[0] | need[1] << 1), calls)
    kept = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t):
        ae.SwiGLU.apply(u.clone().requires_grad_(), v.clone().requires_grad_())
        ours, kept[:] = len(kept), []
        F.silu(u.clone().requires_grad_()) * v.clone().requires_grad_()
    check("number of saved tensors", ours == 2 and len(kept) == 3, (ours, len(kept)))

    # gated_add, gate, modulate: bit-identical to the autograd of the stock formula? (only dz of gate is compared by difference, because the stock version calls sigmoid_backward directly)
    h, y3, z, norm, G3 = (r(1, 512, 1024) for _ in range(5))  # modulate runs from 512 tiles on
    vec = [r(1, 1, 1024) for _ in range(3)]
    for name, ours, plain, args in (("gated_add", ae.GatedAdd.apply, lambda h, g, z: h + g * z, (h, vec[0], z)),
                                    ("gate", ae.Gate.apply, lambda y, z: y * torch.sigmoid(z), (y3, z)),
                                    ("modulate", ae.Modulate.apply, lambda a, n, b: a * n + b, (vec[1], norm, vec[2])),
                                    ("gated_add + scale_bwd", lambda *t: ae.GatedAdd.apply(*t, True), lambda h, g, z: h + g * z, (h, vec[0], z)),
                                    ("modulate + scale_bwd", lambda *t: ae.Modulate.apply(*t, True), lambda a, n, b: a * n + b, (vec[1], norm, vec[2]))):
        for off in (None, *range(len(args))):  # also with each gradient not needed in turn
            got, want, kept_n = [], [], []
            for f, out in ((ours, got), (plain, want)):
                leaf = [t.clone().requires_grad_(i != off) for i, t in enumerate(args)]
                seen = []
                with torch.autograd.graph.saved_tensors_hooks(lambda t: seen.append(t) or t, lambda t: t):
                    o = f(*leaf)
                o.backward(G3)
                out.extend([o.detach(), *(t.grad for t in leaf)])
                kept_n.append(sum(t.numel() for t in seen))
            check(f"{name} input without gradient {off}: output", torch.equal(got[0], want[0]))
            check(f"{name} input without gradient {off}: gradients", all((p is None) == (q is None) and (p is None or torch.allclose(p, q, rtol=1e-12, atol=1e-14)) for p, q in zip(got[1:], want[1:])))
            check(f"{name} input without gradient {off}: saves no more than the stock version", off is not None or kept_n[0] <= kept_n[1], kept_n)
    check("scale_bwd runs only when every gradient is needed", bwd_calls == [False, False, True], bwd_calls)  # gated_add without h still needs both of the others

    for bwd in (False, True):  # a and b broadcast to the same thing but have different shapes
        got, want = ([t.clone().requires_grad_() for t in (vec[1].view(-1), norm, vec[2])] for _ in range(2))
        ae.Modulate.apply(*got, bwd).backward(G3)
        (want[0] * want[1] + want[2]).backward(G3)
        check(f"modulate with a and b of different shapes, scale_bwd {bwd}", all(p.grad.shape == q.grad.shape and torch.allclose(p.grad, q.grad, rtol=1e-12, atol=1e-14) for p, q in zip(got, want)))

    def refuse(*_):
        raise ops.Unsupported("test")

    ops.scale_bwd = refuse
    leaf = [t.clone().requires_grad_() for t in (vec[1], norm, vec[2])]
    ae.Modulate.apply(*leaf, True).backward(G3)
    check("scale_bwd refused: stock steps", all(torch.equal(t.grad, w) for t, w in zip(leaf, (lambda p: (p[1], p[0], p[2]))(ref.scale_bwd(G3, norm, vec[1], True)))))
finally:
    ops._run, ops.scale_bwd = saved, saved_bwd
for name, args in (("format", (u, v)), ("shape", (u.bfloat16(), v.bfloat16()[:2])), ("1 dimension", (u.bfloat16()[0, 0], v.bfloat16()[0, 0]))):
    try:
        ops.swiglu(*args)
        check(f"refuses {name}", False)
    except ops.Unsupported:
        check(f"refuses {name}", True)
b16 = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)
for name, f in (("gated_add vector differs per row", lambda: ops.gated_add(b16(1, 64, 96), b16(1, 64, 96), b16(1, 64, 96))), ("gated_add scalar", lambda: ops.gated_add(b16(1, 64, 96), b16(1), b16(1, 64, 96))),
                ("modulate rows not a multiple of 32", lambda: ops.modulate(b16(1, 40, 96), b16(1, 1, 96), b16(1, 1, 96))), ("modulate format", lambda: ops.modulate(b16(1, 512, 1024).float(), b16(1, 1, 1024), b16(1, 1, 1024))),
                ("scale_bwd rows not a multiple of 32", lambda: ops.scale_bwd(b16(1, 1000, 4096), b16(1, 1000, 4096), b16(1, 1, 4096))), ("scale_bwd format", lambda: ops.scale_bwd(b16(1, 512, 4096).float(), b16(1, 512, 4096), b16(1, 1, 4096))),
                ("scale_bwd batch", lambda: ops.scale_bwd(b16(2, 512, 4096), b16(2, 512, 4096), b16(1, 1, 4096))), ("scale_bwd small tensor", lambda: ops.scale_bwd(b16(1, 32, 4096), b16(1, 32, 4096), b16(1, 1, 4096))),
                ("modulate small tensor", lambda: ops.modulate(b16(1, 480, 1024), b16(1, 1, 1024), b16(1, 1, 1024)))):
    try:
        f()
        check(f"refuses {name}", False)
    except ops.Unsupported:
        check(f"refuses {name}", True)
# The size at which a stock operation gives other bits, and the way of each formula, belong to the backend
from p150a_kernels.backends import registry  # noqa: E402
from p150a_kernels.backends.kohakutt import stock  # noqa: E402


class Other:  # a backend without such sizes and with other ways
    ELEMENTWISE_WAY = dict.fromkeys(stock.ELEMENTWISE_WAY, 0) | {"modulate": 0, "swiglu": 1}
    other_bits = staticmethod(lambda op, rows, columns: asked.append((op, rows, columns)))


asked, ran, real = [], [], (registry._active, ops.core.launch)
small = lambda: (b16(1, 64, 96), b16(1, 1, 96))
try:
    ops.core.launch = lambda op, tensors, spec, sizes, scalars: ran.append((op, spec)) or [torch.zeros(1)] * len(scalars)
    registry._active = ("kohakutt", Other)
    x, v = small()
    ops.modulate(x, v, v), ops.scale_bwd(x, x, v, True), ops.swiglu(x, x), ops.swiglu(x, x, way=0)
    check("another backend: small sizes run, with its ways", ran == [("elementwise", [6, 6, 0, 0, 1, 3]), ("scale_bwd", [2, 3, 1, 0]), ("elementwise", [1, 6, 0, 1, 1, 0]), ("elementwise", [1, 6, 0, 0, 1, 0])], ran)
    check("the backend is asked with the size in tiles", asked == [("modulate", 2, 3), ("scale_bwd", 2, 3)], asked)
finally:
    registry._active, ops.core.launch = real
from p150a_kernels.backends import kohakutt  # noqa: E402

saved_library, saved_grid = kohakutt.library, kohakutt.grid
try:
    ops.core.launch = lambda op, tensors, spec, sizes, scalars: ran.append(op) or [torch.zeros(1)] * len(scalars)
    registry._active = ("kohakutt", kohakutt)
    kohakutt.library, kohakutt.grid = (lambda: asked.append("library")), (lambda: asked.append("grid") or (11, 10))
    for op, rows, columns, refused, questions in (("modulate", 1, 511, "small", []), ("modulate", 1, 512, None, []), ("scale_bwd", 7, 73, "small", []), ("scale_bwd", 130, 55, "columns", ["library", "grid"]), ("scale_bwd", 130, 56, None, ["library", "grid"])):
        x, v = b16(1, rows * 32, columns * 32), b16(1, 1, columns * 32)
        asked.clear(), ran.clear()
        why = None
        try:
            ops.modulate(x, v, v) if op == "modulate" else ops.scale_bwd(x, x, v)
        except ops.Unsupported as e:
            why = str(e)
        check(f"Kohaku-TT: {op} {rows}x{columns} tiles", (why is None if refused is None else why and refused in why) and ran == ([] if refused else [op if op == "scale_bwd" else "elementwise"]), (why, ran))
        check(f"Kohaku-TT: {op} {rows}x{columns} tiles asks the card only if it has to, and after the library", asked == questions, asked)
finally:
    registry._active, ops.core.launch = real
    kohakutt.library, kohakutt.grid = saved_library, saved_grid
want = {("modulate", 1, 511): "small", ("modulate", 1, 512): None, ("modulate", 512, 1): None, ("scale_bwd", 7, 73): "small", ("scale_bwd", 130, 55): "columns", ("scale_bwd", 130, 56): None, ("scale_bwd", 512, 1): "columns"}
got = {k: stock.other_bits(*k, lambda: (11, 10)) for k in want}
check("Kohaku-TT: where the stock operations give other bits", all((g is None) if w is None else g and w in g for w, g in zip(want.values(), got.values())), got)
check("the limit of scale_bwd follows the grid", stock.other_bits("scale_bwd", 130, 60, lambda: (12, 10)) and not stock.other_bits("scale_bwd", 130, 61, lambda: (12, 10)))
# SiTU: [h | g] in one tensor
x = torch.cat([r(2, 64, 96) * 40, r(2, 64, 96) * 6], -1)
x[0, 0, :8] = x[0, 0, 96:104] = torch.tensor([0, -0.0, 4, -4, 25, -25, -6.75, 60], dtype=torch.float64)
d = r(2, 64, 96)


def autograd_situ(x, up, gate):
    h, g = x.chunk(2, -1)
    return (gate * torch.tanh(g / gate) * torch.sigmoid(g)) * (up * torch.tanh(h / up))


saved_situ = ops.situ, ops.situ_bwd
try:
    for up, gate in ((25.0, 4.0), (10.0, 3.0)):
        a = x.clone().requires_grad_()
        y = autograd_situ(a, up, gate)
        y.backward(d)
        check(f"situ {up} {gate}: reference forward", torch.allclose(ref.situ(x, up, gate), y.detach(), rtol=1e-12, atol=1e-14))
        check(f"situ {up} {gate}: reference backward", torch.allclose(ref.situ_bwd(d, x, up, gate), a.grad, rtol=1e-11, atol=1e-13))
        used = []
        ops.situ = lambda *t: used.append("forward") or ref.situ(*t)
        ops.situ_bwd = lambda *t: used.append("backward") or ref.situ_bwd(*t)
        for fwd in (True, False):
            for bwd in (True, False):
                for kept in (None, y.detach()):
                    used.clear()
                    b = x.clone().requires_grad_()
                    stored = []
                    with torch.autograd.graph.saved_tensors_hooks(lambda t: stored.append(t.shape) or t, lambda t: t):
                        z = ae.SiTU.apply(b, up, gate, fwd, bwd, kept)
                    z.backward(d)
                    check(f"situ {up} {gate} {fwd} {bwd} {kept is None}: gradients", torch.equal(b.grad, ref.situ_bwd(d, x, up, gate)) and torch.allclose(z, y, rtol=1e-12, atol=1e-14))
                    check(f"situ {up} {gate} {fwd} {bwd} {kept is None}: which side ran", used == ["forward"] * (fwd and kept is None) + ["backward"] * bwd, used)
                    check(f"situ {up} {gate} {fwd} {bwd} {kept is None}: saves the input only", stored == [x.shape], stored)
finally:
    ops.situ, ops.situ_bwd = saved_situ
f16 = x.bfloat16()
check("situ rounds once at the end", torch.equal(ref.situ(f16), ref.situ(f16.float()).bfloat16()))
for name, f in (("situ format", lambda: ops.situ(b16(1, 64, 128).float())), ("situ width", lambda: ops.situ(b16(1, 64, 96))), ("situ 1 dimension", lambda: ops.situ(b16(128))), ("situ empty", lambda: ops.situ(b16(0, 64, 128))),
                ("situ_bwd gradient shape", lambda: ops.situ_bwd(b16(1, 64, 128), b16(1, 64, 128))), ("situ_bwd gradient format", lambda: ops.situ_bwd(b16(1, 64, 64).float(), b16(1, 64, 128))),
                ("situ zero parameter", lambda: ops.situ(b16(1, 64, 128), 0.0)), ("situ infinite parameter", lambda: ops.situ(b16(1, 64, 128), 25.0, float("inf")))):
    try:
        f()
        check(f"refuses {name}", False)
    except ops.Unsupported:
        check(f"refuses {name}", True)
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
