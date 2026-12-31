"""The calls whose answers cpu_requests.py keeps: every kernel function with right and wrong arguments, on tensors without values.
A family has some right calls and a list of changes. Each call is made as it is, with every change, and with every two of them, so that the order of the checks shows too."""
import copy
import itertools

import torch

from p150a_kernels import core, ops
from p150a_kernels.ops import attention_ring, elementwise, lokr, lora, norm, retile

BF, FP, B8, I32 = "bf16", "fp32", "bfp8", "int32"
GRIDS = ((11, 10), (12, 10), (13, 10))


def T(shape, kind=BF, turned=False):
    """A tensor without values. turned: a view of the transposed storage."""
    t = torch.empty(shape[::-1] if turned else shape, dtype={BF: torch.bfloat16, FP: torch.float32, B8: torch.float8_e4m3fn, I32: torch.int32}[kind], device="meta")
    return t.t() if turned else t


def decide(call, grid):
    """What a call would start on this grid, or the kind of the exception."""
    try:
        with torch.no_grad():
            made = core.describe(call, card=("blackhole", *grid, 1343488))
    except Exception as e:  # noqa: BLE001
        return type(e).__name__
    return [[p.name, p.text, [[*t.shape, {torch.bfloat16: BF, torch.float32: FP}[t.dtype]] for t in p.outputs]] for p in made]


# ---- the calls. A family: name -> (function of the arguments, right calls, changes)
def put(**new):
    return lambda a: a.update(copy.deepcopy(new))


def dim(name, at, value):
    """Another size in one place of a shape."""
    def change(a):
        s = list(a[name][0])
        s[at] = value
        a[name] = (s, *a[name][1:])
    change.label = f"{name}[{at}]={value}"
    return change


def like(name, kind):
    change = lambda a: a.update({name: (a[name][0], kind, *a[name][2:])})
    change.label = f"{name} {kind}"
    return change


def shape(name, *sizes):
    change = lambda a: a.update({name: (list(sizes), *a[name][1:])})
    change.label = f"{name}={sizes}"
    return change


def to(name, value):
    change = put(**{name: value})
    change.label = f"{name}={value}"
    return change


def do(label, f):
    f.label = label
    return f


def formats(*names):
    return [like(n, k) for n in names for k in (BF, FP, B8, I32)]


FAMILY = {}
types = {None: None, BF: torch.bfloat16, FP: torch.float32, I32: torch.int32}


def family(name, call, right, changes):
    FAMILY[name] = call, right, changes


family("retile", lambda x, sizes, out: retile.retile(T(*x), sizes, types[out]), [dict(x=(list(a), k), sizes=b, out=o) for a, b in (((1, 64, 256), (2, 64, 128)), ((1, 4160, 6144), (130, 32, 6144)), ((1, 1, 512, 32), (64, 256))) for k in (BF, FP) for o in (BF, FP)],
       [*formats("x"), to("out", I32), *[to("sizes", v) for v in ((64, 256), (4, 32, 128), (16384,), (1, 63, 256), (0, 64), (1, 1024, 16), (-64, -256))], dim("x", -2, 63), dim("x", 0, 0), dim("x", -1, 16), shape("x", 16384), shape("x", 1 << 25, 1 << 25)])

# rotate, add_cast. Asked directly: what the kernels refuse, rotate() and add() compute with the stock operations
family("rotate", lambda x, cos, sin, sizes: core.call("rotate", T(*x), T(*cos), T(*sin), sizes),
       [dict(x=([1, 64, 256], BF), cos=([128, 128], FP), sin=([128, 128], FP), sizes=(128, 128)), dict(x=([4160 * 2, 128], BF), cos=([8320, 128], FP), sin=([8320, 128], FP), sizes=(1, 4160, 256))],
       [*formats("x", "cos", "sin"), dim("x", -2, 96), dim("x", -2, 63), dim("x", -1, 192), dim("x", -1, 0), dim("cos", -1, 64), dim("cos", -2, 32), dim("sin", -2, 32), shape("cos", 1, 128, 128),
        to("sizes", (1, 64, 256)), to("sizes", (64, 128)), to("sizes", (128, 64)), to("sizes", (128 * 128,)), to("sizes", (0, 128)), to("sizes", (96, 130))])
family("add_cast", lambda y, d: core.call("add_cast", T(*y), T(*d)), [dict(y=([1, 64, 256], BF), d=([1, 64, 256], FP)), dict(y=([4160, 6144], BF), d=([4160, 6144], FP)), dict(y=([32, 32], BF), d=([32, 32], FP))],
       [*formats("y", "d"), dim("y", -1, 250), dim("y", -2, 63), dim("d", -2, 32), dim("y", 0, 0), dim("d", 0, 0), dim("d", -1, 250), dim("d", -2, 63), shape("y", 1024), shape("d", 1024)])

# elementwise
sizes = lambda *s: [dict(zip("abc", itertools.repeat((list(s), BF))), need=(True, True), way=None, block=0)]
tensors = [*formats("a", "b"), dim("a", -1, 250), dim("b", -1, 250), dim("b", -2, 32), dim("a", -2, 63), shape("a", 4096), shape("b", 4096), dim("a", 0, 0), dim("b", 0, 0)]
layout = [to("way", w) for w in (0, 1, 2, -1)] + [to("block", b) for b in (1, 4, 16, 40, 64, 1 << 20, -1)]
needs = [to("need", n) for n in ((True, False), (False, True), (False, False))]
SIZES = [c for s in ([1, 64, 256], [4160, 6144], [2, 3, 40, 100], [32, 32], [1, 4160, 16384]) for c in sizes(*s)]
for name in ("silu_bwd", "swiglu", "gate"):
    family(name, lambda a, b, c, need, way, block, f=getattr(elementwise, name): f(T(*a), T(*b), way=way, block=block), SIZES, tensors + layout)
for name in ("swiglu_bwd", "gate_bwd"):
    family(name, lambda a, b, c, need, way, block, f=getattr(elementwise, name): f(T(*a), T(*b), T(*c), need, way=way, block=block), SIZES, tensors + formats("c") + layout + needs)
rows = [dict(h=(list(s), BF), z=(list(s), BF), v=([*[1] * (len(s) - 1), s[-1]], BF), w=([*[1] * (len(s) - 1), s[-1]], BF), way=None, block=0, shift=True, step=0)
        for s in ([1, 64, 6144], [4160, 6144], [2, 3, 64, 100], [32, 32], [1, 1, 128, 1536], [1, 4160, 16384], [1, 4160, 512])]
vectors = [*formats("h", "z", "v"), dim("v", -1, 32), dim("v", 0, 2), dim("h", -2, 40), dim("z", -2, 40), dim("h", -1, 100), dim("z", -1, 100), dim("h", 0, 2), dim("z", 0, 2), dim("h", 0, 0), dim("z", 0, 0), shape("v", 6144), shape("h", 6144), shape("z", 6144)]
family("gated_add", lambda h, z, v, w, way, block, **_: elementwise.gated_add(T(*h), T(*v), T(*z), way=way, block=block), rows, vectors + layout)
family("modulate", lambda h, z, v, w, way, block, **_: elementwise.modulate(T(*h), T(*v), T(*w), way=way, block=block), rows, vectors + formats("w") + [dim("w", -1, 32)] + layout)
family("scale_bwd", lambda h, z, v, shift, step, **_: elementwise.scale_bwd(T(*h), T(*z), T(*v), shift, step=step), rows, vectors + [to("shift", False)] + [to("step", s) for s in (1, 4, 100, 5000, -1)])
halves = [dict(d=([*s[:-1], s[-1] // 2], BF), x=(list(s), BF), up=25.0, gate=4.0) for s in ([1, 64, 256], [4160, 32768], [2, 3, 40, 128], [32, 64])]
constants = [to(n, v) for n in ("up", "gate") for v in (0.0, -1.0, 0.1, 2.0**-60, 2.0**-61, 2.0**60, 2.0**61, float("nan"), float("inf"))]
half = [*formats("x"), dim("x", -1, 96), dim("x", -1, 192), dim("x", -2, 63), dim("x", 0, 0), shape("x", 128), shape("x", 1 << 20, 1 << 20, 64), shape("x", 1 << 16, 1 << 16, 1 << 11)]
family("situ", lambda x, up, gate, d: elementwise.situ(T(*x), up, gate), halves, half + constants)
family("situ_bwd", lambda x, up, gate, d: elementwise.situ_bwd(T(*d), T(*x), up, gate), halves, half + constants + formats("d") + [dim("d", -1, 256), dim("d", -2, 32), shape("d", 64)])
heads = [dict(x=(list(s), BF), d=(list(s), BF), w=([128], BF), cos=([s[-2], 64], FP), sin=([s[-2], 64], FP), eps=1e-6) for s in ([1, 64, 256], [4160, 6144], [1, 1, 32, 128], [1, 1088, 5120])]
norms = [*formats("x", "w", "cos", "sin"), dim("x", -1, 192), dim("x", -2, 63), dim("x", -2, 96), dim("x", 0, 0), dim("x", 0, 2), shape("x", 128), dim("w", 0, 64), shape("w", 1, 128), dim("cos", -1, 128), dim("cos", -2, 96), dim("sin", -2, 96), shape("cos", 1, 64, 64),
         *[to("eps", v) for v in (0.0, 1e-5, -1.0, float("nan"), float("inf"))], shape("x", 1 << 20, 1 << 20)]
family("norm_rotate", lambda x, w, cos, sin, eps, d: norm.norm_rotate(T(*x), T(*w), T(*cos), T(*sin), eps), heads, norms)
family("norm_rotate_bwd", lambda x, w, cos, sin, eps, d: norm.norm_rotate_bwd(T(*d), T(*x), T(*w), T(*cos), T(*sin), eps), heads, norms + formats("d") + [dim("d", -1, 128), dim("d", -2, 32)])

# gemm
options = lambda fidelity, kb, plan, grid, one_d, out: dict(fidelity=fidelity, plan=plan, grid=grid, one_d=one_d, out_dtype=types[out], **({} if kb is None else dict(kb=kb)))
plain = dict(fidelity=None, kb=0, plan=None, grid=None, one_d=-1, out=None)
choices = [*[to("fidelity", v) for v in ("LoFi", "HiFi2", "HiFi3", "HiFi4")], *[to("kb", v) for v in (1, 3, 4, 12, 16, 1000, -1)], *[to("grid", v) for v in ((1, 1), (5, 3), (20, 20), (4, 0))], to("one_d", 0), to("one_d", 1), to("out", BF), to("out", FP), to("out", I32),
           *[to("plan", v) for v in ((1, 1, 2, 2, 1, 1), (13, 18, 1, 1, 1, 3), (2, 2, 8, 200, 2, 2), (4, 4, 4, 100, 3, 2), (1, 4, 1, 1, 1, 4), (0, 0, 0, 0, 1, 4), (0, 0, 0, 0, 1, 1), (100, 100, 9, 99, 1, 1), (100, 100, 0, 99, 1, 1), (4, 4, 4, -1, 1, 1))]]
where = {**plain, "mapping": "concat"}
tuned = [(6144, 6144, 4), (6144, 1536, 16), (6144, 16384, 4), (16384, 6144, 4)]
joined = [dict(xs=[([1, 64, 64], BF)], w=([64, 96], BF), **where), dict(xs=[([2, 3, 40, 64], FP), ([2, 3, 40, 32], FP)], w=([96, 33], FP, True), **where), dict(xs=[([1, 4160, 6144], BF)], w=([6144, 6144], B8), **{**where, "kb": 4}),
          dict(xs=[([4160, 1536], BF), ([4160, 1536], BF)], w=([3072, 3072], BF), **where), dict(xs=[([1, 5000, 128], BF)], w=([128, 32], BF), **where)]


def first(change, name="xs"):
    """A change of the first tensor of a list."""
    def f(a):
        one = {"t": a[name][0]}
        change(one)
        a[name] = [one["t"], *a[name][1:]]
    f.label = f"{name}.{change.label}"
    return f


xs = [first(c) for c in (*formats("t"), dim("t", -1, 50), dim("t", -1, 96), dim("t", -2, 96), dim("t", 0, 0), dim("t", -1, 0), shape("t", 64))]
ws = [*formats("w"), dim("w", 0, 128), dim("w", 1, 0), dim("w", 1, 31), shape("w", 1, 64, 96), do("w turned", lambda a: a.update(w=(*a["w"][:2], True)))]
order = [to("mapping", v) for v in ("head_merge", [1, 0], [0, 1], [2, 1, 0], [0, 0, 1], [1, 0, 2], [-1, 0], "other")]
turn = lambda x, w, mapping, **o: ops.tile_map_gemm([T(*v) for v in x], T(*w), mapping=mapping, **options(**o))
family("tile_map_gemm", lambda xs, w, mapping, **o: turn(xs, w, mapping, **o), joined, [*xs, *ws, *order, *choices, do("no inputs", lambda a: a.update(xs=[])), do("one x more", lambda a: a["xs"].append(([1, 64, 32], BF)))])
family("tile_map_gemm_heads", lambda xs, w, mapping, **o: turn(xs, w, mapping, **o),
       [dict(xs=[([1, 48, 4160, 128], BF)], w=([6144, 6144], B8), **{**where, "mapping": "head_merge", "kb": 4}), dict(xs=[([2, 3, 50, 64], FP)], w=([192, 64], FP), **{**where, "mapping": "head_merge"})], [*xs, *ws, *order, *choices])
turned_table = [dict(xs=[([1, 64, 32 * k], BF)], w=([32 * k, 64], BF), **{**where, "mapping": [(i * 7) % k for i in range(k)]}) for k in (5, 200, 201)]
family("tile_map_gemm_order", lambda xs, w, mapping, **o: turn(xs, w, mapping, **o), turned_table, [*xs, *ws, *choices])
family("tile_map_gemm_tuned", lambda t, k, n, form, two, **o: ops.tile_map_gemm(T([1, t, k]), T([k, n], form, two), **options(**o)),
       [dict(t=t, k=k, n=n, form=B8, two=False, **{**plain, "kb": kb}) for k, n, kb in tuned for t in (32, 544, 1088, 1120, 2000, 4128, 4160, 4192, 8000, 16384)], choices)

pairs = dict(xs=[([1, 64, 64], BF), ([1, 64, 32], FP)], ws=[([64, 96], BF), ([32, 96], FP)], rounds=None, direct=False, kbs=None, **{**plain, "kb": None})
summed = [pairs, {**pairs, "xs": [([1, 4160, 6144], BF), ([1, 4160, 32], FP)], "ws": [([6144, 6144], B8), ([32, 6144], FP)], "rounds": [BF, FP], "kbs": [4, 1], "out": BF},
          {**pairs, "xs": [([1088, 5120], BF), ([1088, 48], FP)], "ws": [([5120, 5120], B8), ([48, 5120], FP)], "rounds": [BF, FP], "out": BF}, {**pairs, "xs": [([64, 64], BF)] * 3, "ws": [([64, 65], BF)] * 3}]
second = lambda c, n: do(f"second {n}.{c.label}", lambda a: a.update({n: [a[n][0], *(lambda one: (c(one), [one["t"]])[1])({"t": a[n][-1]}), *a[n][2:]]}))
family("sum_gemm", lambda xs, ws, rounds, direct, kbs, **o: ops.sum_gemm(list(zip([T(*x) for x in xs], [T(*w) for w in ws])), rounds=rounds and [types[r] for r in rounds], direct=direct, kbs=kbs, **options(**o)), summed,
       [*xs, *[first(c, "ws") for c in (*formats("t"), dim("t", 0, 128), dim("t", 1, 32), dim("t", 1, 0))], *[second(c, "xs") for c in (*formats("t"), dim("t", -1, 40), dim("t", -2, 32), shape("t", 64))],
        *[second(c, "ws") for c in (*formats("t"), dim("t", 0, 96), dim("t", 1, 32))], do("second w turned", lambda a: a.update(ws=[a["ws"][0], (*a["ws"][-1][:2], True), *a["ws"][2:]])),
        do("all w turned", lambda a: a.update(ws=[(*w[:2], True) for w in a["ws"]])), do("five", lambda a: a.update(xs=a["xs"][:1] * 5, ws=a["ws"][:1] * 5)), do("one", lambda a: a.update(xs=a["xs"][:1], ws=a["ws"][:1])), do("none", lambda a: a.update(xs=[], ws=[])),
        to("rounds", [BF]), to("rounds", [FP, FP]), to("rounds", [BF, BF]), to("rounds", [BF, I32]), to("direct", True), to("kbs", [4, 1, 1]), to("kbs", [0, 2, 0]), *[c for c in choices if not c.label.startswith("kb=")]])
several = [dict(x=([1, 64, 64], BF), ws=[([64, 96], BF), ([64, 33], BF)], **plain), dict(x=([1, 4160, 6144], BF), ws=[([6144, n], B8) for n in (6144, 1536, 1536, 6144)], **{**plain, "kb": 4}), dict(x=([1088, 96], FP), ws=[([96, 32], FP, True)] * 3, **plain),
           dict(x=([1, 4160, 6144], BF), ws=[([6144, 6144], B8)] * 2, **{**plain, "kb": 4}), dict(x=([1, 2112, 6144], BF), ws=[([6144, 16384], B8)] * 2, **{**plain, "kb": 4})]
family("multi_gemm", lambda x, ws, **o: ops.multi_gemm(T(*x), [T(*w) for w in ws], **options(**o)), several,
       [*formats("x"), dim("x", -1, 50), dim("x", -1, 96), dim("x", 0, 0), shape("x", 64), *[first(c, "ws") for c in (*formats("t"), dim("t", 0, 128), dim("t", 1, 0))], do("first w turned", lambda a: a.update(ws=[(*a["ws"][0][:2], True), *a["ws"][1:]])),
        do("nine", lambda a: a.update(ws=a["ws"][:1] * 9)), do("eight", lambda a: a.update(ws=a["ws"][:1] * 8)), do("none", lambda a: a.update(ws=[])), *choices])

# LoRA up, backward
ups = [dict(g=([*lead, m, n], BF), h=([*lead, m, r], FP), b=([r, n], FP), fidelity=None, block=0, scale=1.0) for lead, m, n, r in (((1,), 64, 192, 32), ((1,), 4160, 6144, 32), ((), 1088, 5120, 17), ((2, 3), 64, 64, 256), ((1,), 4160, 16384, 128))]
family("lora_up_bwd", lambda g, h, b, fidelity, block, scale: lora.lora_up_bwd(T(*g), T(*h), T(*b), fidelity=fidelity, block=block, scale=scale), ups,
       [*formats("g", "h", "b"), dim("g", -1, 160), dim("g", -2, 40), dim("h", -2, 40), dim("h", -1, 257), dim("b", 0, 257), do("rank 257", lambda a: a.update(h=([*a["h"][0][:-1], 257], FP), b=([257, a["b"][0][1]], FP))),
        do("rows 40", lambda a: a.update(g=([*a["g"][0][:-2], 40, a["g"][0][-1]], BF), h=([*a["h"][0][:-2], 40, a["h"][0][-1]], FP))), do("N 40", lambda a: a.update(g=([*a["g"][0][:-1], 40], BF), b=([a["b"][0][0], 40], FP))), dim("g", 0, 0), shape("g", 192), shape("h", 32),
        do("b turned", lambda a: a.update(b=(*a["b"][:2], True))), to("scale", 0.5), *[to("fidelity", v) for v in ("LoFi", "HiFi2", "HiFi3", "HiFi4")], *[to("block", v) for v in (1, 2, 3, 8, 1000, -1)]])
family("lora_up_bwd_separate", lambda g, h, b, fidelity, block, scale: lora.lora_up_bwd_separate(T(*g), T(*h), T(*b), fidelity=fidelity, kb=block), ups,
       [*formats("g", "h", "b"), dim("g", -1, 160), dim("g", -2, 40), dim("h", -1, 64), dim("b", 0, 64), dim("h", -2, 32), do("b turned", lambda a: a.update(b=(*a["b"][:2], True))), *[to("fidelity", v) for v in ("LoFi", "HiFi3", "HiFi4")], to("block", 4)])

# LoKr
kron = dict(w1=([8, 8], FP), q=8, flip=False, save=False, add=None, **{**plain, "out": BF})
mixed = [dict(x=([1, t, 8 * s], BF), w=([s, r], FP, turned), sizes=(1, t, 8 * r), **{**kron, "kb": kb, "save": save}) for t in (1088, 4160, 4192) for s, r, kb in ((768, 768, 12), (2048, 768, 8)) for turned in (False, True) for save in (False, True)]
mixed += [dict(x=([4, 256, 64], FP), w=([64, 32], FP), sizes=(128, 256), **kron), dict(x=([64, 96], BF), w=([32, 64], FP), sizes=(64, 128), **{**kron, "w1": ([2, 3], FP), "q": 3}), dict(x=([64, 96], BF), w=([32, 64], FP), sizes=(64, 192), **{**kron, "w1": None, "q": 3}),
          dict(x=([130, 256, 2048], FP), w=([2048, 768], FP), sizes=(1, 4160, 6144), **{**kron, "w1": None, "kb": 8}), dict(x=([1, 4160, 6144], BF), w=([6144, 6144], B8), sizes=(1, 4160, 6144), **{**kron, "w1": None, "q": 1, "kb": 16, "add": ([1, 4160, 6144], BF)}),
          dict(x=([64, 64], BF), w=([32, 64], FP), sizes=(64, 192), **{**kron, "w1": ([2, 3], FP), "q": 2, "flip": True})]
adds = [do("add", lambda a: a.update(add=(list(a["sizes"]), BF))), do("add fp32", lambda a: a.update(add=(list(a["sizes"]), FP))), do("add bfp8", lambda a: a.update(add=(list(a["sizes"]), B8))), to("add", ([64, 64], BF))]
family("mm_mix", lambda x, w, sizes, w1, q, flip, save, add, out, **o: (lambda k: (k.pop("out_dtype"), lokr.mm_mix(T(*x), T(*w), w1 and T(*w1), q=q, out_shape=sizes, flip=flip, save_z=save, addend=add and T(*add), out_dtype=types[out], **k)))(options(out=out, **o)), mixed,
       [*formats("x", "w"), to("w1", None), to("w1", ([8, 8], BF)), to("w1", ([17, 8], FP)), to("w1", ([4, 8], FP)), to("w1", ([8, 4], FP)), to("w1", ([1, 1], FP)), to("q", 1), to("q", 4), to("flip", True), to("save", True), dim("x", -1, 96), dim("x", -2, 40), dim("x", -2, 96), dim("x", 0, 0), dim("w", 0, 48),
        dim("w", 1, 48), dim("w", 0, 96), do("w turned", lambda a: a.update(w=(*a["w"][:2], True))), to("sizes", (64, 64)), *adds, *choices])
spread = [dict(x=([1, t, q * s], BF), w1=([p, q], FP), flip=False, sizes=None, out=FP, fidelity=None) for t, p, q, s in ((64, 2, 2, 64), (1088, 8, 8, 768), (4160, 8, 8, 2048), (544, 16, 16, 32), (96, 2, 3, 32))]
as_stack = lambda x, w1, flip, sizes: {"stacked": len(x[0]) == 3 and x[0][1] == w1[0][0 if flip else 1] * 32 and sizes is not None and len(sizes) != 3}  # the only sizes for which the output of a stack is given here
family("mix", lambda x, w1, flip, sizes, out, fidelity: lokr.mix(T(*x), T(*w1), flip=flip, out_shape=sizes, out_dtype=types[out], fidelity=fidelity, **as_stack(x, w1, flip, sizes)), spread,
       [*formats("x", "w1"), to("w1", ([17, 8], FP)), to("w1", ([4, 8], FP)), to("w1", ([8, 4], FP)), to("w1", ([1, 17], FP)), to("flip", True), dim("x", -1, 40), dim("x", -1, 32), dim("x", -2, 40), dim("x", 0, 0), dim("x", 0, 3), to("out", BF), to("out", I32),
        *[to("fidelity", v) for v in ("LoFi", "HiFi3", "HiFi4")], do("flat out", lambda a: a.update(sizes=(1, a["x"][0][1], a["x"][0][2] // a["w1"][0][1] * a["w1"][0][0]))), do("wide out", lambda a: a.update(sizes=(a["x"][0][1], a["x"][0][2] // a["w1"][0][1] * a["w1"][0][0]))),
        do("stacked", lambda a: a.update(x=([a["x"][0][1] // 32, a["w1"][0][1] * 32, a["x"][0][2] // a["w1"][0][1]], a["x"][1]), sizes=(a["x"][0][1], a["x"][0][2] // a["w1"][0][1] * a["w1"][0][0])))])
grams = [dict(a=(a, ka), b=(b, kb), m=m, n=n, fidelity=None, kb=0, layout=-1, out=FP) for a, ka, b, kb, m, n in (([1, 64, 64], FP, [1, 64, 96], BF, 64, 96), ([1, 4160, 32], FP, [1, 4160, 6144], BF, 32, 6144), ([130, 256, 768], FP, [1, 4160, 6144], BF, 768, 768), ([1, 1088, 256], FP, [1, 1088, 16384], BF, 256, 16384),
                                                                                                                      ([4160, 64], FP, [4160, 16384], BF, 64, 16384), ([32, 32], BF, [32, 32], BF, 32, 32))]
gram = [*formats("a", "b"), dim("a", -1, 40), dim("a", -2, 40), dim("b", -2, 40), dim("a", 0, 0), dim("b", 0, 0), *[to("fidelity", v) for v in ("LoFi", "HiFi3", "HiFi4")], *[to("kb", v) for v in (1, 4, 7, 64, -1)], *[to("layout", v) for v in (0, 1, 2, -2)]]
family("token_gram", lambda a, b, m, n, fidelity, kb, layout, out: lokr.token_gram(T(*a), T(*b), m=m, n=n, fidelity=fidelity, kb=kb, layout=layout, out_dtype=types[out]), grams, [*gram, to("m", 40), to("n", 40), to("m", 32), to("n", 32), to("out", BF), to("out", I32)])
slices = [dict(g=(g, BF), z=(z, FP), p=p, q=q, r=r, fidelity=None, kb=0, layout=-1) for g, z, p, q, r in (([1, 64, 192], [2, 64, 96], 2, 2, 96), ([1, 4160, 6144], [130, 256, 768], 8, 8, 768), ([1, 1088, 16384], [34, 256, 2048], 8, 8, 2048), ([1, 544, 512], [17, 512, 32], 16, 16, 32), ([64, 96], [64, 64], 3, 2, 32))]
rename = lambda c: do(c.label.replace("a", "g", 1).replace("b", "z", 1) if c.label[0] in "ab" else c.label, c)
family("slice_gram", lambda g, z, p, q, r, fidelity, kb, layout: lokr.slice_gram(T(*g), T(*z), p=p, q=q, r=r, fidelity=fidelity, kb=kb, layout=layout), slices,
       [*formats("g", "z"), dim("g", -1, 40), dim("g", -2, 40), dim("z", -2, 40), dim("g", 0, 0), dim("z", 0, 0), to("p", 4), to("q", 4), to("p", 1), to("r", 40), to("r", 32), to("r", 0), to("p", 20), *[to("fidelity", v) for v in ("LoFi", "HiFi3", "HiFi4")], *[to("kb", v) for v in (1, 4, 7, 64, -1)], *[to("layout", v) for v in (0, 1, 2, -2)]])
family("diagonals", lambda x, scale: lokr.diagonals(T(*x), scale), [dict(x=(list(a), FP), scale=1.0) for a in ((256, 256), (512, 512), (96, 160), (32, 32), (1024, 1024))],
       [*formats("x"), dim("x", 0, 40), dim("x", 1, 40), dim("x", 0, 0), dim("x", 1, 0), dim("x", 0, 1056), dim("x", 1, 1056), to("scale", 0.5), to("scale", 0.0), do("three dimensions", lambda a: a.update(x=([1, *a["x"][0]], a["x"][1]))), do("two matrices", lambda a: a.update(x=([2, *a["x"][0]], a["x"][1])))])
backs = [dict(g=([1, t, p * r], BF), x=([1, t, q * s], BF), w1=([p, q], FP), w=([s, r], FP, turned), fidelity=None, rows=0, half=0, suppliers=-1, out=None) for t, p, q, s, r, turned in
         ((64, 2, 2, 64, 96, False), (1088, 8, 8, 768, 768, True), (4160, 8, 8, 768, 768, False), (4160, 8, 8, 768, 192, False), (4160, 8, 8, 2048, 768, True), (4192, 16, 16, 384, 384, True), (544, 3, 5, 32, 64, False))]
family("lokr_fused", lambda g, x, w1, w, fidelity, rows, half, suppliers, out: lokr.fused_backward(T(*g), T(*x), T(*w1), T(*w), fidelity=fidelity, group_rows=rows, half=half, suppliers=suppliers, dx_dtype=types[out]), backs,
       [*formats("g", "x", "w1", "w"), dim("g", -1, 64), dim("g", -2, 32), dim("x", -1, 64), dim("x", -2, 40), dim("g", 0, 0), do("tokens 40", lambda a: a.update(g=([1, 40, a["g"][0][2]], BF), x=([1, 40, a["x"][0][2]], BF))), dim("w", 0, 32), dim("w", 1, 32), dim("w", 1, 48), to("w1", ([17, 8], FP)), to("w1", ([4, 8], FP)),
        do("w turned", lambda a: a.update(w=(*a["w"][:2], True))), to("out", FP), to("out", BF), to("out", I32), *[to("fidelity", v) for v in ("LoFi", "HiFi3", "HiFi4")], *[to("rows", v) for v in (1, 2, 5, 11, -1)], *[to("half", v) for v in (1, 2, 3, 8, -1)], *[to("suppliers", v) for v in (0, 1, 2, -2)]])

# attention
RING = [(0, 0), (1, 0), (1, 1), (0, 1)]
turns = [dict(q=([kv * share, length, d], kind), k=([kv, length, d], kind), v=([kv, length, d], kind), g=([kv * share, length, d], kind), scale=None, keys=None, rings=None, rounds=1) for kind in (FP,)
         for kv, share, length, d in ((48, 1, 4160, 128), (12, 4, 1088, 128), (40, 1, 1088, 128), (40, 1, 4160, 128), (2, 1, 128, 64), (3, 2, 333, 32), (1, 1, 65, 32), (8, 1, 16384, 128), (24, 1, 512, 64), (1, 1, 65536, 1024))]
asked = [dim("q", 0, 7), dim("k", 0, 5), dim("q", 1, 100), dim("k", 1, 100), dim("g", 1, 100), dim("v", 1, 100), dim("q", 2, 48), dim("k", 2, 48), dim("q", 0, 0), dim("k", 0, 0), shape("q", 128, 64), do("64 tokens", lambda a: a.update({n: ([a[n][0][0], 64, a[n][0][2]], *a[n][1:]) for n in "gqkv"})),
         do("width 48", lambda a: a.update({n: ([*a[n][0][:2], 48], *a[n][1:]) for n in "gqkv"})), do("one more token", lambda a: a.update({n: ([a[n][0][0], a[n][0][1] + 1, a[n][0][2]], *a[n][1:]) for n in "gqkv"})), do("keys", lambda a: a.update(keys=(a["q"][0][1], torch.bool))), to("keys", (5, torch.bool)), do("keys float", lambda a: a.update(keys=(a["q"][0][1], torch.float32))),
         *[to("scale", v) for v in (0.0, 0.5, -1.0, float("inf"), float("nan"))], to("rings", [RING]), to("rings", [RING, [(2, 0), (3, 0), (3, 1), (2, 1)]]), to("rings", [RING, RING]), to("rings", [RING[:1]]), to("rings", [[(0, 0), (40, 0), (1, 1)]]), to("rings", [RING, RING[:3]]), to("rounds", 0), to("rounds", 2), to("rounds", 9)]
mask = lambda keys: keys and torch.empty(keys[0], dtype=keys[1], device="meta")
family("attention_precise", lambda g, q, k, v, scale, keys, rings, rounds, both, fidelity, full, check: attention_ring.precise(T(*g), T(*q), T(*k), T(*v), scale, mask(keys), rings, rounds, both, fidelity, full, check),
       [dict(**a, both=True, fidelity="HiFi4", full=True, check=False) for a in turns], [*[like(n, k) for n in "gqkv" for k in (BF, B8)], *asked, to("both", False), to("full", False), to("check", True), *[to("fidelity", v) for v in ("LoFi", "HiFi2", "HiFi3")]])
half_kind = [{**{k: ((v[0], BF) if k in "gqkv" else v) for k, v in a.items()}, "out": (a["q"][0], BF), "lse": (a["q"][0][:2], FP), "fidelity": "HiFi2", "tokens": None} for a in turns]
def side(kv, tokens, d):  # noqa: E302  # the heads of a token side by side
    n = -(-tokens // 32) * 32
    return {**{k: ([n, kv, d], BF) for k in ("g", "q", "k", "v", "out")}, "lse": ([kv, n], FP), "scale": None, "keys": None, "rings": None, "rounds": 1, "fidelity": "HiFi2", "tokens": tokens}
family("attention_ordinary", lambda g, q, k, v, out, lse, scale, keys, rings, rounds, fidelity, tokens: attention_ring.ordinary(T(*g), T(*q), T(*k), T(*v), T(*out), T(*lse), scale, mask(keys), rings, rounds, fidelity, tokens),
       [*half_kind, side(48, 4160, 128), side(40, 1077, 128), side(4, 100, 64), side(12, 4097, 128)], [*[like(n, k) for n in ("g", "q", "k", "v", "out", "lse") for k in (FP, BF, B8)], *asked, dim("out", 1, 32), dim("lse", 1, 32), dim("lse", 0, 1),
        *[to("tokens", v) for v in (100, 128, 1077, 4160, 0)], do("keys of the tokens", lambda a: a.update(keys=(a["tokens"] or 7, torch.bool))), *[to("fidelity", v) for v in ("LoFi", "HiFi3", "HiFi4", None)]])


def calls(name):
    _, right, changes = FAMILY[name]
    for i, base in enumerate(right):
        for some in (*[()], *itertools.combinations(changes, 1), *itertools.combinations(changes, 2)):
            args = copy.deepcopy(base)
            try:
                for change in some:
                    change(args)
            except (IndexError, KeyError, TypeError):  # the first change left nothing for the second one
                continue
            yield " + ".join([f"{i}", *(c.label for c in some)]), args
