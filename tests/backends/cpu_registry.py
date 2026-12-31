"""Failure tests without a card. Each case runs in a new process (the backend is fixed once per process).

Does the reference work without kohakutt; are a wrong backend or missing files clear errors (no silent fallback to the stock version or the CPU);
is only the chosen backend loaded; does a different grid, format or numeric setting avoid reusing an earlier plan."""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
HEAD = """
import os, sys, importlib.abc
sys.path.insert(0, sys.argv[1])
class Block(importlib.abc.MetaPathFinder):  # acts like an environment without kohakutt; any import of it shows at once
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] == "kohakutt": raise ImportError("test: no kohakutt")
def error(f):
    try: f()
    except Exception as e: return e
    raise SystemExit("no error was raised")
"""
FAKE = """
import torch, p150a_kernels as pk
from p150a_kernels.backends import registry
class Library:  # every operation gives the outputs, (name, layout, tuning key) and why it was refused
    def __getattr__(self, name): return lambda *a: (["out"], (name, "plan", ""), "")
class Fake:
    size = (11, 10); level = "HiFi2"; DEVICE_TYPE = "tt"
    library = staticmethod(lambda: Library()); grid = classmethod(lambda c: c.size); synchronize = staticmethod(lambda: None); fidelity = classmethod(lambda c: c.level)
registry._active = ("kohakutt", Fake)
"""
CASES = {
    "the settings of the command line leave the choice of the user alone": """
import os; from p150a_kernels.backends import registry
b = registry.backend(); os.environ.pop("KTT_GEMM", None)
assert b.settings()["KTT_GEMM"] == "1" == os.environ["KTT_GEMM"]
os.environ["KTT_GEMM"] = "0"; got = b.settings(); assert got["KTT_GEMM"] == "0" == os.environ["KTT_GEMM"] and got["kohakutt"] == b.version()""",
    "a refused call keeps no tensor alive": FAKE + """
import gc, weakref
class Tight:
    def mix(self, *a): return [], ("", "", ""), "no layout fits in L1"
Fake.library = staticmethod(lambda: Tight()); from p150a_kernels import core
def call():
    big = torch.zeros(4); seen.append(weakref.ref(big))
    try: core.call("mix", big)
    except pk.Unsupported as e: assert "L1" in str(e)
seen = []
for _ in range(3): call()
gc.collect(); assert all(r() is None for r in seen), 'the refused tensors are still alive'""",
    "reference works without kohakutt": """
sys.meta_path.insert(0, Block()); import torch, p150a_kernels as pk
from p150a_kernels import lora, retile, addcast, rotate, tune
x, w = torch.randn(2, 64, 96), torch.randn(96, 32); k = dict(mode="reference")
assert torch.equal(pk.tile_map_gemm(x, w, **k), x @ w) and torch.equal(pk.multi_gemm(x, [w, w], **k)[1], x @ w)
assert torch.equal(pk.tile_map_gemm(x, w, fidelity="HiFi4", **k), x @ w) and torch.equal(pk.sum_gemm([(x, w)], fidelity="HiFi4", **k), x @ w) and torch.equal(pk.multi_gemm(x, [w], fidelity="HiFi4", **k)[0], x @ w)
lora.lora_up_bwd(torch.randn(64, 32), torch.randn(64, 8), torch.randn(8, 32), fidelity="HiFi4", **k)
assert torch.equal(pk.sum_gemm([(x, w), (x, w)], **k), x @ w + x @ w) and lora.lora_up_bwd(torch.randn(64, 32), torch.randn(64, 8), torch.randn(8, 32), **k)[1].shape == (8, 32)
y = torch.randn(1, 64, 256).bfloat16(); assert torch.equal(retile.unstack(retile.stack(y, 8, torch.float32), 8, y.shape, y.dtype), y) and addcast.add(y, y.float()).dtype == y.dtype
assert len(tune.load("blackhole")) >= 48 and "kohakutt" not in sys.modules""",
    "the reference keeps every product and the requested format": """
import torch, p150a_kernels as pk
x, w, bf = torch.randn(64, 96), torch.randn(96, 32), torch.bfloat16; k = dict(mode="reference")
for rounds in ([bf], [bf] * 3): e = error(lambda: pk.sum_gemm([(x, w), (x, w)], rounds=rounds, **k)); assert type(e) is ValueError and "rounds" in str(e), repr(e)
got = pk.multi_gemm(x, [w, w], out_dtype=bf, **k); assert len(got) == 2 and all(torch.equal(y, (x @ w).to(bf)) and y.dtype == bf for y in got)
assert pk.multi_gemm(x, [w], **k)[0].dtype == x.dtype""",
    "a sum with an fp32 part is rounded once": """
import torch, p150a_kernels as pk
from p150a_kernels import addcast
torch.manual_seed(0); bf, fp = torch.bfloat16, torch.float32; eye, parts = torch.eye(96), [torch.randn(64, 96) * 2.0 ** -i for i in range(3)]
for rounds in ([bf, fp], [fp, bf], [bf, bf, fp], [bf, fp, bf]):
    v = [t.to(d) for t, d in zip(parts, rounds)]; want = sum(t.to(fp) for t in v).to(bf)
    assert torch.equal(pk.sum_gemm([(t, eye.to(d)) for t, d in zip(v, rounds)], out_dtype=bf, rounds=rounds, mode="reference"), want), rounds
y, d = parts[0].to(bf), parts[1]; assert torch.equal(addcast.add(y, d), (y.to(fp) + d).to(bf)) and torch.equal(addcast.add(y, d.to(bf)), y + d.to(bf))""",
    "outputs of another number, format or shape are not the same": FAKE + """
from p150a_kernels import auto
from p150a_kernels.reference import check
x = torch.ones(32, dtype=torch.bfloat16); bad = {"number": (x,), "format": (x, x.float()), "shape": (x, x.view(1, 32)), "value": (x, x + 1)}
for dt in (torch.bfloat16, torch.float32):
    zero = torch.zeros(4, 32, dtype=dt); assert check.same(zero, zero.clone()) and not check.same(zero, -zero) and not check.bits(zero, -zero)[0] and check.same(-zero.t(), -zero.t().clone()), dt
    assert auto.pick("zero", (str(dt),), lambda: zero, lambda kb: zero if kb == 8 else -zero) == 8, "a block that gives the other zero was taken"
    assert not check.same(zero + torch.nan, zero + torch.nan), "NaN is never a match"
for name, y in bad.items():
    assert not check.bits((x, x), y)[0] and not check.bits(y, (x, x))[0], name
    got = auto.call(name, (32,), lambda: (x, x), lambda kb: y); assert len(got) == 2 and all(v.dtype == x.dtype and torch.equal(v, x) for v in got), name
assert check.bits((x, x), (x, x))[0] and auto.call("same", (32,), lambda: (x, x), lambda kb: (x, x, kb)[:2])[0] is x and isinstance(auto.CHOICE[auto.key_of("same", (32,))], int)
t, names = (x.double(), x.double()), ("a", "b"); assert check.errors(t, names, (x, x), (x, x))[0]
assert not check.errors(t, names, (x, x), (x,))[0] and not check.errors(t, names, (x,), (x, x))[0]""",
    "asking for the card without kohakutt": """
sys.meta_path.insert(0, Block()); import p150a_kernels as pk; from p150a_kernels import core
e = error(core.ops); assert isinstance(e, ImportError) and not isinstance(e, pk.Unsupported), repr(e)""",
    "choosing tt_crank": """
os.environ["P150A_KERNELS_BACKEND"] = "tt_crank"; import p150a_kernels as pk; from p150a_kernels import core
for f in (core.ops, core.grid_key, pk.stats, lambda: core.call("mix")):
    e = error(f); assert type(e).__name__ == "BackendError" and "tt_crank" in str(e) and not isinstance(e, pk.Unsupported), repr(e)
assert "kohakutt" not in sys.modules""",
    "unknown backend name": """
os.environ["P150A_KERNELS_BACKEND"] = "kohaku"; import p150a_kernels as pk; from p150a_kernels import core
e = error(core.ops); assert type(e).__name__ == "BackendError" and "kohaku" in str(e) and "kohakutt" in str(e), repr(e)""",
    "switching the backend after the start": """
import p150a_kernels as pk; from p150a_kernels.backends import registry
a = registry.backend(); assert registry.backend() is a and registry.name() == "kohakutt"
os.environ["P150A_KERNELS_BACKEND"] = "tt_crank"; e = error(registry.backend); assert type(e).__name__ == "BackendError" and "already started with kohakutt" in str(e), repr(e)
del os.environ["P150A_KERNELS_BACKEND"]; assert registry.backend() is a""",
    "only the chosen one of two mock backends is loaded": """
import types; from p150a_kernels.backends import registry
os.makedirs(sys.argv[2] + "/m", exist_ok=True); sys.path.insert(0, sys.argv[2] + "/m")
for n in ("mock_a", "mock_b"): open(f"{sys.argv[2]}/m/{n}.py", "w").write("NAME = __name__\\n")
registry.KNOWN = {"a": "mock_a", "b": "mock_b"}; os.environ["P150A_KERNELS_BACKEND"] = "b"
assert registry.backend().NAME == "mock_b" and "mock_a" not in sys.modules and "p150a_kernels.backends.kohakutt" not in sys.modules""",
    "a different grid, format or numeric setting makes a new plan": FAKE + """
from p150a_kernels import core, auto, ops; from p150a_kernels.backends import kohakutt; there = Fake.library = staticmethod(kohakutt.library)
bf, f32 = torch.bfloat16, torch.float32
def plan(size=(11, 10), x=bf, w=torch.float8_e4m3fn, **k):
    x, w = torch.empty(4160, 6144, dtype=x, device="meta"), torch.empty(6144, 6144, dtype=w, device="meta")
    return core.describe(ops.tile_map_gemm, x, w, kb=4, card=("blackhole", *size, 1343488), **k)[0]
base = plan(); others = [plan((12, 10)), plan(x=f32), plan(w=bf), plan(fidelity="HiFi4"), plan(out_dtype=f32)]
assert len({p.tuning for p in (base, *others)}) == 6 and len({p.name + p.text for p in (base, *others)}) == 6, (base, others)
assert plan()[:3] == base[:3], "another grid in between changed the plan"
asked = []; one = torch.ones(1)
for size, shape in (((11, 10), (64, 1088)), ((12, 10), (64, 1088)), ((11, 10), (64, 2048)), ((11, 10), (64, 1088))):
    Fake.size = size; auto.pick("t", shape, lambda: asked.append(size) or one, lambda kb: one)
assert len(asked) == 3, asked
Fake.level = "HiFi4"; auto.pick("t", (64, 1088), lambda: asked.append("HiFi4") or one, lambda kb: one); assert len(asked) == 4, asked""",
    "the current fidelity is used, a given one goes first, an untested one is refused": FAKE + """
from p150a_kernels.runtime import launch; from p150a_kernels.backends import kohakutt; Fake.library = staticmethod(kohakutt.library)
TESTED = {"gemm": ("HiFi2", "HiFi3", "HiFi4"), "lora": ("HiFi2", "HiFi4"), "lokr": ("HiFi2", "HiFi4"), "attention": ("HiFi2", "HiFi3"), "precise attention": ("HiFi4",)}
for level in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
    Fake.level = level; assert launch.fidelity() == level and launch.fidelity("HiFi2", "lora") == "HiFi2"
    for kernel, good in TESTED.items():
        assert (level in good) == (launch.refused_in(kernel, level) == "")
        for run in (lambda: launch.fidelity(None, kernel), lambda: launch.fidelity(level, kernel)):
            if level in good: assert run() == level
            else: e = error(run); assert type(e) is pk.Unsupported and level in str(e), repr(e)
e = error(lambda: launch.fidelity("hifi4")); assert type(e) is ValueError, repr(e)""",
    "the kernels take the tensors of the device type that the backend names": FAKE + """
from p150a_kernels import core, addcast, rotate, retile
class On(torch.Tensor): device = property(lambda self: type("D", (), {"type": KIND[0]})())
KIND, bf, ran = ["npu"], torch.bfloat16, []; Fake.synchronize = Fake.numerics = None
x, d, cos = torch.zeros(1, 64, 256, dtype=bf).as_subclass(On), torch.zeros(1, 64, 256).as_subclass(On), torch.zeros(128, 128).as_subclass(On)
class Records:
    def __getattr__(self, name): return lambda *a: (ran.append(name) or [x], (name, "plan", ""), "")
Fake.library = staticmethod(lambda: Records())
def all_three():
    ran.clear(); addcast.add(x, d); rotate.rotate(x, cos, cos, x.shape); retile.stack(x, 8, torch.float32); return list(ran)
assert not core.on_card(x) and all_three() == [], "a tensor of another device"
Fake.DEVICE_TYPE = "npu"; assert core.on_card(x) and all_three() == ["add_cast", "rotate", "retile"], ran""",
    "CPU tensors need no backend": """
os.environ["P150A_KERNELS_BACKEND"] = "tt_crank"; import torch, p150a_kernels as pk; from p150a_kernels import core, addcast
x = torch.zeros(1, 64, 256); assert not core.on_card(x) and addcast.add(x.bfloat16(), x).dtype == torch.bfloat16 and core.storage_format(x) == "torch.float32"
w = torch.zeros(256, 32)
for f in (lambda: pk.tile_map_gemm(x, w), lambda: pk.sum_gemm([(x, w), (x, w)]), lambda: pk.multi_gemm(x, [w])): assert isinstance(error(f), pk.Unsupported)
assert "kohakutt" not in sys.modules""",
    "a list of plans keeps no output alive": FAKE + """
from p150a_kernels import core
class Runs:
    def mix(self, *a): return [torch.zeros(2, 3)], ("name", "text", ""), ""
Fake.library = staticmethod(lambda: Runs())
with core.watch() as plans: core.call("mix")
assert plans[0].outputs[0].is_meta and plans[0].outputs[0].shape == (2, 3), plans""",
    "the stored LoKr sizes belong to the installed backend": """
from p150a_kernels import core; from p150a_kernels.autograd import lokr_sizes as L
with core.watch(("blackhole", 11, 10, 1343488)):
    assert len(L._load(L.shipped(), False)) >= 98 and set(L._version(True)) == {"backend", "version", "tt-metal", "chip", "kernels"}, L._version(True)
with core.watch(("next", 11, 10, 1343488)): assert not L._load(L.shipped(), False)""",
    "the LoKr rule by hand is only used with the versions it was checked with": """
from p150a_kernels.backends import kohakutt as K
sys.meta_path.insert(0, Block()); now = {"version": "0.1.0", "tt-metal": "v0.81.1", "chip": "blackhole"}; assert K.stock.CHECKED == now
def ask(**other):
    v = now | other; K.version, K.metal_version, K.card, K.grid = (lambda: v["version"]), (lambda: v["tt-metal"]), (lambda: (v["chip"], 11, 10, 1343488)), lambda: (11, 10)
    K._as_checked.cache_clear(); return K.lokr_by_hand(8, 8, 768, 768, False, 4160, "HiFi2")
assert ask() == {"kb": 12, "kb_back": 12, "fused": True, "supply": 1}, ask()
for other in ({"version": "0.1.1"}, {"version": "not checked"}, {"tt-metal": "v0.82.0"}, {"chip": "next"}): assert ask(**other) is None, other
def never(): raise SystemExit("asked although the size is not one of these")
K.version = K.metal_version = K.card = K.grid = never; K._as_checked.cache_clear(); assert K.lokr_by_hand(4, 4, 512, 512, False, 64, "HiFi2") is None""",
    "a given fidelity is the one of the stock operations on the card, in the reference too": FAKE + """
import contextlib; from p150a_kernels.runtime import auto
class On(torch.Tensor): device = property(lambda self: type("D", (), {"type": "tt"})())
now = [None]
@contextlib.contextmanager
def numerics(level):
    now[0] = level
    try: yield
    finally: now[0] = None
Fake.numerics = staticmethod(numerics); ask = auto.scoped(lambda *a, mode, fidelity=None: (now[0], fidelity)); x = torch.ones(32, 32); on = x.as_subclass(On)
got = {(m, w): ask(v, mode=m, fidelity="HiFi4") for m in ("reference", "auto", "strict") for w, v in (("card", on), ("pairs", [(x, on)]), ("cpu", [(x, x)]))}
want = {(m, w): ("HiFi4", None) if m == "auto" or m == "reference" and w != "cpu" else (None, "HiFi4") for m, w in got}; assert got == want, got""",
    "installations without a version file are told apart by their libraries": """
import pathlib, types; from p150a_kernels.backends import kohakutt as K
real = K.loaded_libraries(); assert [os.path.basename(p) for p in real] == ["_ktt_native.so", "_ttnncpp.so", "libtt_metal.so"], real
assert K.metal_version() == "v0.81.1", K.metal_version()
import kohakutt_native; kohakutt_native.BUNDLE = pathlib.Path(sys.argv[2] + "/clone"); os.makedirs(sys.argv[2] + "/lib")
def name(**text):
    paths = [f"{sys.argv[2]}/lib/{n}.so" for n in text]
    for p, t in zip(paths, text.values()): open(p, "w").write(t)
    K.loaded_libraries = lambda: paths; K.libraries_id.cache_clear(); return K.metal_version()
base = name(a="1", b="2"); assert name(a="1", b="2") == base and base != "not checked", base
others = [name(a="1", b="3"), name(a="0", b="2"), name(a="12", b=""), name(a="1")]; assert len({base, *others}) == 5, (base, others)""",
    "the linear backward is the one of the backend": FAKE + """
from p150a_kernels.autograd import kept; from p150a_kernels import lora
class On(torch.Tensor): device = property(lambda self: type("D", (), {"type": "tt"})())
seen = []; Fake.linear_backward = staticmethod(lambda x, g, w, need: seen.append(need) or (torch.ones(2, 32, 64) if need[0] else None, torch.ones(32, 64) if need[1] else None, None)); Fake.storage_format = staticmethod(lambda t: "bf16")
given = []; answer = Fake.linear_backward; Fake.linear_backward = staticmethod(lambda x, g, w, need: given.append((x, g, w)) or answer(x, g, w, need))
x, w = torch.randn(2, 32, 64), torch.randn(32, 64); ctx = type("C", (), {"saved_tensors": (x, w), "needs_input_grad": (True, False)})
g = torch.randn(2, 32, 32); same = lambda got, want: all(torch.equal(a.as_subclass(torch.Tensor), b) and a.dtype == b.dtype for a, b in zip(got, want, strict=True))
assert torch.equal(kept.BaseLinear.backward(ctx, g.as_subclass(On))[0], torch.ones(2, 32, 64)) and seen == [[True, False, False]] and same(given[0], (x, g, w)), seen
from p150a_kernels.ops import lora as ol; ol.auto.pick = lambda *a: None
dx, da = ol.lora_down_bwd(g, x.bfloat16(), w); assert all(same(v, (x.bfloat16().float(), g, w)) for v in given[1:]) and dx.dtype == torch.bfloat16 and da.shape == (32, 64) and seen[1:] == [[True, False, False], [False, True, False]], seen""",
    "a library error is not hidden as Unsupported": FAKE + """
from p150a_kernels import core
def broken(): raise RuntimeError("test: broken library")
Fake.library = staticmethod(broken); e = error(lambda: core.call("mix")); assert "broken library" in str(e) and not isinstance(e, pk.Unsupported), repr(e)
class Refuses:
    def mix(self, *a): return [], ("", "", ""), "does not fit in L1"
    def gemm(self, *a): raise ValueError("a wrong call")
    def queue(self, *a): raise RuntimeError("the queue is broken")
Fake.library = staticmethod(lambda: Refuses()); assert isinstance(error(lambda: core.call("mix")), pk.Unsupported)
assert type(error(lambda: core.call("gemm"))) is ValueError and type(error(lambda: core.call("queue"))) is RuntimeError""",
}
COPIES = {  # file to leave out -> expected message
    "extension library missing, asked about a size": ("backends/kohakutt/_p150a.so", "from p150a_kernels.backends import kohakutt as K; e = error(lambda: K.other_bits('scale_bwd', 130, 48, None))", "_p150a.so"),
    "extension library missing": ("backends/kohakutt/_p150a.so", "from p150a_kernels import core; e = error(core.ops)", "_p150a.so"),
    "common library missing": ("backends/kohakutt/libp150a_kernels.so", "from p150a_kernels import core; e = error(core.ops)", "libp150a_kernels.so"),
    "build record missing": ("backends/kohakutt/_build.json", "from p150a_kernels import core; e = error(core.ops)", "_build.json"),
    "one device kernel missing": ("backends/kohakutt/kernels/kron.hpp", "from p150a_kernels import core; e = error(core.ops)", "kron.hpp"),
}


def main():
    tmp, jobs = tempfile.mkdtemp(prefix="p150a_registry_"), {}
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "P150A_KERNELS_BACKEND")}
    try:
        for i, (name, code) in enumerate(CASES.items()):
            jobs[name] = (HEAD + code, ROOT + "/python", f"{tmp}/{i}")
        for i, (name, (lost, code, word)) in enumerate(COPIES.items()):
            to = f"{tmp}/copy{i}"
            shutil.copytree(ROOT + "/python", to, ignore=shutil.ignore_patterns("__pycache__"))
            target = f"{to}/p150a_kernels/{lost}"
            shutil.rmtree(target) if os.path.isdir(target) else os.remove(target)
            jobs[name] = (HEAD + "sys.meta_path.insert(0, Block()); " + code + f"\nassert type(e) is RuntimeError and {word!r} in str(e), repr(e)", to, tmp)
        run = {n: subprocess.Popen([sys.executable, "-B", "-c", *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) for n, a in jobs.items()}
        bad = []
        for n, p in run.items():
            out = p.communicate()[0]
            print("PASS" if p.returncode == 0 else "FAIL", n, "" if p.returncode == 0 else out[-500:])
            bad += [n] if p.returncode else []
        print("checks", len(run), "failed", len(bad))
        return bool(bad)
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    sys.exit(main())
