"""Records the output bits of the five kernels that were ported from the Kohaku-TT DSL to C++ (retile, add_cast, rotate, situ, norm_rotate) on fixed inputs. It uses the package PYTHONPATH points to.
Up to version 0.4.3 the package holds the DSL versions, so a run with it (A) and one with the C++ versions (B) compare the two: bitcompare.py A.json B.json.   python ported_dump.py RESULT.json
Hashes are of the stored bits, so 0 and -0 and different nan differ. The number of launches is recorded too: a case in which no kernel ran does not pass."""
import collections
import json
import os
import sys
import time
import zlib

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import kohakutt
import torch
from bitcompare import digest

import p150a_kernels
from p150a_kernels import addcast, core, retile, rotate
from p150a_kernels.ops import elementwise as EL, norm as N

torch.set_grad_enabled(False)
dev, bf, fp = kohakutt.device(0), torch.bfloat16, torch.float32
cores, start, cases, launches = core.grid_key()[0] * core.grid_key()[1], time.time(), {}, collections.Counter()


def counted(f, name):
    def call(*a, **k):
        launches[name] += 1
        return f(*a, **k)
    return call


try:  # the DSL versions: every module makes its operation in _op
    from p150a_kernels.backends.kohakutt.tiles import addcast as m1, norm_rotate as m2, retile as m3, rotate as m4, situ as m5
    for m in (m1, m2, m3, m4, m5):
        m._op = (lambda make: lambda *a: counted(make(*a), "kernel"))(m._op)
    version = "DSL"
except ImportError:
    version = "C++"
    for entry in {"launch", "call"} & set(vars(core)):  # up to version 0.5.0 launch started the programs
        setattr(core, entry, counted(getattr(core, entry), "kernel"))


def case(name, f):
    """f gets a generator of its own, so that a case does not depend on the ones before it."""
    launches.clear()
    out = f(torch.Generator().manual_seed(zlib.crc32(name.encode())))
    cases[name] = {"out": [digest(t) for t in (out if isinstance(out, (list, tuple)) else [out])], "programs": dict(launches), "must_run": True}


def rnd(g, *s, dt=bf, k=1.0):
    return (torch.randn(*s, generator=g) * k).to(dt).to(dev)


def noise(g, *s, dt=fp):
    """Random bits: subnormals, infinities and nan among them."""
    whole = {fp: torch.int32, bf: torch.int16}[dt]
    top = 2 ** (31 if dt == fp else 15)
    return torch.randint(-top, top, s, generator=g).to(whole).view(dt).to(dev)


def every(g, *s):
    """All 65,536 bf16 values in random order, as often as they fit into the shape."""
    n = torch.Size(s).numel()
    return torch.cat([torch.randperm(65536, generator=g) for _ in range(-(-n // 65536))])[:n].sub(32768).to(torch.int16).view(bf).reshape(s).to(dev)


# Tile counts around the steps of the core count: some leave cores without work, some give the last core less
steps = sorted({1, 2, 3, 5, 7, 8, 13, cores // 2, cores // 2 + 1, cores - 1, cores, cores + 1, 2 * cores - 1, 2 * cores, 2 * cores + 1, 1873})

for a in (bf, fp):
    for b in (bf, fp):
        t = f"{str(a)[6:]} -> {str(b)[6:]}"
        for n in steps:
            case(f"retile {t}, {n} tiles", lambda g: [z := retile.stack(noise(g, 32, 32 * n, dt=a), n, b), retile.unstack(z, n, (1, 32, 32 * n), a)])
        for T, w, m in ((1088, 6144, 8), (4160, 6144, 8), (4160, 16384, 8), (4160, 6144, 48), (1088, 3072, 24)):
            case(f"retile {t}, {T} x {w} in {m}", lambda g: [z := retile.stack(rnd(g, 1, T, w, dt=a), m, b), retile.unstack(z, m, (1, T, w), a)])
        case(f"retile {t}, a slice", lambda g: retile.stack(noise(g, 1, 256, 1024, dt=a)[:, 64:192, 256:768], 8, b))
        case(f"retile {t}, transposed", lambda g: retile.stack(noise(g, 512, 256, dt=a).t(), 8, b))
        case(f"retile {t}, expanded", lambda g: retile.stack(noise(g, 1, 32, 512, dt=a).expand(5, 32, 512), 8, b))
    case(f"retile all bf16 values -> {str(a)[6:]}", lambda g: retile.stack(every(g, 256, 512), 8, a))

for n in steps:
    case(f"add_cast {n} tiles", lambda g: addcast.add(noise(g, 32, 32 * n, dt=bf), noise(g, 32, 32 * n)))
    case(f"add_cast {n} tiles, values near each other", lambda g: addcast.add(rnd(g, 32, 32 * n), rnd(g, 32, 32 * n, dt=fp)))
for T, w in ((1088, 6144), (1088, 1536), (4160, 6144), (4160, 16384), (4160, 3072)):
    for k in (1e-3, 1.0, 30.0):
        case(f"add_cast {T} x {w}, factor {k}", lambda g: addcast.add(rnd(g, 1, T, w), rnd(g, 1, T, w, dt=fp, k=k)))
case("add_cast all bf16 values + small", lambda g: addcast.add(every(g, 512, 512), rnd(g, 512, 512, dt=fp, k=1e-2)))
case("add_cast all bf16 values + random bits", lambda g: addcast.add(every(g, 512, 512), noise(g, 512, 512)))
case("add_cast slices", lambda g: addcast.add(noise(g, 1, 256, 1024, dt=bf)[:, 64:192, 256:768], noise(g, 1, 128, 1024)[..., 512:]))
case("add_cast transposed", lambda g: addcast.add(rnd(g, 512, 256).t(), rnd(g, 256, 512, dt=fp)))
case("add_cast expanded", lambda g: addcast.add(rnd(g, 1, 64, 512).expand(6, 64, 512), rnd(g, 6, 64, 512, dt=fp)))

groups = sorted({1, 2, 3, 5, 6, 7, cores // 2 + 1, cores - 1, cores, cores + 1, 2 * cores + 1, 1873})  # of 4 tiles
for n in groups:
    case(f"rotate {n} groups", lambda g: rotate.rotate(rnd(g, 32 * n, 128), rnd(g, 32 * n, 128, dt=fp), rnd(g, 32 * n, 128, dt=fp), (32 * n, 128)))
    case(f"rotate {n} groups, random bits", lambda g: rotate.rotate(noise(g, 32 * n, 128, dt=bf), noise(g, 32 * n, 128), noise(g, 32 * n, 128), (32 * n, 128)))
for T, heads in ((1088, 48), (1088, 12), (4160, 48), (4160, 12), (4160, 24)):
    case(f"rotate {T} tokens, {heads} heads, there and back", lambda g: [z := rotate.rotate(rnd(g, 1, T, heads * 128, k=3), c := rnd(g, T * heads, 128, dt=fp), s := rnd(g, T * heads, 128, dt=fp), (T * heads, 128)), rotate.rotate(z, c, s, (1, T, heads * 128))])
case("rotate all bf16 values", lambda g: rotate.rotate(every(g, 1024, 128), rnd(g, 1024, 128, dt=fp), rnd(g, 1024, 128, dt=fp), (1024, 128)))
case("rotate expanded tables", lambda g: rotate.rotate(rnd(g, 256, 128), rnd(g, 1, 32, 128, dt=fp).expand(8, 32, 128), rnd(g, 1, 32, 128, dt=fp).expand(8, 32, 128), (256, 128)))
case("rotate a slice", lambda g: rotate.rotate(rnd(g, 512, 128)[128:384], rnd(g, 256, 128, dt=fp), rnd(g, 256, 128, dt=fp), (256, 128)))

both = lambda x, d, *c: [EL.situ(x, *c), EL.situ_bwd(d, x, *c)]
for n in steps:
    case(f"situ {n} tiles in a half", lambda g: both(rnd(g, 32, 64 * n, k=4), rnd(g, 32, 32 * n)))
for up, gate in ((25.0, 4.0), (2.0, 1.0), (2.7, 0.9), (0.3, 0.7), (1 / 3, 1e-3), (1e3, 77.7), (0.5, 8.0)):
    case(f"situ {up:.4g} {gate:.4g}, all bf16 values in x", lambda g: both(every(g, 512, 512), rnd(g, 512, 256), up, gate))
    case(f"situ {up:.4g} {gate:.4g}, all bf16 values in the gradient", lambda g: both(rnd(g, 512, 512, k=4), every(g, 512, 256), up, gate))
for T, half in ((1088, 2048), (1088, 8192), (4160, 2048), (4160, 8192), (4141, 2048), (5, 64), (33, 128)):  # some with a row count that is not a multiple of 32
    case(f"situ {T} x {half}", lambda g: both(rnd(g, 1, T, 2 * half, k=4), rnd(g, 1, T, half)))

pair = lambda x, d, w, c, s, *e: [N.norm_rotate(x, w, c, s, *e), N.norm_rotate_bwd(d, x, w, c, s, *e)]
for i, (T, heads) in enumerate([(32 * 11 * cores, 1), (32 * 3 * cores, 1), (4160, 2), (4160, 48), (4160, 24), (4160, 12), (1088, 48), (1088, 24), (1088, 12), (1024, 12), (32, 128), (4160, 2), (32 * 11 * cores, 1)]
                               + [(32 * n, 1) for n in groups if n <= cores + 1] + [(32, h) for h in (2, 5, 7, 50, 97)] + [(64, 5), (96, 7), (160, 13), (32 * 40 * cores, 1), (32 * cores, 1)]):
    case(f"norm_rotate {i}: {T} tokens, {heads} heads", lambda g: pair(rnd(g, 1, T, heads * 128, k=3), rnd(g, 1, T, heads * 128), rnd(g, 128), rnd(g, T, 64, dt=fp), rnd(g, T, 64, dt=fp)))
for e in (1e-6, 1e-5, 0.0, 0.3):
    for dt in (bf, fp):
        case(f"norm_rotate all bf16 values in x, eps {e}, weight {str(dt)[6:]}", lambda g: pair(every(g, 1024, 512), rnd(g, 1024, 512), rnd(g, 128, dt=dt), rnd(g, 1024, 64, dt=fp), rnd(g, 1024, 64, dt=fp), e))
        case(f"norm_rotate all bf16 values in the gradient, eps {e}, weight {str(dt)[6:]}", lambda g: pair(rnd(g, 1024, 512), every(g, 1024, 512), rnd(g, 128, dt=dt), rnd(g, 1024, 64, dt=fp), rnd(g, 1024, 64, dt=fp), e))

env = {"package": os.path.dirname(p150a_kernels.__file__), "version": version, "grid": list(core.grid_key()), "fallback": dict(kohakutt.fallback_counts() or {}), "seconds": round(time.time() - start, 1)}
json.dump({"env": env, "cases": cases}, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
per = collections.Counter(k.split()[0] for k in cases)
print("cases", len(cases), dict(per), "| outputs", sum(len(c["out"]) for c in cases.values()), "| without a launch", [k for k, c in cases.items() if not c["programs"]], "|", env, flush=True)
