"""LoRA up backward without a card: one program, then two programs, then the stock operations, remembered per size. Only a refusal moves on to the next one."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch

from p150a_kernels.autograd import lora as al
from p150a_kernels.backends import kohakutt
from p150a_kernels.config import Unsupported
from p150a_kernels.ops import lokr as ok
from p150a_kernels.ops import lora as ol
from p150a_kernels.runtime import auto, launch

torch.set_num_threads(2)
bad, bf, f32 = [], torch.bfloat16, torch.float32
gen = torch.Generator().manual_seed(5)
launch.grid_key = lambda: ("test",)
now = ["HiFi2"]
al.registry.backend = lambda: type("B", (), {"fidelity": staticmethod(lambda: now[0]), "library": staticmethod(kohakutt.library)})  # the library knows the fidelities in which the kernels were tested


def check(name, good, note=""):
    print("PASS" if good else "FAIL", name, note, flush=True)
    bad.extend([] if good else [name])


def raised(f):
    try:
        f()
    except Exception as e:  # noqa: BLE001
        return type(e)


def case(r, t=64, n=96):
    return torch.randn(1, t, n, generator=gen).to(bf), torch.randn(1, t, r, generator=gen), torch.randn(n, r, generator=gen)


calls, fits = [], {}


def program(name):
    def run(g, h, b_rn):
        if g.shape[-2] % 32:
            raise Unsupported("M must be a multiple of 32")
        calls.append(name)
        if h.shape[-1] > fits[name]:
            raise Unsupported("no plan fits in L1")
        return g.to(f32) @ b_rn.t(), h[0].t() @ g[0].to(f32)
    return run


def near(got, g, h, b):
    want = g.double() @ b.double(), g[0].double().t() @ h[0].double()
    return all(p.shape == q.shape and (p.double() - q).norm() < 1e-5 * q.norm() for p, q in zip(got, want, strict=True))


real = al.lora_up_bwd, al.lora_up_bwd_separate
al.lora_up_bwd, al.lora_up_bwd_separate = program("one"), program("two")
fits.update(one=64, two=128)
for r, first, later in ((32, ["one"], ["one"]), (64, ["one"], ["one"]), (128, ["one", "two"], ["two"]), (256, ["one", "two"], [])):
    data = case(r)
    seen = []
    for _ in range(3):
        calls.clear()
        good = near(al._up_bwd(*data, True), *data)
        seen.append(list(calls))
    check(f"rank {r}: tries {first}, then goes straight to {later or 'stock'}", good and seen == [first, later, later], seen)
check("one entry per size", len(auto.CHOICE) == 4, list(auto.CHOICE.values()))
calls.clear()
al._up_bwd(*case(128, t=32), True)
check("another token count is tried anew", calls == ["one", "two"], calls)
for order in (((2, 48), (1, 96)), ((1, 96), (2, 48))):  # the same number of tokens in another shape: 48 is not a multiple of 32
    auto.CHOICE.clear()
    seen = {}
    for lead in (*order, order[0]):
        calls.clear()
        g, h, b = torch.randn(*lead, 96, generator=gen).to(bf), torch.randn(*lead, 32, generator=gen), torch.randn(96, 32, generator=gen)
        al._up_bwd(g, h, b, True)
        seen[lead] = list(calls)
    check(f"batch shapes {order} do not share an entry", seen[1, 96] == ["one"] and seen[2, 48] == [], seen)
auto.CHOICE.clear()
seen = []
for level in ("HiFi2", "HiFi4", "HiFi2"):  # what is found in one fidelity says nothing about another
    now[0], fits["one"] = level, 64 if level == "HiFi2" else 32
    for _ in range(2):
        calls.clear()
        al._up_bwd(*case(64), True)
        seen.append(list(calls))
fits["one"] = 64
check("each fidelity has its own entry", seen == [["one"], ["one"], ["one", "two"], ["two"], ["one"], ["one"]] and len(auto.CHOICE) == 2, seen)
data = case(128)
al._up_bwd(*data, True)
fits["two"] = 64
calls.clear()
check("moves on if the remembered way is refused later", near(al._up_bwd(*data, True), *data) and calls == ["two"], calls)
calls.clear()
check("five=False uses the stock operations only", near(al._up_bwd(*data, False), *data) and not calls)

leaf = [v.requires_grad_() for v in case(256)]
up = torch.randn(1, 64, 96, generator=gen).to(bf)
al.UpAdd.apply(*leaf).backward(up)
check("UpAdd: a rank that no program takes still gets its gradients", near((leaf[1].grad, leaf[2].grad), up, leaf[1].detach(), leaf[2].detach()))


def broken(*_):
    raise ValueError("shapes do not match")


al.lora_up_bwd = broken
check("an error that is not a refusal is passed on", raised(lambda: al._up_bwd(*case(48), True)) is ValueError)
al.lora_up_bwd, al.lora_up_bwd_separate = real

g, h, b = case(64)
seen = []
ol.gemm.tile_map_gemm = lambda x, w, **k: seen.append(("dH", k["fidelity"])) or x.to(f32) @ w
ok.token_gram = lambda a, b, *, m, n, fidelity: seen.append(("dB", fidelity)) or a[0].to(f32).t() @ b[0].to(f32)
for name, stored in (("[N, r]", b.t()), ("[r, N]", b.t().contiguous())):
    dh, db = ol.lora_up_bwd_separate(g, h, stored)
    check(f"two programs: B stored as {name}", near((dh, db.t()), g, h, b))
check("two programs: dH in the current setting, dB always in HiFi4", seen == [("dH", "HiFi2"), ("dB", "HiFi4")] * 2, seen)
for level in ("LoFi", "HiFi3"):
    now[0] = level
    seen.clear()
    check(f"two programs: {level} is refused before anything runs", raised(lambda: ol.lora_up_bwd_separate(g, h, b.t())) is Unsupported and not seen)
now[0] = "HiFi2"
for name, data in (("rank 40", case(40)), ("40 tokens", case(32, t=40)), ("N 80", case(32, n=80))):
    seen.clear()
    check(f"two programs: {name} is refused before anything runs", raised(lambda: ol.lora_up_bwd_separate(data[0], data[1], data[2].t())) is Unsupported and not seen)
print("failed", len(bad), bad)
sys.exit(bool(bad))
