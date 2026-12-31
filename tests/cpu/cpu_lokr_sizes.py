"""Rules of autograd/lokr_sizes.py without a card: which plan comes out for given bits, errors and times. python cpu_lokr_sizes.py"""
import json
import os
import shutil
import sys
import tempfile
import types

TMP = tempfile.mkdtemp()
os.environ["P150A_LOKR_FILE"] = TMP + "/sizes.json"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from p150a_kernels.autograd import lokr_sizes as L
from p150a_kernels.backends import kohakutt
from p150a_kernels.backends.kohakutt import stock
from p150a_kernels.config import Unsupported

n, bad, Whole = 0, [], L.Measure


def check(name, good, note=""):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, note)


class Fake(L.Measure):
    """S 256 (8 tiles), R 128 (4 tiles). Values are a number per output: stock = 1. match = blocks with the bits of the stock version, off = error of the others, fits = largest block that fits."""

    def __init__(self, match=((8,), (4,)), off=1.01, fits=(8, 4), dw=(1.0, 1.0), times=None, stock=True, piece=0, add=(2, 1), dtype=torch.bfloat16):
        self.s, self.r, self.t, self.p, self.q, self.split, self.first = 256, 128, 64, 8, 8, 1.0, False
        self.x = torch.zeros(1, dtype=dtype)
        self.match, self.off, self.fits, self.dw, self.times, self.ok, self.piece, self.adds, self.ran = match, off, fits, dw, times or {}, stock, piece, add, []

    def stock(self, exact=False):
        return ([torch.tensor([1.0])] * 4, self.piece) if self.ok else (None, L.TOO_LARGE)

    def exact(self, part, kb, supply=-1):
        """fp32 values. kb None is lokr_fused."""
        self.ran.append((part, kb))
        if kb is None:
            if supply == 1 and not self.idle:
                raise RuntimeError("no plan fits in L1")
            return torch.tensor([1.0 if self.same13 else 1 + 1e-6])
        if kb > self.fits[part]:
            raise Unsupported("L1")
        return torch.tensor([1.0 if kb in self.match[part] else self.off])

    def run(self, v, base=False, piece=0):
        if base:
            return [torch.tensor([2.0 if not v.add or self.same21 else 3.0])]
        y = [torch.tensor([1.0 if kb in m else self.off]) for kb, m in zip((v.kb, v.kb_back), self.match)]
        return y + [torch.tensor([1.0 if piece or not self.piece else self.split]), torch.tensor([self.dw[v.fused]])]

    same13 = same21 = idle = True

    def errors(self, got):
        return [float("inf") if v is None else v.item() for v in got]

    noise = ((), (), ())  # per round: what is added to the time of each candidate

    def rounds(self, ways, part):
        return [[self.seconds(v, part) + (extra[i] if i < len(extra) else 0) for i, v in enumerate(ways)] for extra in self.noise]

    def seconds(self, v, part):
        if part == "add":
            return self.adds[v.add]
        if part == 1 and v.fused and v.supply == 1 and "idle" in self.times:
            return self.times["idle"]
        return self.times.get(("fused", v.fused), 1) if part == 1 and len(self.match[1]) < 2 else self.times.get((part, (v.kb, v.kb_back)[part]), 1)


d = Fake().decide()
check("one matching block per side", (d.ours, d.kb, d.kb_back, d.add, d.note) == (True, 8, 4, True, ""), d)
d = Fake(match=((2, 4, 8), (4,)), times={(0, 4): 0.5}).decide()
check("fastest of several matching blocks", d.kb == 4, d)
d = Fake(times={("fused", True): 2}).decide()
check("lokr_fused slower -> separate", not d.fused, d)
d = Fake(times={("fused", True): 0.5}).decide()
check("lokr_fused faster -> used", d.fused, d)
d = Fake(times={("fused", True): 0.5, "idle": 0.4}).decide()
check("lokr_fused with idle suppliers faster -> used", d.fused and d.supply == 1, d)
d = Fake(times={("fused", True): 0.5, "idle": 0.6}).decide()
check("lokr_fused with idle suppliers slower -> all supply", d.fused and d.supply == -1, d)
d = Fake(times={("fused", True): 2, "idle": 0.6}).decide()
check("only idle suppliers beat the separate programs", d.fused and d.supply == 1, d)
f = Fake(times={("fused", True): 0.5, "idle": 0.4})
f.idle = False
d = f.decide()
check("no idle cores -> all supply", d.fused and d.supply == -1, d)
d = Fake(add=(1, 2)).decide()
check("addition inside the kernel slower -> added separately", d.ours and not d.add, d)
check("addition inside the kernel only for bf16", not Fake(dtype=torch.float32).decide().add)
d = Fake(match=((), (4,)), fits=(4, 4)).decide()
check("no matching block, error within the limit", d.ours and d.kb <= 4 and "y" in d.note and "dX" not in d.note, d)
d = Fake(match=((), (4,)), off=1.05).decide()
check("no matching block, error too large -> refused", not d.ours and d.note, d)
d = Fake(dw=(1.0, 1.5)).decide()
check("lokr_fused less accurate -> separate", d.ours and not d.fused, d)
d = Fake(dw=(1.5, 1.5), piece=32).decide()
check("gradients less accurate -> refused, piece kept", not d.ours and d.piece == 32, d)
d = Fake(stock=False).decide()
check("nothing to compare with -> refused, and there is no stock version either", not d.ours and d.piece == L.TOO_LARGE, d)
f = Fake(times={("fused", True): 0.5})
f.same13 = False
check("lokr_fused with other fp32 bits -> separate even if faster", not f.decide().fused)
f = Fake(times={("fused", True): 0.5})
f.first = True
check("S < R never uses lokr_fused", not f.decide().fused)
f = Fake(piece=32)
f.split = 1.2
check("stock version in pieces: dW1 of all tokens may scatter", f.decide().ours)
f.split = 1.6
check("stock version in pieces: dW1 beyond the scatter is refused", not f.decide().ours)
f = Fake()
f.same21 = False
check("addition inside the kernel with other bits -> added separately", not f.decide().add)
f = Fake(match=((4,), (4,)), fits=(4, 4))
d = f.decide()
check("a forward block that does not fit is skipped", (d.kb, d.kb_back) == (4, 4), d)
f = Fake(match=((8,), (2,)), fits=(8, 2))
d = f.decide()
check("a backward block that does not fit is skipped", (d.kb, d.kb_back) == (8, 2), d)
f = Fake(times={("fused", True): 0.9, "idle": 5})
f.noise = ((0.5,), (), ())
check("one slow round does not change the choice", f.decide().fused)
old = L.Plan(True, 8, 4)
check("the choice so far stays if another one is not faster in every round", not f.decide(keep=old).fused)
f.noise = ((), (), ())
check("and goes if another one is", f.decide(keep=old).fused)
f = Fake(match=((2, 4, 8), (1, 2, 4)), times={(0, 4): 0.9, (1, 2): 0.9}, add=(0.9, 1))
f.noise = ((), (0, 0.5), (0.5, 0, 0))
d, e = f.decide(), f.decide(keep=L.Plan(True, 8, 4, add=True))
check("the same for the blocks and the addition", (d.kb, d.kb_back, d.add) == (4, 2, False) and (e.kb, e.kb_back) == (8, 4), (d, e))
f = Fake()
near = L.Plan(True, 8, 4, True, False, 96)
d = f.decide(near)
check("other token count: only the known blocks are run, piece is new", d == near._replace(piece=0) and f.ran == [(0, 8), (1, 4), (1, None)], (d, f.ran))
d = Fake().decide(near._replace(supply=1))
check("other token count keeps the supply mode", d.fused and d.supply == 1, d)
d = Fake(match=((2,), (4,))).decide(near)
check("other token count with other bits: searched again", d.kb == 2, d)

# the rule by hand, refusals, and the file
w1 = torch.zeros(8, 8)
w = lambda s, r: torch.zeros(r, s).t()
check("a CPU tensor needs no rule", L.plan(w1, w(768, 768), torch.zeros(1, 4160, 8 * 768, dtype=torch.bfloat16)) == L.Plan(True, fused=True))

class Card(torch.Tensor):  # looks like a card tensor
    device = property(lambda self: type("D", (), {"type": "tt"})())


L.core.grid_key = lambda: (11, 10)
L.registry.backend = lambda: type("B", (), {"DEVICE_TYPE": "tt", "library": staticmethod(kohakutt.library), "card": staticmethod(lambda: (CHIP[0], 11, 10, 1343488)), "synchronize": staticmethod(lambda: None), "lokr_by_hand": staticmethod(lambda *a: RULE[0](*a)), "version": staticmethod(lambda: VERSION[0]), "metal_version": staticmethod(lambda: METAL[0]), "build_id": staticmethod(lambda: BUILD[0]), "fidelity": staticmethod(lambda: LEVEL[0])})
L.registry.name = lambda: NAME[0]
NAME, VERSION, METAL, CHIP, RULE = ["one"], ["1"], ["v1"], ["blackhole"], [lambda *a: None]
BUILD, LEVEL, made = ["a"], ["HiFi2"], []


class Stand(Fake):
    def __init__(self, *a, dtype):
        made.append(a)
        Fake.__init__(self)


L.Measure, L.shipped = Stand, lambda: TMP + "/none.json"
card = lambda t, k=2048: torch.zeros(1, t, k, dtype=torch.bfloat16).as_subclass(Card)
first = L.plan(w1, w(256, 128), card(64))
L.plan(w1, w(256, 128), card(64))
check("a size is checked once", len(made) == 1 and first.kb == 8, made)
L.plan(w1, w(256, 128).contiguous(), card(64))
check("stored transposed is another size", len(made) == 2)
L.plan(w1, w(256, 128), card(64).float())
check("an fp32 input is another size", len(made) == 3)
made.pop()
L.PLANS.clear()
check("the next process reads the file", L.plan(w1, w(256, 128), card(64)) == first and len(made) == 2, len(made))
os.environ["P150A_LOKR_SIZES"] = "known"
try:
    L.plan(w1, w(256, 128), card(96))
    check("known: a new size is refused", False)
except Unsupported:
    check("known: a new size is refused", len(made) == 2)
del os.environ["P150A_LOKR_SIZES"]
check("a similar token count is a starting point, a very different one is not", L._near("11x10|8x8|128x256|rs|96") == first and L._near("11x10|8x8|128x256|rs|128") is None)
L.PLANS.clear()
BUILD[0] = "b"
L.plan(w1, w(256, 128), card(64))
check("other kernels: checked again", len(made) == 3)
keys = lambda: set(L._load(L.own(), True))
check("the key of a HiFi2 result has no fidelity in it", keys() == {"11x10|8x8|128x256|rs|64"}, keys())
LEVEL[0] = "HiFi4"
L.plan(w1, w(256, 128), card(64))
check("HiFi4 is checked separately and stored next to HiFi2", made.pop()[2:6] == (256, 128, False, 64) and len(made) == 3 and keys() == {"11x10|8x8|128x256|rs|64", "11x10|8x8|128x256|rs HiFi4|64"}, keys())
RULE[0] = lambda *a: stock.lokr_by_hand(*a, (11, 10))  # from here on the backend has the rule of Kohaku-TT
L.plan(w1, w(768, 768), card(64, 6144))
check("HiFi4: the rule by hand is not used", len(made) == 4 and made.pop()[2:4] == (768, 768), made)
LEVEL[0] = "HiFi3"
try:
    L.plan(w1, w(256, 128), card(64))
    check("HiFi3 is refused", False)
except Unsupported:
    check("HiFi3 is refused", len(made) == 3)
LEVEL[0] = "HiFi2"
BUILD[0] = "d"
L.PLANS.clear()
check("a result of another build is checked again", L.plan(w1, w(256, 128), card(64)) == first and made.pop()[2:6] == (256, 128, False, 64) and len(made) == 3, made)
check("and replaces the file of that build", keys() == {"11x10|8x8|128x256|rs|64"} and L._version(True)["kernels"] == "d", keys())
stored = keys()
for what, box in (("backend", NAME), ("backend version", VERSION), ("TT-Metal", METAL), ("kernel build", BUILD), ("chip", CHIP)):  # one field at a time, the file stays the same
    before, box[0] = box[0], "other"
    other, box[0] = keys(), before
    check(f"a result of another {what} is not used, the own one is", stored and other == set() and keys() == stored, (other, keys()))
real, L.registry.backend = L.registry.backend, lambda: type("B", (real(),), {"synchronize": staticmethod(late)})


def late():
    raise RuntimeError("an operation before the check was beyond max L1 size")


try:
    L.plan(w1, w(256, 128), card(160))
    check("an error of an earlier operation is not taken for one of the check", False)
except RuntimeError as e:
    check("an error of an earlier operation is not taken for one of the check", "before the check" in str(e) and len(made) == 3 and keys() == stored, (e, made))
L.registry.backend = real
for name, args in (("width not a multiple of 32", (w1, w(240, 128), card(64, 1920))), ("w1 too large", (torch.zeros(32, 32), w(64, 128), card(64))), ("tokens", (w1, w(256, 128), card(48)))):
    try:
        L.plan(*args)
        check("refuses " + name, False)
    except Unsupported:
        check("refuses " + name, len(made) == 3)
check("stock piece: 0 for all tokens at once, None for a size that is not measured", L.stock_piece(w1, torch.zeros(128, 256), False, card(64)) == 0 and L.stock_piece(w1, torch.zeros(128, 240), False, card(64, 1920)) is None)
before, count = L.Measure, len(made)
L.Measure = lambda *a, **k: made.append(a) or types.SimpleNamespace(stock=lambda: (None, 1024 if a[5] == 3936 else 0))
hand = lambda t: L.stock_piece(w1, torch.zeros(768, 768), False, card(t, 6144))
check("sizes checked by hand: the stock version is tried once per token count", [hand(3936), hand(3936), hand(4160)] == [1024, 1024, 0] and len(made) == count + 2, made[count:])
check("and the plan of the kernels stays", L.plan(w1, w(768, 768), card(3936, 6144)).ours and len(made) == count + 2)
L.PLANS.clear()
check("the next process reads the stock result too", hand(3936) == 1024 and len(made) == count + 2)
os.environ["P150A_LOKR_SIZES"] = "known"
check("known: nothing is tried, and the answer is not known", hand(3904) is None and L.stock_piece(w1, torch.zeros(128, 256), False, card(192)) is None and len(made) == count + 2)
del os.environ["P150A_LOKR_SIZES"]
check("not on the card: nothing is tried", L.stock_piece(w1, torch.zeros(768, 768), False, torch.zeros(1, 3936, 6144, dtype=torch.bfloat16)) == 0 and len(made) == count + 2)
check("part of a tile of tokens: nothing is tried", hand(3930) is None and len(made) == count + 2)


def refused(f):
    """The error of a size whose stock version does not fit even in pieces. Unsupported would send the caller to that stock version."""
    try:
        return f"no error, {f()}"
    except RuntimeError as e:
        return "" if "16 pieces" in str(e) and "768x768" in str(e) else repr(e)


L.Measure = lambda *a, **k: made.append(a) or types.SimpleNamespace(stock=lambda: (None, L.TOO_LARGE))
got = [refused(lambda: hand(4000)), refused(lambda: hand(4000))]
check("the stock version does not fit even in pieces: an error, from the stored result too", got == ["", ""] and len(made) == count + 3, got)
L.PLANS.clear()
check("the next process says the same", refused(lambda: hand(4000)) == "" and len(made) == count + 3)
made.pop()
L.Measure = before
by_hand = lambda s, r, t=4160, turned=False: L.plan(w1, w(s, r).contiguous() if turned else w(s, r), card(t, 8 * s))
got = [by_hand(768, 768), by_hand(768, 192), by_hand(768, 2048), by_hand(2048, 768), by_hand(2048, 768, 1088), by_hand(768, 2048, 32), by_hand(768, 768, turned=True)]
P = lambda *a: L.Plan(True, *a)
check("Krea 2 factor 8", got[:3] == [P(12, 12, True)._replace(supply=1), P(12, 3, True)._replace(supply=1), P(12, 8, False)] and got[5] == P(12, 1, False) and got[6] == P(12, 12, True), got)
check("Krea 2 factor 8 ff.down", got[3:5] == [P(8, 12, True)] * 2, got[3:5])
check("idle cores supply on 11x10 only", stock.lokr_by_hand(8, 8, 768, 768, False, 4160, "HiFi2", (12, 10))["supply"] == -1)
check("the rule by hand is for its sizes only", stock.lokr_by_hand(8, 8, 768, 384, False, 64, "HiFi2", (11, 10)) is None and stock.lokr_by_hand(4, 4, 768, 768, False, 64, "HiFi2", (11, 10)) is None)
RULE[0] = lambda *a: None
count = len(made)
way = by_hand(768, 768, 64)
check("without a rule the same size is checked like any other", len(made) == count + 1 and made.pop()[2:6] == (768, 768, False, 64) and way.kb == 8, (made[count:], way))


class Seen(TorchDispatchMode):
    """Writes down every operation that reaches the device, with the output shape."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        log.append((func.overloadpacket.__name__, tuple(out.shape) if isinstance(out, torch.Tensor) else ()))
        return out


def wait():
    """A queue that reports the error of an operation only here, as the card does. The products in FAIL (counted from 1) fail with WHY."""
    count = sum(v[0] == "bmm" for v in log)
    failed = log[-1][0] == "bmm" and count in FAIL
    log.append(("wait", ()))
    if failed:
        log.append(("error", ()))
        raise RuntimeError(WHY[0])


log, FAIL, WHY = [], set(), ["beyond max L1 size"]
from p150a_kernels.backends import kohakutt as KTT  # noqa: E402  # its own handling of errors, on a queue that is not the one of the card

KTT.synchronize = wait
L.registry.backend = lambda: KTT
check("the backend tells a lack of L1 from other errors", KTT.no_room(RuntimeError("beyond max L1 size")) and not KTT.no_room(RuntimeError("something else")))
for turned in (False, True):
    m = Whole(2, 2, 64, 32, turned, 64, "cpu")
    log.clear()
    FAIL.clear()
    with Seen():
        out, piece = m.stock()
    ops = [v[0] for v in log]
    check("stock version: each operation is waited for, in the backward too", piece == 0 and ops[1::2] == ["wait"] * (len(ops) // 2) and "wait" not in ops[::2] and ops.count("bmm") == 3, ops)  # one forward, two backward
    for at in (1, 2, 3):
        log.clear()
        FAIL.add(at)
        m.parts = 1
        with Seen():
            out2, piece = m.stock()
            log.append(("after", ()))
            torch.zeros(1) + 1
        FAIL.clear()
        ops = [v[0] for v in log]
        i = ops.index("error")
        check(f"an error at product {at} is met right after it, then the tokens are split", piece == 32 and ops[i - 2 : i] == ["bmm", "wait"] and ops[:i].count("bmm") == at and ops.count("error") == 1, ops[: i + 3])
        check("and the result is the same calculation", all(torch.allclose(a.float(), b.float(), rtol=1e-2, atol=1e-2) for a, b in zip(out, out2)))
        check("and nothing waits any more afterwards", "wait" not in ops[ops.index("after") :] and torch.is_grad_enabled(), ops[ops.index("after") :])
    log.clear()
    FAIL.update(range(1, 40))
    m.parts = 1
    with Seen():
        out3, piece = m.stock()
    FAIL.clear()
    check("a size that fits in no piece is not one without a limit", out3 is None and piece == L.TOO_LARGE, piece)
    log.clear()
    FAIL.add(2)
    WHY[0], m.parts = "something else", 1
    try:
        with Seen():
            m.stock()
        check("another error in the backward is passed on", False)
    except RuntimeError as e:
        check("another error in the backward is passed on", "something else" in str(e), e)
    WHY[0] = "beyond max L1 size"
with L.forced(near):
    check("a forced plan wins", L.plan(w1, w(256, 128), card(64)) is near)
# the sizes that come with the package. A user's computer takes them without a look at the kernels, so a change of the kernels has to be noticed here
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
import ship_lokr_sizes as ship

SHIPPED = f"{ship.ROOT}/python/p150a_kernels/configs/lokr/blackhole.json"
data = ship.read(SHIPPED)
check("the shipped sizes were confirmed with these kernels", data.get(ship.CHECKED) == ship.kernels(), "the LoKr kernels have changed. Confirm the sizes on the card: python tests/card/card_lokr_sizes.py shipped --stamp")
ship.write(TMP + "/again.json", data)
check("the file is written as it was read", open(TMP + "/again.json").read() == open(SHIPPED).read())
real, ship.ROOT, now = ship.ROOT, TMP + "/copy", ship.kernels()
for name in ("cpp/ops/lokr", "cpp/primitives"):
    shutil.copytree(f"{real}/{name}", f"{ship.ROOT}/{name}")
same = ship.kernels()
for name in ("cpp/ops/lokr/kernels/fused_dm.cpp", "cpp/ops/lokr/lokr_fused.cpp", "cpp/primitives/kron.hpp", "cpp/primitives/noc.hpp"):
    with open(f"{ship.ROOT}/{name}", "a") as f:
        f.write("\n")
    check(f"a change of {name} is noticed", same == now != ship.kernels())
    shutil.copy(f"{real}/{name}", f"{ship.ROOT}/{name}")
check("and the old source is the old name again", ship.kernels() == now)
print("checks", n, "failed", len(bad), bad[:4])
sys.exit(bool(bad))
