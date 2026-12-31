"""Decides how the LoKr kernels run for each size, so that a new model needs no hand-written table.

The kernels see (w1 shape, w2 shape, how w2 is stored, tokens), not the model or the factor. The first time a size is met in a fidelity it is compared once on random values with the stock operations in the same one:
  - the K accumulation blocks (forward and dX) that give the same bits as the stock version; among those the fastest. The bits are compared in fp32, before the rounding to bf16,
    and on values of very different size (2^-12 to 2^12). With plain random values most sums need no rounding, so a wrong block can look identical on one set of values and not on the next,
  - whether the fused backward (lokr_fused) and adding the base output inside the kernel are faster than separate programs for this size,
  - the error of dW1 and dW2 against fp64, which may be at most LIMIT times that of the stock version. If the stock version only fits in pieces of the tokens, the kernels are run in the same pieces
    for this: the few values of dW1 change by 10% just from summing in other groups, which would hide or fake a difference. All tokens at once then only have to stay inside that scatter (loose()),
If no block gives the same bits (for example because the stock block does not fit in L1 next to a large mix), y and dX are judged by the same error limit instead.
If nothing passes, the size is refused (Unsupported) and the caller runs the stock operations. `piece` tells how many tokens the stock version can take at once.

The result is stored in a file (own()), so the next run takes the same path even if the timings differ. Sizes checked in advance are in configs/lokr/<chip>.json.
P150A_LOKR_SIZES=known refuses every size without a stored result instead of checking it. P150A_LOKR_FILE names another file."""
import json
import os
import statistics
import sys
import time
from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..backends import registry
from ..config import BYTES, Unsupported
from ..ops.lokr import fused_backward, mix, mm_mix
from ..reference import check
from ..runtime import launch as core
from . import retile

LIMIT = 1.02  # error against fp64, relative to the stock version
PIECES = 1, 2, 3, 4, 6, 8, 12, 16  # into how many pieces of the tokens the stock version is split if it does not fit in L1
TOO_LARGE = -1  # Plan.piece: it does not fit in any of them


class Plan(NamedTuple):
    ours: bool  # False: use the stock operations
    kb: int = 0  # K accumulation block of the forward product
    kb_back: int = 0  # and of the dX product
    fused: bool = False  # lokr_fused (only if the caller asked for it with mcast=True; layers with S < R never use it)
    add: bool = True  # add the base output inside the kernel (only if the caller gave one)
    piece: int = 0  # tokens the stock version takes at once, 0 = all of them, TOO_LARGE = it does not run at all
    note: str = ""
    supply: int = -1  # lokr_fused: 1 = only cores without an S column build U, -1 = all cores take turns


PLANS = {}  # key -> Plan
_forced = [None]


def shipped():
    """The file of the sizes that were checked in advance on this chip."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "lokr", core.card()[0] + ".json")


def own():
    """The file of the sizes that were checked on this computer."""
    return os.environ.get("P150A_LOKR_FILE") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "p150a_kernels", f"lokr_{core.card()[0]}.json")


def plan(w1, w2t, x):
    """Plan for one layer call. w1 [P, Q], w2t [S, R] (a transposed view if w2 is stored as [R, S]), x [.., T, Q*S]. Raises Unsupported if the stock operations should be used."""
    if _forced[0] is not None:
        return _forced[0]
    way = _find(w1, w2t.shape, w2t.is_contiguous(), w2t.dtype, x)
    if not way.ours:
        raise Unsupported(way.note)
    return way


def stock_piece(w1, w2, turned, x):
    """Tokens the stock version can take at once for this size, 0 = all of them. For layers that always run the stock operations. w2 [R, S], turned: it is used as a transposed copy (output permutation in its rows).
    None if that is not known: a size that is not measured, or P150A_LOKR_SIZES=known without a stored result. A size whose stock version does not fit even in the smallest pieces is a RuntimeError, and not Unsupported,
    which would send the caller to that stock version."""
    (s, r), t = w2.shape[::-1], x.numel() // x.shape[-1]
    try:
        if not core.on_card(x):
            return 0
        _acceptable(w1, s, r, t, w2.dtype, x)
        if not _by_hand(w1, s, r, turned, t) and not core.refused_in("lokr", core.fidelity()):
            return _runs(_find(w1, (s, r), turned, w2.dtype, x).piece, w1, s, r, t)
        # The kernels were checked by hand for these sizes (or are not used in this fidelity), the stock version was not: some token counts (3936 with S and R 768) do not fit in L1 although larger ones do
        found = lambda: Plan(False, piece=Measure(*w1.shape, s, r, turned, t, x.device, dtype=x.dtype).stock()[1], note="only the stock version was tried")
        return _runs(_stored("stock|" + _key(w1, s, r, turned, t, x), found, f"how many tokens the stock version takes at once: {_name(w1, s, r, t)}").piece, w1, s, r, t)
    except Unsupported:
        return None


def _name(w1, s, r, t):
    return f"w1 {w1.shape[0]}x{w1.shape[1]}, w2 {r}x{s}, {t} tokens"


def _runs(piece, w1, s, r, t):
    if piece == TOO_LARGE:
        raise RuntimeError(f"the stock operations of this LoKr size do not fit in L1, not even in {PIECES[-1]} pieces of the tokens: {_name(w1, s, r, t)}")
    return piece


def _by_hand(w1, s, r, turned, t):
    """The plan of a size that the backend already knows (dict), or None."""
    return registry.backend().lokr_by_hand(*w1.shape, s, r, turned, t, core.fidelity())


def _acceptable(w1, s, r, t, dtype, x):
    if s % 32 or r % 32 or t % 32 or max(w1.shape) > 16 or w1.dtype != torch.float32 or dtype != torch.float32 or x.dtype not in BYTES:
        raise Unsupported(f"LoKr size not supported: {_name(w1, s, r, t)}, {x.dtype}")


def _key(w1, s, r, turned, t, x):
    return "%dx%d|%dx%d|%dx%d|%s|%d" % (*core.grid_key(), *w1.shape, r, s, ("sr" if turned else "rs") + ("" if x.dtype == torch.bfloat16 else " fp32 x") + ("" if core.fidelity() == "HiFi2" else " " + core.fidelity()), t)


def _stored(key, find, what):
    """The stored result for key. If there is none: find() on the card, once, and store it."""
    if key not in PLANS:
        if not PLANS:
            PLANS.update(_load(shipped(), False) | _load(own(), True))
        if key not in PLANS:
            if os.environ.get("P150A_LOKR_SIZES") == "known":
                raise Unsupported(f"LoKr size without a stored result: {key}")
            print(f"p150a_kernels: checking {what} (messages about L1 size are expected here)", file=sys.stderr, flush=True)
            registry.backend().synchronize()  # an error of earlier work comes out here, and not as one of the sizes tried below
            began = time.perf_counter()
            PLANS[key] = find()
            print(f"p150a_kernels: {time.perf_counter() - began:.1f} s, {PLANS[key]}", file=sys.stderr, flush=True)
            _save(key, PLANS[key])
    return PLANS[key]


def _find(w1, shape, turned, dtype, x):
    (p, q), (s, r), t = w1.shape, shape, x.numel() // x.shape[-1]
    if not core.on_card(x):
        return Plan(True, fused=True)
    known = _by_hand(w1, s, r, turned, t)
    if known:
        return Plan(True, **known)
    _acceptable(w1, s, r, t, dtype, x)
    core.fidelity(kernel="lokr")
    key = _key(w1, s, r, turned, t, x)
    return _stored(key, lambda: Measure(p, q, s, r, turned, t, x.device, dtype=x.dtype).decide(_near(key)), f"a new LoKr size once: {_name(w1, s, r, t)}, {core.fidelity()}")


def _near(key):
    """Plan of the same size with a similar token count, to be confirmed instead of searching again (images of the same area but other proportions). With very different counts another block can be faster."""
    head, t = key.rsplit("|", 1)
    same = [(max(int(n), int(t)) / min(int(n), int(t)), k) for k, v in PLANS.items() for h, n in [k.rsplit("|", 1)] if h == head and v.ours]
    same = [v for v in same if v[0] <= 1.5]
    return PLANS[min(same)[1]] if same else None


def _version(build):
    """What a stored result depends on. The timings and the bits of the stock operations come from the backend, its TT-Metal and the chip; build: also from the kernels of this build."""
    b = registry.backend()
    return {"backend": registry.name(), "version": b.version(), "tt-metal": b.metal_version(), "chip": core.card()[0], **({"kernels": b.build_id()} if build else {})}


def _load(path, build):
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    if data.get("made with") != _version(build):  # anything else there may give other bits: check again
        return {}
    return {k: Plan(**v) for k, v in data["sizes"].items()}


def _save(key, value):
    path = own()
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        sizes = {k: v._asdict() for k, v in _load(path, True).items()} | {key: value._asdict()}
        temporary = f"{path}.{os.getpid()}"
        with open(temporary, "w") as f:
            json.dump({"made with": _version(True), "sizes": sizes}, f, indent=0)
        os.replace(temporary, path)
    except OSError as e:
        print(f"p150a_kernels: could not store the result, the size will be checked again next time: {e}", file=sys.stderr)


@contextmanager
def forced(value):
    before, _forced[0] = _forced[0], value
    try:
        yield
    finally:
        _forced[0] = before


def divisors(n):
    return [v for v in range(1, n + 1) if n % v == 0]


def relative(got, want):
    return ((got.double() - want).norm() / want.norm()).item()


class Measure:
    """Everything that touches the card for one size. decide() holds the rules and only uses run, rounds, stock and errors, so it can be tested without a card."""

    def __init__(self, p, q, s, r, contiguous, t, device, seed=33, dtype=torch.bfloat16):
        self.p, self.q, self.s, self.r, self.t, self.first = p, q, s, r, t, s < r
        gen = torch.Generator().manual_seed(seed)
        rnd = lambda *shape, k=1.0: torch.randn(shape, generator=gen) * k
        x, g, w1, w2 = rnd(1, t, q * s).to(dtype), rnd(1, t, p * r).to(dtype), rnd(p, q, k=0.3), rnd(r, s, k=0.02)
        self.host = x, g, w1, w2
        put = lambda v: v.to(device)
        self.x, self.g, self.w1 = put(x), put(g), put(w1)
        uneven = lambda v: put(torch.ldexp(v.float(), torch.randint(-12, 13, v.shape, generator=gen)).to(v.dtype))
        self.uneven = uneven(x), uneven(g)  # for the comparison of bits
        self.w2 = put(w2.t().contiguous()) if contiguous else put(w2)  # the leaf as it is stored
        self.turned = contiguous
        eye = lambda n: put(torch.eye(n).repeat_interleave(32, 0))
        self.up_p, self.up_q, self.mask = eye(p), eye(q), put(torch.eye(32).repeat(p, q))
        self.true, self.parts = None, 1  # parts: into how many pieces the stock version has to be split

    def _leaves(self, x=None):
        x, w1, w2 = (v.detach().requires_grad_() for v in (self.x if x is None else x, self.w1, self.w2))
        return x, w1, w2, w2 if self.turned else w2.t()

    def _grads(self, y, x, w1, w2, g=None):
        dx, d1, d2 = torch.autograd.grad(y, (x, w1, w2), self.g if g is None else g)
        return dx, d1, d2.t() if self.turned else d2

    def run(self, value, base=False, piece=0):
        """[y, dX, dW1, dW2] on the CPU, exactly as training computes them. With base only [base + y]. piece: that many tokens at a time."""
        from .lokr import LoKrTile

        with own_graph(), forced(value):
            x, w1, w2, w2t = self._leaves()
            y = torch.cat([LoKrTile.apply(v, w1, w2t, self.first, self.up_p, self.up_q, self.mask, True, *((self.g,) if base else ())) for v in x.split(piece or self.t, -2)], -2)
            return [v.detach().cpu() for v in ((y,) if base else (y, *self._grads(y, x, w1, w2)))]

    def exact(self, part, kb, supply=-1):
        """y (part 0) or dX (part 1) of the separate programs for the uneven values, in fp32, with this block. kb None: dX of lokr_fused with this supply."""
        w1, w2t, f32, (x, g) = self.w1, self.w2 if self.turned else self.w2.t(), torch.float32, self.uneven
        with torch.no_grad():
            if kb is None:
                out = fused_backward(g, x, w1, w2t, suppliers=supply, dx_dtype=f32)[0]
            elif part == 0:
                k = dict(out_shape=self.g.shape, out_dtype=f32, kb=kb)
                out = mm_mix(mix(x, w1), w2t, q=self.p, **k) if self.first else mm_mix(x, w2t, w1, q=self.q, save_z=True, **k)[0]
            else:
                k = dict(out_shape=self.x.shape, out_dtype=f32, kb=kb)
                out = mm_mix(g, w2t.t(), w1, q=self.p, flip=True, save_z=True, **k)[0] if self.first else mm_mix(mix(g, w1, flip=True), w2t.t(), q=self.q, **k)
            return out.cpu()

    ROUNDS, CALLS = 5, 4  # how often every candidate is timed, and with how many calls each time

    def rounds(self, ways, part):
        """Seconds per call of these plans, one list per round. They run in turns and every other round backwards, so that a slow drift of the card hits all of them. part: 0 forward, 'add' forward with a base output, 1 backward."""
        from .lokr import LoKrTile

        sync, steps, out = registry.backend().synchronize, [], []
        base = (self.g,) if part == "add" else ()
        with own_graph():
            for way in ways:
                x, w1, w2, w2t = self._leaves()
                args = (x, w1, w2t, self.first, self.up_p, self.up_q, self.mask, True, *base)
                with forced(way):
                    y = LoKrTile.apply(*args)
                steps.append((lambda args=args: LoKrTile.apply(*args)) if part != 1 else (lambda y=y, leaves=(x, w1, w2): torch.autograd.grad(y, leaves, self.g, retain_graph=True)))
            for n in range(-1, self.ROUNDS):  # the first round compiles the programs and does not count
                took = {}
                for i in range(len(ways))[:: -1 if n % 2 else 1]:
                    with forced(ways[i]):
                        sync()
                        began = time.perf_counter()
                        for _ in range(self.CALLS):
                            steps[i]()
                        sync()
                        took[i] = (time.perf_counter() - began) / self.CALLS
                if n >= 0:
                    out.append([took[i] for i in range(len(ways))])
        return out

    def fastest(self, ways, part, keep=None):
        """The plan with the smallest median time. keep: the choice so far. It is only given up for a plan that was faster in every round."""
        if len(ways) == 1:
            return ways[0]
        rounds = self.rounds(ways, part)
        best = min(range(len(ways)), key=lambda i: statistics.median(r[i] for r in rounds))
        if keep in ways and not all(r[best] < r[ways.index(keep)] for r in rounds):
            return keep
        return ways[best]

    def stock_forward(self, x, w1, w2t, piece):
        from ..reference.lokr import stacked

        return torch.cat([stacked(v, w1, w2t.t(), self.up_p, self.up_q, self.mask, retile.Stack.apply, retile.Unstack.apply) for v in x.split(piece, -2)], -2)

    def stock(self, exact=False):
        """([y, dX, dW1, dW2], piece) of the stock operations. exact: for the uneven values, with y and dX not rounded to bf16 (the products inside are the same). If all tokens at once do not fit in L1 they are split; tokens do not mix, so y and dX stay the same calculation. (None, TOO_LARGE) if no split fits."""
        rows = self.t // 32
        for n in (v for v in PIECES if v >= self.parts):
            piece = -(-rows // n) * 32
            if n > rows:
                break
            self.parts = n
            try:
                with own_graph(), Waiting():
                    x, w1, w2, w2t = self._leaves(self.uneven[0].float() if exact else None)
                    y = self.stock_forward(x, w1, w2t, piece)
                    return [v.detach().cpu() for v in (y, *self._grads(y, x, w1, w2, self.uneven[1].float() if exact else None))], 0 if n == 1 else piece
            except RuntimeError as e:
                if "L1" not in str(e):
                    raise
        return None, TOO_LARGE

    def errors(self, got):
        """Relative error of [y, dX, dW1, dW2] against fp64."""
        if self.true is None:
            x, g, w1, w2 = self.host
            x, g, w1, w2 = x[0].double().unflatten(-1, (self.q, self.s)), g[0].double().unflatten(-1, (self.p, self.r)), w1.double(), w2.double()
            z, u = x @ w2.t(), w1.t() @ g
            self.true = [(w1 @ z).flatten(-2)[None], (u @ w2).flatten(-2)[None], torch.einsum("tpr,tqr->pq", g, z), u.flatten(0, 1).t() @ x.flatten(0, 1)]
        return [float("inf") if v is None else relative(v, w) for v, w in zip(got, self.true)]

    def decide(self, near=None, keep=None):
        """The plan for this size. near: the plan of a similar token count, taken over without timing if it passes. keep: the choice so far, see fastest()."""
        exact, piece = self.stock(exact=True)
        if exact is None:
            return Plan(False, piece=piece, note="the stock operations do not fit in L1 even in pieces, so there is nothing to compare with")
        want = self.stock()[0]
        allowed = [v * LIMIT for v in self.errors(want)]

        def same(part, kb, supply=-1):
            got = self._try(lambda: self.exact(part, kb, supply))
            return got is not None and check.same(got, exact[part])

        def close(part, kb):
            got = self._try(lambda: self.run(Plan(True, *((kb, 1) if part == 0 else (1, kb)))))
            return got is not None and self.errors(got)[part] <= allowed[part]

        def passes(value, bits):
            whole = self._try(lambda: self.run(value))
            if whole is None or not all(check.same(whole[i], want[i]) for i in (0, 1) if bits[i]):
                return False
            if not piece:
                return all(e <= a for e, a in zip(self.errors(whole), allowed))
            parts = self._try(lambda: self.run(value, piece=piece))
            return parts is not None and all(e <= a for e, a in zip(self.errors(parts), allowed)) and all(e <= a for e, a in zip(self.errors(whole), self.loose(allowed)))

        # Only the token count is new (image sizes): confirm the blocks and keep the rest
        if near is not None and all(same(i, kb) for i, kb in enumerate((near.kb, near.kb_back))) and (not near.fused or same(1, None, near.supply)) and passes(near, (True, True)):
            return near._replace(piece=piece)
        options, bits = [], []
        for part, width in enumerate((self.s, self.r)):
            found = [kb for kb in divisors(width // 32) if same(part, kb)]
            options.append(found or [kb for kb in divisors(width // 32) if close(part, kb)])
            bits.append(bool(found))
        if not all(options):
            return Plan(False, piece=piece, note="no accumulation block is as accurate as the stock version")
        kb = self.fastest([Plan(True, v, options[1][0]) for v in options[0]], 0, keep and Plan(True, keep.kb, options[1][0])).kb
        back = self.fastest([Plan(True, kb, v) for v in options[1]], 1, keep and Plan(True, kb, keep.kb_back)).kb_back
        tries = [Plan(True, kb, back, True, supply=v) for v in (-1, 1)] + [Plan(True, kb, back)]
        ways = [v for v in tries if (not v.fused or not self.first and (not bits[1] or same(1, None, v.supply))) and passes(v, bits)]
        if not ways:
            return Plan(False, piece=piece, note="the backward does not fit in L1 or its gradients are less accurate than those of the stock version")
        best = self.fastest(ways, 1, keep and keep._replace(add=True, piece=0, note=""))
        note = "" if all(bits) else "judged by the error against fp64, not by bits: " + ", ".join(n for n, b in zip(("y", "dX"), bits) if not b)
        return best._replace(add=self._adds(best, keep), piece=piece, note=note)

    def loose(self, allowed):
        """Limits for sums grouped differently from the stock version: three standard deviations of the ratio of two error norms over p*q values."""
        return [*allowed[:2], allowed[2] * (1 + 3 / (self.p * self.q) ** 0.5), allowed[3]]

    def _try(self, f):
        """None if it does not fit in L1."""
        try:
            return f()
        except Unsupported:
            return None
        except RuntimeError as e:
            if "L1" not in str(e):
                raise
            return None

    def _adds(self, value, keep):
        """Adding the base output inside the kernel for this size: same bits as adding separately, and not slower. It only takes a bf16 base."""
        if self.x.dtype != torch.bfloat16:
            return False
        one, two = value._replace(add=True), value._replace(add=False)
        got = self._try(lambda: self.run(one, base=True))
        return got is not None and check.same(got[0], self.run(two, base=True)[0]) and self.fastest([one, two], "add", keep and value._replace(add=keep.add)).add


class Waiting(TorchDispatchMode):
    """Waits for the card after every operation, forward and backward. The stock operations are meant to fail here when a size does not fit in L1, and the error only shows up later in the queue.
    If more operations are queued by then, they run without their input once the error has been raised, and the process can crash: a bug in the queue of Kohaku-TT 0.1.0, fixed in its 0.1.1 development builds."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        registry.backend().synchronize()
        return out


@contextmanager
def own_graph():
    """A graph of its own: the check can start inside the forward of an autograd function, under no_grad and under the hooks with which checkpoint counts saved tensors."""
    same = lambda v: v
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(same, same):
        yield
