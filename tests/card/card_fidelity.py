"""Do the kernels run in the fidelity in which the stock operations would run? What the programs really ran in comes from record.py.
python card_fidelity.py follow|layers|ring|replay ...    (all of them without an argument). The size of the errors in HiFi4 is measured by card_ranks.py and card_lokr_sizes.py under KTT_FIDELITY=HiFi4."""
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch
from record import ran
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from p150a_kernels import addcast, retile
from p150a_kernels.autograd import lokr, lokr_sizes, lora
from p150a_kernels.config import FIDELITY, Unsupported
from p150a_kernels.ops import attention_ring as ring
from p150a_kernels.ops import gemm
from p150a_kernels.ops import lokr as L
from p150a_kernels.ops import lora as A
from p150a_kernels.reference.lokr import stacked

torch.tt.get_amp_supported_dtype = lambda: [torch.bfloat16, torch.float32]  # checkpoint asks for it
dev, bad, n = kohakutt.device(0), [], 0
bf, f32, scope = torch.bfloat16, torch.float32, kohakutt.numerics
gen = torch.Generator().manual_seed(41)
rnd = lambda *s, by=1.0, dt=f32: (torch.randn(*s, generator=gen) * by).to(dt).to(dev)


def check(name, good, *note):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, *note, flush=True)


def cpu(v):
    return [t.detach().cpu() for t in (v if isinstance(v, (tuple, list)) else (v,))]


def same(a, b):
    return all(map(torch.equal, cpu(a), cpu(b)))


def raises(kind, f):
    try:
        f()
    except kind as e:
        return type(e) is kind
    return False


def follow():
    """Every kernel of the matrix products, LoRA and LoKr, called directly."""
    t, k = 1088, 1024
    x, w, w2, g, h, b = rnd(1, t, k, dt=bf), rnd(k, k, by=0.02, dt=bf), rnd(k, 96, by=0.02, dt=bf), rnd(1, t, k, dt=bf), rnd(1, t, 32), rnd(32, k, by=0.05)
    m1, m2t, z = rnd(8, 8, by=0.3), rnd(128, 128, by=0.02).t(), rnd(t // 32, 256, 128)
    calls = {  # name: (tested fidelities, programs, call)
        "tile_map_gemm": ("HiFi2 HiFi3 HiFi4", {"gemm"}, lambda **f: gemm.tile_map_gemm(x, w, **f)),
        "sum_gemm": ("HiFi2 HiFi3 HiFi4", {"gemm"}, lambda **f: gemm.sum_gemm([(x, w), (g, w)], **f)),
        "multi_gemm": ("HiFi2 HiFi3 HiFi4", {"gemm"}, lambda **f: gemm.multi_gemm(x, [w, w2], **f)),
        "lora_up_bwd": ("HiFi2 HiFi4", {"lora_up_bwd"}, lambda **f: A.lora_up_bwd(g, h, b, **f)),
        "mix": ("HiFi2 HiFi4", {"mix"}, lambda **f: L.mix(x, m1, **f)),
        "mm_mix": ("HiFi2 HiFi4", {"gemm"}, lambda **f: L.mm_mix(x, m2t, m1, q=8, out_shape=x.shape, **f)),
        "token_gram": ("HiFi2 HiFi4", {"contract"}, lambda **f: L.token_gram(z, z, m=128, n=128, **f)),
        "slice_gram": ("HiFi2 HiFi4", {"contract"}, lambda **f: L.slice_gram(g, z, p=8, q=8, r=128, **f)),
        "fused_backward": ("HiFi2 HiFi4", {"lokr_fused"}, lambda **f: L.fused_backward(g, x, m1, m2t, **f)),
    }
    for name, (tested, programs, call) in calls.items():
        ran()
        got = {}
        for level in FIDELITY:
            if level not in tested.split():
                with scope(fidelity=level):
                    check(f"{name}: {level} as the setting is refused", raises(Unsupported, call))
                check(f"{name}: {level} as an argument is refused", raises(Unsupported, lambda: call(fidelity=level)) and not ran())
                continue
            with scope(fidelity=level):
                got[level] = cpu(call())
            check(f"{name}: follows {level}", (now := ran()) == {(p, level) for p in programs}, now)
        ran()
        check(f"{name}: without a setting the process default", same(call(), got[kohakutt.current_numerics().fidelity]))
        for level in got:
            for other in got:
                ran()
                with scope(fidelity=other):
                    check(f"{name}: the argument {level} goes before the setting {other}", same(call(fidelity=level), got[level]) and ran() == {(p, level) for p in programs})
        check(f"{name}: HiFi2 and HiFi4 give other bits", not same(got["HiFi2"], got["HiFi4"]))
    for level in ("HiFi2", "HiFi4"):
        ran()
        with scope(fidelity=level):
            dh, db = A.lora_up_bwd_separate(g, h, b)
        check(f"lora_up_bwd_separate: dH in {level}, dB always in HiFi4", (now := ran()) == {("gemm", level), ("contract", "HiFi4")}, now)
    with scope(fidelity="HiFi4"):
        stock = x @ w
    for mode in ("reference", "auto"):
        ran()
        y = gemm.tile_map_gemm(x, w, mode=mode, fidelity="HiFi4")
        check(f"mode {mode} with the argument HiFi4 has the bits of the stock product in HiFi4", same(y, stock))
        check(f"mode {mode}: no program in another fidelity", {v for _, v in ran()} <= {"HiFi4"})
    s = [v.unsqueeze(0) if v.dim() == 2 else v for v in (gemm.sum_gemm([(x, w), (x, -w)], fidelity="HiFi4"),)]
    with scope(fidelity="HiFi4"):
        check("x W + x (-W) in HiFi4 leaves what the stock operations leave", same(s, (x @ w) + (x @ -w)))


def layers():
    """Forward, backward and the recomputation of a checkpoint, each in its own setting: the same programs as the stock operations would run, and errors like theirs."""
    t, k = 1088, 1024
    x, g = rnd(1, t, k, dt=bf), rnd(1, t, k, by=1e-3, dt=bf)
    eye, mask = torch.eye(8).repeat_interleave(32, 0).to(dev), torch.eye(32).repeat(8, 8).to(dev)

    def lora_case():
        w, a, b = rnd(k, k, by=0.02, dt=bf), rnd(32, k, by=k**-0.5), rnd(k, 32, by=0.05)

        def ours(x, a, b):
            kb = lora.sum_layout(x, lambda: F.linear(x.to(f32), a), b, w)
            if kb is None:
                raise Unsupported("no layout")
            return lora.SumUpDown.apply(x, a, b, w, kb, True, True)

        host = w.cpu().double().t()
        return ours, lambda x, a, b: addcast.AddCast.apply(F.linear(x, w), F.linear(F.linear(x.to(f32), a), b)), lambda x, a, b: x @ host + x @ a.t() @ b.t(), (x, a, b), g

    def lokr_case(r, s):
        x, g, w, m1, m2 = rnd(1, t, 8 * s, dt=bf), rnd(1, t, 8 * r, by=1e-3, dt=bf), rnd(8 * r, 8 * s, by=0.02, dt=bf), rnd(8, 8, by=0.3), rnd(r, s, by=0.02)
        host = w.cpu().double().t()
        return (lambda x, m1, m2: lokr.LoKrLinear.apply(x, m1, m2.t(), s < r, eye, eye, mask, True, w),
                lambda x, m1, m2: F.linear(x, w) + stacked(x, m1, m2, eye, eye, mask, retile.Stack.apply, retile.Unstack.apply), lambda x, m1, m2: x @ host + x @ torch.kron(m1, m2).t(), (x, m1, m2), g)

    class Wrapped(torch.nn.Module):
        def __init__(self, f):
            super().__init__()
            self.f = f

        def forward(self, *v):
            return self.f(*v)

    def run(f, leaves, g, how, first, second):
        """[y and the gradients], programs of the forward, programs of the backward."""
        leaves = [v.detach().requires_grad_() for v in leaves]
        ran()
        if how == "module with its own setting":
            module = Wrapped(f)
            kohakutt.numerics_for(module, fidelity=first)
            y = checkpoint(module, *leaves, use_reentrant=False)
        else:
            with scope(fidelity=first):
                y = f(*leaves) if how == "plain" else checkpoint(f, *leaves, use_reentrant=False)
        front = ran()
        with scope(fidelity=second):
            y.backward(g)
        return cpu([y, *(v.grad for v in leaves)]), front, ran()

    for name, (ours, stock, true, leaves, g) in (("LoRA", lora_case()), ("LoKr 192x128", lokr_case(192, 128)), ("LoKr 128x192", lokr_case(128, 192))):
        exact = [v.detach().cpu().double().requires_grad_() for v in leaves]
        y = true(*exact)
        y.backward(g.cpu().double())
        exact = [y.detach(), *(v.grad for v in exact)]
        error = lambda got: [((p.double() - q).norm() / q.norm()).item() for p, q in zip(got, exact, strict=True)]
        for first in ("HiFi2", "HiFi4"):  # what is remembered per size, so that no check is in the record below
            run(ours, leaves, g, "plain", first, first)
        level = lambda programs, v: {(p, v) for p, _ in programs}
        for first, second in (("HiFi2", "HiFi2"), ("HiFi2", "HiFi4"), ("HiFi4", "HiFi2"), ("HiFi4", "HiFi4")):
            _, front, back = run(ours, leaves, g, "plain", first, second)
            check(f"{name}: forward in {first}, backward() in {second}", front and back and front == level(front, first) and back == level(back, second), front, back)
            for how, again in (("plain", None), ("checkpoint", second), ("module with its own setting", first)):
                title = f"{name} {how}: forward in {first}, backward() in {second}"
                got, now, later = run(ours, leaves, g, how, first, second)
                check(f"{title}: programs", now == front and later == (back if again is None else back | level(front, again)), now, later)
                p, q = error(run(stock, leaves, g, how, first, second)[0]), error(got)
                limit = [1.02, 1.02, *((1.02, 1.02) if name == "LoRA" else (1.1, 1.1))]
                check(f"{title}: errors", all(v <= u * m for u, v, m in zip(p, q, limit)), p, q)
                print(f"{title} | error stock -> kernels", ", ".join(f"{u:.2e} -> {v:.2e}" for u, v in zip(p, q)), flush=True)
        if name != "LoRA":  # the size is met for the first time inside the backward, on the thread of autograd
            for key in [v for v in lokr_sizes.PLANS if "HiFi4" in v]:
                del lokr_sizes.PLANS[key]
            p, q = error(run(stock, leaves, g, "plain", "HiFi2", "HiFi4")[0]), error(run(ours, leaves, g, "plain", "HiFi2", "HiFi4")[0])
            check(f"{name}: checked inside the backward", any("HiFi4" in v for v in lokr_sizes.PLANS) and all(v <= u * m for u, v, m in zip(p, q, (1.02, 1.02, 1.1, 1.1))), p, q)
            for wanted in range(4):  # one gradient at a time: x, w1, w2, the base output
                for second in ("HiFi4", "LoFi"):
                    v = [u.detach().requires_grad_(i == wanted) for i, u in enumerate((*leaves, ours(*leaves).detach()))]
                    y = lokr.LoKrTile.apply(v[0], v[1], v[2].t(), leaves[2].shape[1] < leaves[2].shape[0], eye, eye, mask, True, v[3])
                    with scope(fidelity=second):
                        y.backward(g)
                    others = [u.grad for i, u in enumerate(v) if i != wanted]
                    near = same(v[3].grad, g) if wanted == 3 else wanted == 0 or ((v[wanted].grad.cpu().double() - exact[wanted + 1]).norm() / exact[wanted + 1].norm()).item() < 0.15  # dX here has no base part
                    check(f"{name}: only gradient {wanted}, backward() in {second}", v[wanted].grad is not None and others == [None] * 3 and near)
        for second in ("LoFi", "HiFi3"):  # the layer was not tested there, so its backward has to become the stock one
            p, (got, _, later) = error(run(stock, leaves, g, "plain", "HiFi2", second)[0]), run(ours, leaves, g, "plain", "HiFi2", second)
            q = error(got)
            check(f"{name}: forward in HiFi2, backward() in {second}: stock operations", all(v <= u * 1.02 for u, v in zip(p, q)) and not any(o in ("lora_up_bwd", "lokr_fused", "mix") for o, _ in later) and {v for _, v in later} <= {second, "HiFi4"}, p, q, later)

        def either(*v):
            try:
                return ours(*v)
            except Unsupported:
                return stock(*v)
        try:  # the forward has to use the stock operations and the recomputation could use the kernels: the right values or an error, but no other values
            q = error(run(either, leaves, g, "checkpoint", "LoFi", "HiFi2")[0])
            print(f"{name} checkpoint: forward in LoFi, backward() in HiFi2 gives", q)
            check(f"{name} checkpoint: forward in LoFi, backward() in HiFi2", all(v <= u * 1.1 for u, v in zip(error(run(stock, leaves, g, "checkpoint", "LoFi", "HiFi2")[0]), q)), q)
        except RuntimeError as e:
            print(f"{name} checkpoint: forward in LoFi, backward() in HiFi2 stops with an error:", str(e).strip().splitlines()[0][:150])
            check(f"{name} checkpoint: the error comes from checkpoint", "checkpoint" in str(e), e)
        ran()


def rings():
    """The ordinary ring takes the fidelity of its forward, the precise one is always HiFi4."""
    from kohakutt.torch_backend import varlen
    d = 128
    for heads, length in ((24, 1088), (4, 333)):
        g, q, k, v = (rnd(heads, length, d, by=by, dt=bf) for by in (1e-3, 1.5, 1.5, 1))
        s, cu = d**-0.5, (0, length)
        turn = lambda t: t.transpose(0, 1).contiguous()
        want, got = truth(*(t.cpu().double() for t in (g, q, k, v)), s), {}
        for level in ("HiFi2", "HiFi3", "HiFi4"):
            with scope(fidelity=level):  # only the forward is wrapped
                raw, lse = torch.ops.ktt._sdpa_varlen(turn(q), turn(k), turn(v), *varlen.plan(cu, cu, False, s, dev), list(cu), list(cu), False, s, True)[:2]
                rows = ring.rows(lse)
                plans = [t for side in (False, True) for t in varlen.plan(cu, cu, False, s, dev, key_side=side)]
                old = [turn(t) for t in torch.ops.ktt._sdpa_varlen_backward(turn(g), raw, turn(q), turn(k), turn(v), *plans, list(cu), list(cu), False, s)]
            back = lambda rows=rows, **more: ring.ordinary(g, q, k, v, turn(raw), rows, **more)
            name = f"ordinary ring {heads} {length} forward in {level}"
            check(f"{name}: rows() keeps it", rows.fidelity == level)
            ran()
            if level == "HiFi4":
                check(f"{name}: refused", raises(Unsupported, back) and not ran())
                continue
            got[level] = cpu(back())
            check(f"{name}: the backward runs in it too", (now := ran()) == {("attention_ring_bwd", level)}, now)
            with scope(fidelity="HiFi4"):
                check(f"{name}: whatever the setting is", same(back(), got[level]))
            check(f"{name}: lse with fidelity=", same(back(lse, fidelity=level), got[level]) and same(back(fidelity=level), got[level]))
            other = "HiFi3" if level == "HiFi2" else "HiFi2"
            ran()
            check(f"{name}: {other} as an argument is an error", raises(ValueError, lambda: back(fidelity=other)) and not ran())
            os.environ["P150A_ATTENTION_ORDINARY"] = other
            check(f"{name}: P150A_ATTENTION_ORDINARY={other} is an error", raises(ValueError, back) and not ran())
            os.environ["P150A_ATTENTION_ORDINARY"] = level
            check(f"{name}: P150A_ATTENTION_ORDINARY={level} is not", same(back(), got[level]))
            del os.environ["P150A_ATTENTION_ORDINARY"]
            check(f"{name}: a bare lse is an error", raises(ValueError, lambda: back(lse)))
            error = lambda r: [((a.cpu().double() - b).norm() / b.norm()).item() for a, b in zip(r, want)]
            p, e = error(old), error(got[level])
            # On random values the dq of the ring has 11 to 21% more error than the stock kernel in HiFi2 (less on inputs recorded in training, see docs/results.md)
            check(f"{name}: errors", all(v <= u * (1.25 if level == "HiFi2" else 1.02) for u, v in zip(p, e)), p, e)
            print(f"{name} | error of dq dk dv stock -> ring", ", ".join(f"{u:.3e} -> {v:.3e}" for u, v in zip(p, e)), flush=True)
        check(f"ordinary ring {heads} {length}: HiFi2 and HiFi3 give other bits", not same(got["HiFi2"], got["HiFi3"]))
    wide = [t.to(f32) for t in (g, q, k, v)]
    first = cpu(ring.precise(*wide))
    for level in ("LoFi", "HiFi2", "HiFi4"):
        ran()
        with scope(fidelity=level):
            check(f"precise ring: HiFi4 under {level}", same(ring.precise(*wide), first) and ran() == {("attention_ring_bwd", "HiFi4")})


def replay():
    """The ordinary ring in a checkpoint whose recomputation runs in another fidelity: out, the row statistics and the fidelity all have to come from the recomputation."""
    from kohakutt.torch_backend import varlen
    heads, length, d = 4, 1088, 128
    g, x, ws = rnd(1, length, heads * d, by=1e-3, dt=bf), rnd(1, length, heads * d, dt=bf), [rnd(heads * d, heads * d, by=0.066, dt=bf) for _ in range(3)]
    cu, s = (0, length), d**-0.5

    class Ring(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            q, k, v = (t.view(length, heads, d) for t in (q, k, v))
            out, lse = torch.ops.ktt._sdpa_varlen(q, k, v, *varlen.plan(cu, cu, False, s, dev), list(cu), list(cu), False, s, True)[:2]
            ctx.save_for_backward(q, k, v, out, *ring.rows(lse))
            return out.reshape(1, length, -1)

        @staticmethod
        def backward(ctx, g):
            *saved, lse, level = ctx.saved_tensors
            return tuple(t.reshape(1, length, -1) for t in ring.ordinary(g.view(length, heads, d), *saved, ring.Rows(lse, level), s, tokens=length))

    def run(first, second):
        leaf = x.detach().requires_grad_()
        with scope(fidelity=first):
            y = checkpoint(lambda t: Ring.apply(*(t @ w for w in ws)), leaf, use_reentrant=False)
        ran()
        with scope(fidelity=second):
            y.backward(g)
        return leaf.grad, {v for p, v in ran() if p == "attention_ring_bwd"}

    for first, second in (("HiFi3", "HiFi2"), ("HiFi2", "HiFi3")):
        got, level = run(first, second)
        check(f"ordinary ring in a checkpoint, forward in {first}, backward() in {second}: all from the recomputation", level == {second} and same(got, run(second, second)[0]), level)


def truth(g, q, k, v, scale):
    p = (q @ k.mT * scale).softmax(-1)
    t = g @ v.mT
    ds = p * (t - (p * t).sum(-1, True)) * scale
    return ds @ k, ds.mT @ q, p.mT @ g


for part in sys.argv[1:] or ("follow", "layers", "ring", "replay"):
    {"follow": follow, "layers": layers, "ring": rings, "replay": replay}[part]()
print("checks", n, "failed", len(bad), bad)
sys.exit(bool(bad))
