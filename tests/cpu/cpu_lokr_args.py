"""Does the backward of LoKrTile return as many values as it received when called with different argument counts (no card, stand-ins with the right shapes)? python cpu_lokr_args.py
When the base output was added as an argument (base), the backward of callers without it broke once (2026-12-23)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
from p150a_kernels.autograd import lokr as L

P, Q, S, R, T = 4, 2, 64, 96, 64
n, bad = 0, []


def mm_mix(x, w, w1=None, *, q, out_shape, out_dtype=torch.bfloat16, save_z=False, addend=None, **_):
    y = torch.ones(out_shape, dtype=out_dtype) + (0 if addend is None else addend)
    return (y, torch.ones(1)) if save_z else y


L.mm_mix, L.mix = mm_mix, lambda x, w1, flip=False: torch.ones(1)
L.kb_for, L._gram = (lambda *a: 1), (lambda a, b, w2t: torch.ones(w2t.shape))
L.slice_gram = lambda *a, p, q, **k: torch.ones(p, q)
L.fused_backward = lambda g, x, w1, w2t, suppliers: (torch.ones(x.shape, dtype=x.dtype), torch.ones(w2t.shape))
for first in (False, True):
    for extra in ((), (False,), (True,), (False, None), (True, None), (True, "base")):
        for frozen in (None, 0, 1, 2):  # also with each gradient not needed in turn
            leaf = [t.requires_grad_(i != frozen) for i, t in enumerate((torch.ones(1, T, Q * S, dtype=torch.bfloat16), torch.ones(P, Q), torch.ones(S, R)))]
            base = torch.ones(1, T, P * R, dtype=torch.bfloat16, requires_grad=True)
            rest = [base if v == "base" else v for v in extra]
            name = f"first {first} arguments {7 + len(extra)} {extra} frozen {frozen}"
            n += 1
            try:
                y = L.LoKrTile.apply(*leaf, first, torch.eye(P), torch.eye(Q), torch.ones(P, Q), *rest)
                g = torch.full_like(y, 3)
                y.backward(g)
                ok = all((t.grad is None) == (i == frozen) and (t.grad is None or t.grad.shape == t.shape) for i, t in enumerate(leaf))
                ok &= torch.equal(base.grad, g) if "base" in extra else base.grad is None
            except Exception as e:  # noqa: BLE001
                ok, name = False, f"{name}: {type(e).__name__} {e}"
            if not ok:
                bad.append(name)
print("checks", n, "failed", len(bad), bad[:3])
sys.exit(bool(bad))
