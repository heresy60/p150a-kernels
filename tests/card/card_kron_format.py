"""Bits of every LoKr path that expands w1, written as hashes, to compare two builds of the package.
python card_kron_format.py <package folder> <factor> <tokens,...> <out.json>"""
import hashlib
import json
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, os.path.join(sys.argv[1], "python"))
import kohakutt
import torch

import p150a_kernels
from p150a_kernels.ops import lokr as L

F, tokens, out = int(sys.argv[2]), [int(v) for v in sys.argv[3].split(",")], sys.argv[4]
assert p150a_kernels.__file__.startswith(os.path.realpath(sys.argv[1])), p150a_kernels.__file__
dev, bf, g, rows = kohakutt.device(0), torch.bfloat16, torch.Generator().manual_seed(3), {}
torch.set_grad_enabled(False)
W = 6144 // F
kb = {8: {768: 12, 192: 3, 2048: 8}, 16: {384: 2, 96: 3, 1024: 4}}[F]


def note(name, f):
    try:
        v = f()
    except (RuntimeError, p150a_kernels.config.Unsupported) as e:
        rows[name] = next((s.strip()[:90] for s in str(e).splitlines() if "fits in L1" in s or "grow to" in s), str(e)[:90])
        return
    v = v if isinstance(v, tuple) else (v,)
    rows[name] = [hashlib.sha256(t.cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes()).hexdigest()[:16] for t in v]


for T in tokens:
    for s, r in ((W, W), (W, W // 4), (16384 // F, W), (W, 16384 // F)):
        w1, w2t = (torch.randn(F, F, generator=g) * 0.3).to(dev), (torch.randn(r, s, generator=g) * 0.02).to(dev).t()
        x, y = (torch.randn(1, T, F * n, generator=g).to(bf).to(dev) for n in (s, r))
        base = torch.randn(1, T, F * r, generator=g).to(bf).to(dev)
        at = f"{T} S{s} R{r} "
        note(at + "mix", lambda: L.mix(x, w1))
        note(at + "mix flip", lambda: L.mix(y, w1, flip=True))
        note(at + "mm_mix", lambda: L.mm_mix(x, w2t, w1, q=F, out_shape=y.shape, kb=kb[s]))
        note(at + "mm_mix Z", lambda: tuple(L.mm_mix(x, w2t, w1, q=F, out_shape=y.shape, kb=kb[s], save_z=True)))
        note(at + "mm_mix add", lambda: L.mm_mix(x, w2t, w1, q=F, out_shape=y.shape, kb=kb[s], addend=base))
        note(at + "mm_mix flip", lambda: L.mm_mix(y, w2t.t(), w1, q=F, flip=True, out_shape=x.shape, kb=kb[r]))
        note(at + "fused", lambda: L.fused_backward(y, x, w1, w2t))
json.dump(rows, open(out, "w"), indent=1)
print(len(rows), "paths,", sum(isinstance(v, str) for v in rows.values()), "refused")
