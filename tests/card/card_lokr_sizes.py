"""Chooses a plan for LoKr sizes (autograd/lokr_sizes.py) and confirms it with other random values: bits of y and dX, errors of dW1 and dW2 against fp64, time against the stock operations.
python card_lokr_sizes.py TOKENS SIZE...   SIZE = P,Q,R,S with an optional t for a w2 that is stored transposed, e.g. 8,8,1728,576 or 8,8,576,576t
P150A_LOKR_FILE collects the results; tools/ship_lokr_sizes.py copies them into the package."""
import os
import sys
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
import kohakutt
import torch
from record import ran

from p150a_kernels.autograd import lokr_sizes as L
from p150a_kernels.autograd.lokr import LoKrTile

dev, bad, rows = kohakutt.device(0), [], []


def ms(f, k=5):
    f()
    best = 1e9
    for _ in range(3):
        kohakutt.synchronize()
        t = time.perf_counter()
        for _ in range(k):
            f()
        kohakutt.synchronize()
        best = min(best, (time.perf_counter() - t) * 1e3 / k)
    return best


for tokens in [int(v) for v in sys.argv[1].split(",")]:
    for text in sys.argv[2:]:
        p, q, r, s = map(int, text.rstrip("t").split(","))
        m = L.Measure(p, q, s, r, text.endswith("t"), tokens, dev, seed=71)
        t0 = time.perf_counter()
        try:
            way = L.plan(m.w1, m.w2 if m.turned else m.w2.t(), m.x)
        except L.Unsupported as e:
            bad.append(f"{tokens} {text} refused")
            print(f"SIZE {tokens} {text} REFUSED {e}", flush=True)
            continue
        took = time.perf_counter() - t0
        want, piece = m.stock()
        got = m.run(way)
        e0, e1 = m.errors(want), m.errors(got)
        bits = [torch.equal(a, b) for a, b in zip(got, want)]
        exact = m.stock(exact=True)[0]
        uneven = [m._try(lambda i=i, kb=kb: m.exact(i, kb, way.supply)) for i, kb in enumerate((way.kb, None if way.fused else way.kb_back))]  # before rounding to bf16. Taking more L1 than training, they may not fit
        fine = [v is not None and torch.equal(v, e) for v, e in zip(uneven, exact)]
        limits = [v * 1.03 for v in e0]
        ok = all(b or way.note for b in bits[:2] + fine) and all(b <= a for a, b in zip(m.loose(limits) if piece else limits, e1)) and piece == way.piece
        if piece:  # the same pieces as the stock version: the sums are grouped alike, so the strict limit applies
            e2 = m.errors(m.run(way, piece=piece))
            ok &= all(b <= a for a, b in zip(limits, e2))
            way = way._replace(note=f"in the same pieces dW1 {e2[2]:.3e} dW2 {e2[3]:.3e} {way.note}")

        def both(ours, base=m.g):
            with torch.enable_grad():
                x, w1, w2, w2t = m._leaves()
                if ours:
                    with L.forced(way):
                        y = LoKrTile.apply(x, w1, w2t, m.first, m.up_p, m.up_q, m.mask, True, base)
                else:
                    y = base + m.stock_forward(x, w1, w2t, piece or tokens)
                m._grads(y, x, w1, w2)

        a, b = ms(lambda: both(False)), ms(lambda: both(True))
        if not ok:
            bad.append(f"{tokens} {text}")
        print(f"SIZE {tokens} {text} {'PASS' if ok else 'DIFF'} kb {way.kb}/{s // 32} back {way.kb_back}/{r // 32} 13 {'on' if way.fused else 'off'} 21 {'on' if way.add else 'off'} piece {piece} | same bits y {bits[0]} dX {bits[1]} fp32 {fine[0]} {fine[1]} | "
              f"error stock/ours y {e0[0]:.4e}/{e1[0]:.4e} dX {e0[1]:.4e}/{e1[1]:.4e} dW1 {e0[2]:.3e}/{e1[2]:.3e} dW2 {e0[3]:.3e}/{e1[3]:.3e} | forward+backward {a:.2f} -> {b:.2f} ms ({100 * (b / a - 1):+.0f}%) | check {took:.1f} s {way.note}", flush=True)
        del m, want, got
now, record = kohakutt.current_numerics().fidelity, ran()
print("the programs ran in", sorted(record))
if {v for _, v in record} != {now}:
    bad.append(f"a program did not run in {now}")
print("failed", len(bad), bad)
sys.exit(bool(bad))
