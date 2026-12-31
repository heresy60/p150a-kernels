"""Chooses a plan for LoKr sizes (autograd/lokr_sizes.py) and confirms it with other random values: bits of y and dX, errors of dW1 and dW2 against fp64, time against the stock operations.
python card_lokr_sizes.py TOKENS SIZE...   SIZE = P,Q,R,S with an optional t for a w2 that is stored transposed, e.g. 8,8,1728,576 or 8,8,576,576t
P150A_LOKR_FILE collects the results; tools/ship_lokr_sizes.py copies them into the package.
python card_lokr_sizes.py shipped [--stamp]   Confirms every size of the package for this core grid, without choosing anything. --stamp: if all of them pass, the package file names the present kernels as checked."""
import os
import sys
import tempfile
import time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
os.environ["KTT_GEMM"] = "1"
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..", v) for v in ("python", "tools")]
SHIPPED = sys.argv[1] == "shipped"
if SHIPPED:  # only what is in the package file: no results of this computer, and no new ones
    os.environ.update(P150A_LOKR_SIZES="known", P150A_LOKR_FILE=tempfile.mkdtemp() + "/none.json")
import kohakutt
import ship_lokr_sizes as ship
import torch
from record import ran

from p150a_kernels.autograd import lokr_sizes as L
from p150a_kernels.autograd.lokr import LoKrTile
from p150a_kernels.backends.kohakutt import COMMON

dev, bad, rows = kohakutt.device(0), [], []
if SHIPPED:
    data, jobs = ship.read(L.shipped()), []
    for key in data["sizes"]:
        grid, w1, w2, stored, tokens = key.split("|")
        if grid == "%dx%d" % L.core.grid_key():
            jobs.append((int(tokens), f"{w1},{w2}".replace("x", ",") + "t" * (stored == "sr"), data["sizes"][key]))
else:
    jobs = [(int(tokens), text, None) for tokens in sys.argv[1].split(",") for text in sys.argv[2:]]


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


for tokens, text, known in jobs:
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
    if known and way != L.Plan(**known):
        bad.append(f"{tokens} {text} did not run the plan of the package")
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
print("sizes", len(jobs), "failed", len(bad), bad)
if SHIPPED and "--stamp" in sys.argv:
    if bad or len(jobs) != len(data["sizes"]):
        sys.exit("not stamped: a size failed, or belongs to another core grid")
    if max(map(os.path.getmtime, ship.sources())) > os.path.getmtime(COMMON):
        sys.exit("not stamped: a source is newer than the library, run tools/build.sh first")
    ship.write(L.shipped(), {"made with": data["made with"], ship.CHECKED: ship.kernels(), "sizes": data["sizes"]})
    print("stamped", ship.kernels())
sys.exit(bool(bad))
