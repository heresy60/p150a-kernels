"""Card test of tile_map_gemm, sum_gemm and multi_gemm. Reference: the GEMM after really copying the same input (cat, permutation, head merge). Pass = bits of the valid elements match."""
import json, os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); os.environ["KTT_GEMM"] = "1"
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R + "/python")
import kohakutt, torch
import p150a_kernels as pk
dev = kohakutt.device(0); g = torch.Generator().manual_seed(150); bf, f32 = torch.bfloat16, torch.float32
torch.set_grad_enabled(False)
bad, n = [], 0
def r(*s, dt=bf): return torch.randn(*s, generator=g).to(dt)
def tt(x): return x.to(dev)
def check(name, a, b):
    global n; n += 1
    a, b = a.cpu(), b.cpu()
    if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b) or not torch.isfinite(a).all():
        d = (a.double() - b.double()).abs() if a.shape == b.shape else None
        bad.append(name); print("DIFF", name, tuple(a.shape), a.dtype, tuple(b.shape), "max %.3g count %d first position %s" % (d.max(), (d > 0).sum(), (d > 0).nonzero()[0].tolist()) if d is not None and (d > 0).any() else "", flush=True)
def refuse(name, f, kind=(ValueError, RuntimeError)):
    global n; n += 1
    try: f(); bad.append(name); print("not refused", name)
    except kind: pass
one = lambda x, w, **k: pk.tile_map_gemm(x, w, **k)
which = sys.argv[1].split(",") if len(sys.argv) > 1 else ["tile_map_gemm", "sum_gemm", "multi_gemm"]
e = torch.arange(64 * 64).reshape(64, 64).remainder(251).to(bf)
check("position pattern HiFi4", one(tt(e), tt(torch.eye(64).to(bf)), fidelity="HiFi4"), e)
for sub, ns in (((1, 3), 9), ((3, 1), 4), ((2, 2), 4), ((1, 1), 5)):  # running over the end of a buffer, for every subblock shape
    pl, x, w = (6, ns, 1, 1, *sub), tt(r(6 * 32, 512)), tt(r(512, ns * 32)); w2 = tt(r(512, ns * 32))
    a = one(x, w, kb=4, plan=pl, grid=(1, 1)); check(f"subblock {sub}", a, one(x, w, kb=4, plan=(1, 1, 6, ns, 1, 1), grid=(1, 1))); b = one(x, w2, kb=4)
    check(f"subblock {sub} sum", pk.sum_gemm([(x, w), (x, w2)], kbs=[4, 4], plan=pl, grid=(1, 1)), a + b)
    check(f"subblock {sub} sum fp32", pk.sum_gemm([(x, w), (x, w2)], kbs=[4, 4], rounds=[bf, f32], plan=pl, grid=(1, 1)), pk.sum_gemm([(x, w), (x, w2)], kbs=[4, 4], rounds=[bf, f32], plan=(2, 1, 3, ns, 1, 1), grid=(1, 1)))
if "tile_map_gemm" in which:
    for lead in ((2, 48), (1,), (31,), (32,), (33,), (63,), (64,), (65,), (3, 33), (352,)):
        xs = [r(*lead, k) for k in (64, 96, 32)]; w = r(192, 128); full = torch.cat(xs, -1)
        t = [tt(x) for x in xs]; W, F = tt(w), tt(full)
        check(f"16 concat {lead}", pk.tile_map_gemm(t, W), one(F, W))
        check(f"16 = KTT {lead}", pk.tile_map_gemm(t, W), F @ W)
        p = torch.randperm(6, generator=g).tolist(); idx = torch.cat([torch.arange(32) + 32 * v for v in p])
        check(f"16 permutation {lead}", pk.tile_map_gemm(t, W, mapping=p), one(tt(full[..., idx].contiguous()), W))
    for b, h, tk, d in ((2, 3, 33, 64), (1, 48, 65, 128), (2, 2, 32, 32), (3, 4, 1, 32)):
        x, w = r(b, h, tk, d), r(h * d, 96)
        check(f"16 head {b, h, tk, d}", pk.tile_map_gemm(tt(x), tt(w), mapping="head_merge"), one(tt(x.transpose(1, 2).flatten(2).contiguous()), tt(w)))
    xs = [r(96, 64, dt=f32), r(96, 128, dt=f32)]; w = r(192, 64, dt=f32)
    check("16 fp32", pk.tile_map_gemm([tt(x) for x in xs], tt(w), fidelity="HiFi4"), one(tt(torch.cat(xs, -1)), tt(w), fidelity="HiFi4"))
    w = r(192, 64); st = tt(w.t().contiguous()); F = tt(torch.cat(xs, -1).to(bf)); check("16 W stored transposed", one(F, st.t()), F @ st.t())
    # Padding contamination: valid rows must stay the same after the padding of a 33-row tensor is filled with large values
    x = r(64, 64); dirty = tt(x); dirty[33:] = 1e30; w = tt(r(64, 32)); check("16 padding contamination", one(dirty, w).cpu()[:33], one(tt(x), w).cpu()[:33])
    a, w = tt(r(64, 64)), tt(r(64, 32)); refuse("K mismatch", lambda: one(a, tt(r(96, 32)))); refuse("repeated permutation", lambda: pk.tile_map_gemm([a], w, mapping=[0, 0]))
    refuse("K not aligned", lambda: one(tt(r(64, 40)), tt(r(40, 32)))); refuse("leading axis mismatch", lambda: pk.tile_map_gemm([a, tt(r(32, 64))], tt(r(128, 32)))); refuse("empty list", lambda: pk.tile_map_gemm([], w))
    refuse("CPU tensor", lambda: one(r(64, 64), r(64, 32)))
    for i in range(3): check(f"new address, new values {i}", one(tt(x := r(96, 96)), tt(w := r(96, 96))), tt(x) @ tt(w))
if "sum_gemm" in which:
    for ks in ((384,), (384, 256), (32, 384, 64), (64, 32, 96, 128)):
        for lead in ((2, 48), (33,), (352,)):
            xs, ws = [tt(r(*lead, k)) for k in ks], [tt(r(k, 160) * (1 if i == 0 else 1e-2)) for i, k in enumerate(ks)]
            ref = one(xs[0], ws[0])
            for x, w in zip(xs[1:], ws[1:]): ref = ref + one(x, w)
            if len(ks) <= 2: check(f"1 bf16 {ks} {lead}", pk.sum_gemm(zip(xs, ws)), ref)
            cat = torch.cat([w.cpu() for w in ws]); check(f"1 direct {ks} {lead}", pk.sum_gemm(zip(xs, ws), direct=True, kbs=[1] * len(ks)), one(tt(torch.cat([x.cpu() for x in xs], -1)), tt(cat), kb=1))
    from p150a_kernels import addcast
    x, w, h, b = tt(r(2, 64, 384)), tt(r(384, 160)), tt(r(2, 64, 32, dt=f32)), tt(r(32, 160, dt=f32) * 1e-2)
    check("1 bf16 + fp32 (adapter)", pk.sum_gemm([(x, w), (h, b)], out_dtype=bf, rounds=[bf, f32]), addcast.add(one(x, w), one(h, b)))
    check("1 bf16 + fp32 (adapter), reference", pk.sum_gemm([(x, w), (h, b)], out_dtype=bf, rounds=[bf, f32]), pk.sum_gemm([(x, w), (h, b)], out_dtype=bf, rounds=[bf, f32], mode="reference"))
    check("1 cancellation", pk.sum_gemm([(x, w), (x, tt(-w.cpu()))]), torch.zeros(2, 64, 160, dtype=bf) if kohakutt.current_numerics().fidelity == "HiFi2" else (x @ w) + (x @ tt(-w.cpu())))  # above HiFi2 the stock operations leave a little too
    refuse("1 N mismatch", lambda: pk.sum_gemm([(x, w), (x, tt(r(384, 32)))])); refuse("1 empty list", lambda: pk.sum_gemm([]))
if "multi_gemm" in which:
    for ns in ((96, 32, 64), (64, 96), (33, 1, 64, 95), (512, 32), (32,)):
        for lead in ((2, 48), (65,), (352,)):
            x, ws = tt(r(*lead, 128)), [tt(r(128, v)) for v in ns]
            for i, (a, w) in enumerate(zip(pk.multi_gemm(x, ws), ws)): check(f"19 {ns} {lead} output {i}", a, x @ w)
    w = tt(r(128, 64)); a, b = pk.multi_gemm(x, [w, w]); check("19 same W twice", a, b); refuse("19 K mismatch", lambda: pk.multi_gemm(x, [w, tt(r(96, 32))]))
calls = sum(s["calls"] for s in pk.stats())
print("checks", ",".join(which), n, "failed", len(bad), "dedicated programs run", calls, "fallbacks", dict(kohakutt.fallback_counts() or {}), flush=True); sys.exit(bool(bad))
