"""lora_up_bwd: values and times of the stock version (conversion + two mm), two separate programs, and the shared dY. python card_lora.py TOKENS"""
import os, sys, time
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "15"); os.environ["KTT_GEMM"] = "1"
R_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R_ + "/python")
import kohakutt, torch, p150a_kernels as pk
from p150a_kernels import lora as A, lokr as L
dev = kohakutt.device(0); g = torch.Generator().manual_seed(5); bf, f32 = torch.bfloat16, torch.float32; torch.set_grad_enabled(False)
rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item() if b.abs().max() else a.abs().max().item()
def ms(f, n=6):
    f(); f(); kohakutt.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    kohakutt.synchronize(); return (time.perf_counter() - t) * 1e3 / n
def same(G, H, B, k, ref):
    try: return torch.equal(A.lora_up_bwd_separate(G, H, B, kb=k)[0].cpu(), ref)
    except (RuntimeError, ValueError): return False  # a kb that does not fit in L1
bad = 0
for T in [int(v) for v in sys.argv[1].split(",")]:
    for N, r, zero in ((6144, 8, 0), (6144, 16, 0), (6144, 32, 0), (6144, 32, 1), (1536, 32, 0), (16384, 32, 0), (6144, 64, 0), (6144, 128, 0)):
        gy, h, b = torch.randn(1, T, N, generator=g).to(bf), torch.randn(1, T, r, generator=g), torch.randn(r, N, generator=g) * (0 if zero else .02); G, H, P = gy.to(dev), h.to(dev), b.t().contiguous().to(dev); B = P.t()
        def old():  # autograd of F.linear(h, B[N, r])
            with torch.enable_grad():
                hh, p = H.detach().requires_grad_(), P.detach().requires_grad_(); torch.nn.functional.linear(hh, p).backward(G.to(f32))
            return hh.grad, p.grad.t()
        th, tb = gy[0].double() @ b.double().t(), h[0].double().t() @ gy[0].double()
        try: A.lora_up_bwd(G, H, B)
        except ValueError as e: print(f'LORA {T} N{N} r{r} unsupported: {str(e)[-40:].strip()}'); continue
        o = [v.cpu() for v in old()]; n = [v.cpu() for v in A.lora_up_bwd(G, H, B)]; kb = next((k for k in (1, 2, 4, 8, 16, 3, 6, 12, 24) if N // 32 % k == 0 and same(G, H, B, k, o[0])), 0); s = [v.cpu() for v in A.lora_up_bwd_separate(G, H, B, kb=kb)] if r % 32 == 0 else o  # the two separate programs only if r is a multiple of 32
        e = lambda v: "%.3e %.3e" % (rel(v[0][0], th), rel(v[1], tb)); ok = rel(n[0][0], th) <= rel(o[0][0], th) * 1.02 + 1e-12 and rel(n[1], tb) <= rel(o[1], tb) * 1.02; bad += not ok
        print(f"LORA {T} N{N} r{r} B0 {zero} {'PASS' if ok else 'DIFF'} same bits (dH dB) shared {torch.equal(n[0], o[0])} {torch.equal(n[1], o[1])} separate {torch.equal(s[0], o[0])} {torch.equal(s[1], o[1])} kb {kb} | f64 stock {e(o)} shared {e(n)} separate {e(s)} | stock {ms(old):.3f} separate {ms(lambda: A.lora_up_bwd_separate(G, H, B, kb=kb)) if r % 32 == 0 else float("nan"):.3f} shared {ms(lambda: A.lora_up_bwd(G, H, B)):.3f} ms | {[v['plan'] for v in pk.stats() if v['plan'].startswith('lora')][-1][:90]}", flush=True)
print("failed", bad)
