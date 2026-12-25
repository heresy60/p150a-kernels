"""External consumer: imports only the package from another folder (no model import) and runs tile_map_gemm -> multi_gemm, LoKr separate -> fused, LoRA up backward -> sum_gemm with other shapes. Argument: path of the package"""
import hashlib, os, sys
os.environ["KTT_GEMM"] = "1"; os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); sys.path.insert(0, sys.argv[1])
import kohakutt, torch, p150a_kernels as pk
from p150a_kernels import cases, lora
from p150a_kernels.backends import registry
dev = kohakutt.device(0); g = torch.Generator().manual_seed(8); r = lambda *s, dt=torch.bfloat16: torch.randn(*s, generator=g).to(dt).to(dev); bad = []
def ok(n, c, t=""): print("external", n, "PASS" if c else "FAIL", t); c or bad.append(n)
print("path", pk.__file__, hashlib.sha256(open(registry.backend().LIBRARY, "rb").read()).hexdigest()[:12])
xs, w, ws = [r(70, 32), r(70, 160)], r(192, 224), [r(224, 64), r(224, 352)]
y = {m: pk.multi_gemm(pk.tile_map_gemm(xs, w, mode=m), ws, mode=m) for m in ("reference", "auto")}; ok("tile_map_gemm -> multi_gemm bits", all(torch.equal(p.cpu(), q.cpu()) for p, q in zip(y["reference"], y["auto"])))
base = {"op": "lokr", "name": "b", "leading": [96], "a": [4, 6], "b": [160, 96], "order": "b_first", "scale": 1.5, "dtype": "bf16"}
for c in (base, {"op": "lokr_fused", "base": "b"}): ref, strict, _, check = cases.build(c, dev, 9, {"b": base}); ok(c['op'], *check(ref(), strict()))
G, H, B = r(1, 96, 288), r(1, 96, 32, dt=torch.float32), r(32, 288, dt=torch.float32) * 1e-2; dh, db = lora.lora_up_bwd(G, H, B); gh, gb = lora.lora_up_bwd(G, H, B, mode="reference")
ok("lora_up_bwd", all(((p.cpu() - q.cpu()).norm() / q.cpu().norm()).item() < 1e-2 for p, q in ((dh, gh), (db, gb))))
B2, X, W = (B - 1e-3 * db).contiguous(), r(1, 96, 128), r(128, 288); p = [(X, W), (H.to(torch.bfloat16), B2.to(torch.bfloat16))]; ok("lora_up_bwd -> sum_gemm bits with the updated B", torch.equal(pk.sum_gemm(p, mode="auto").cpu(), pk.sum_gemm(p, mode="reference").cpu()))
from p150a_kernels import auto; print("auto", auto.CHOICE); print("failed", bad); sys.exit(bool(bad))
