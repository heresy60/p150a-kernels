import os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, "python")
import kohakutt, torch, p150a_kernels as pk
from p150a_kernels import addcast
dev = kohakutt.device(0); g = torch.Generator().manual_seed(1); bf, f32 = torch.bfloat16, torch.float32
a, b = (torch.randn(256, 256, generator=g) * 20).to(bf), (torch.randn(256, 256, generator=g)).to(bf)
eye = torch.eye(256).to(bf).to(dev); A, B = a.to(dev), b.to(dev)
exact = a.double() + b.double(); cpu = a + b
ulp = torch.maximum(exact.abs(), torch.tensor(1e-30, dtype=torch.float64)).log2().floor().exp2() / 128
for name, y in (("torch CPU", cpu), ("KTT add", (A + B).cpu()), ("add_cast", addcast.add(A, b.float().to(dev)).cpu()), ("sum_gemm", pk.sum_gemm([(A, eye), (B, eye)], fidelity="HiFi4").cpu())):
    e = (y.double() - exact).abs() / ulp
    print(name, "differ from CPU", int((y != cpu).sum()), "max error %.3f ulp, mean %.4f ulp" % (e.max(), e.mean()), "of the exact ties toward zero %d / all %d" % ((y.double().abs() < exact.abs())[(e - .5).abs() < 1e-9].sum(), ((e - .5).abs() < 1e-9).sum()))
