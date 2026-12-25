"""Finds the kb that is bit-identical to the stock GEMM (KTT) on bfp8 weights, and prints the plan KTT chose."""
import json, os, sys
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20"); os.environ["KTT_GEMM"] = "1"; os.environ["KTT_GEMM_TRACE"] = "1"
sys.path.insert(0, "python")
import kohakutt, torch, p150a_kernels as pk
from kohakutt.block_float import block_float_
dev = kohakutt.device(0); g = torch.Generator().manual_seed(2); torch.set_grad_enabled(False); bf = torch.bfloat16; out = {}
for T in (1088, 4160):
    for k, n in ((6144, 6144), (6144, 1536), (6144, 16384), (16384, 6144)):
        for nk in (False, True):
            x = torch.randn(1, T, k, generator=g).to(bf).to(dev); w = block_float_((torch.randn(*((n, k) if nk else (k, n)), generator=g) * .02).to(bf).to(dev)); W = w.t() if nk else w
            sys.stderr.write(f"== {T} {k} {n} nk {nk}\n"); sys.stderr.flush(); ref = (x @ W).cpu(); hit = []
            for kb in (1, 2, 4, 8, 16, 3, 6, 12):
                try: hit += [kb] if torch.equal(pk.tile_map_gemm(x, W, kb=kb).cpu(), ref) else []
                except RuntimeError: pass
            out[f"{T} {k} {n} {'nk' if nk else 'kn'}"] = hit; sys.stderr.write(f"   matching kb {hit}\n"); sys.stderr.flush()
json.dump(out, open(f"runs/kb_bfp8_{sys.argv[1]}.json", "w"))
