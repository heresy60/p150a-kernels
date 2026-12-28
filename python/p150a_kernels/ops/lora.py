"""Backward of the LoRA up projection (reads each dY tile once and returns dH and dB together), and the LoRA down projection (no fp32 copy of the bf16 x)."""
import torch

from ..config import Unsupported
from ..reference import lora as reference
from ..runtime import auto
from ..runtime import launch as core
from ..runtime.launch import plain
from . import gemm


@auto.scoped
def lora_up_bwd(g, h, b_rn, *, scale=1.0, mode="strict", fidelity=None, block=0):
    """dH = g @ B^T, dB = h^T @ g. g [.., M, N], h [.., M, r], B [r, N] -> (dH [.., M, r], dB [r, N]) fp32.
    If B is a transposed view of [N, r] storage (F.linear(h, B)), it computes g^T @ h in the order of the stock autograd and views it transposed.
    scale must be 1 (if the stock version scales g first, pass the scaled g)."""
    r, n = b_rn.shape
    if g.shape[-1] != n or h.shape[-1] != r or g.shape[:-1] != h.shape[:-1] or g.dim() < 2:
        raise ValueError(f"shapes do not match: g {tuple(g.shape)}, h {tuple(h.shape)}, B {tuple(b_rn.shape)}")
    if mode == "reference":
        return reference.up_bwd(g, h, b_rn, scale)
    if scale != 1:
        raise Unsupported("scale must be 1")
    if n % 32 or g.shape[-2] % 32:  # the padding columns of r only touch the padding columns of dH and padding rows of dB, so any r works
        raise Unsupported("M and N must be multiples of 32")
    g, h = plain(g), plain(h)
    b, nr = gemm._weight(b_rn, r)
    spec = [core.FIDELITY[core.fidelity(fidelity, "lora")], g.numel() // 32 // n, n // 32, core.tiles(r), core.tile_bytes(g), core.tile_bytes(h), core.tile_bytes(b), block, int(nr)]
    sizes = [h.dim(), *h.shape, 2, *((n, r) if nr else (r, n))]
    dh, db = core.launch("lora_up_bwd", [g, h, b], spec, sizes, [core.SCALAR[torch.float32]] * 2)
    return dh, db.t() if nr else db


def lora_up_bwd_separate(g, h, b_rn, *, kb=0, fidelity=None):
    """lora_up_bwd as two programs, one for dH and one for dB. Slower than lora_up_bwd where that fits, but each needs less L1, so it takes ranks that lora_up_bwd refuses (there 2 to 3 times faster than the stock operations).
    dB is h^T @ g: in the operand order of the stock autograd (g^T @ h) a wide N does not fit in L1. At HiFi2 this order has 1.4 times the error of the stock version, at HiFi4 about a tenth of it, for 1 to 4% more time. So dB is always computed in HiFi4, and `fidelity` is that of dH.
    dH is bit-identical to the stock version if kb is its K accumulation block."""
    from .lokr import token_gram

    r, n = b_rn.shape
    if r % 32 or n % 32 or g.shape[-2] % 32:
        raise Unsupported("M, N and r must be multiples of 32")
    return gemm.tile_map_gemm(g, b_rn.t(), out_dtype=torch.float32, kb=kb, fidelity=core.fidelity(fidelity, "lora")), token_gram(h, g, m=r, n=n, fidelity="HiFi4")


def _kbs(k):
    """K accumulation blocks (tiles) that lora_down tries. Chosen once per shape and grid by comparing bits with the stock version. For a short K (dA at 1088 tokens) the stock version accumulates in one or two blocks."""
    return 2, 4, 1, 8, 16, -(-k // 64), k // 32


def _down(x, a, wide):
    if x.device.type != "tt" or x.dtype != torch.bfloat16 or a.dtype != torch.float32:
        raise Unsupported("only bf16 x and fp32 A on the card")
    gx, gy = core.grid_key()[:2] if wide else (0, 0)
    spread = wide and core.rows(x.shape) >= gx * gy
    go = lambda k: gemm.tile_map_gemm(x, a.t(), out_dtype=a.dtype, kb=k, **({"one_d": 1} if spread else {}))
    kb = auto.pick("lora_down all cores" if spread else "lora_down", (x.numel() // x.shape[-1], *a.shape), lambda: torch.nn.functional.linear(x.to(a.dtype), a), go, _kbs(x.shape[-1]))
    if kb is None:
        raise Unsupported("no bit-identical layout")
    return go, kb


def lora_down(x, a, wide=False):
    """F.linear(x.to(fp32), A). x bf16 [.., M, K], A fp32 [r, K] -> fp32 [.., M, r]. Raises Unsupported if no bit-identical layout exists.
    wide: the output is so narrow that the automatic layout uses a single line of cores. With at least as many tile rows as cores, the rows are spread over all cores (for shorter inputs handing out the data costs more)."""
    go, kb = _down(x, a, wide)
    return go(kb)


def can_lora_down(x, a, wide=False):
    """Can lora_down take this shape? A new shape is compared with the stock version here."""
    try:
        with torch.no_grad():
            return bool(_down(x, a, wide))
    except Unsupported:
        return False


def lora_down_bwd(g, x, a, need=(True, True)):
    """(dX bf16, dA fp32) of lora_down. The stock version writes dX in fp32 and converts it to bf16, and reads an fp32 copy of x for dA. A side without a matching layout uses the stock operation."""
    flat = lambda t: t.reshape(-1, t.shape[-1])
    plain = (lambda g: torch.ops.aten.linear_backward(x.to(a.dtype), g, a, [True, False, False])[0].to(x.dtype),
             lambda g: torch.ops.aten.linear_backward(x.to(a.dtype), g, a, [False, True, False])[1])
    ours = (lambda g, k: gemm.tile_map_gemm(g, a, out_dtype=x.dtype, kb=k), lambda g, k: gemm.tile_map_gemm(flat(g).t().contiguous(), flat(x), out_dtype=a.dtype, kb=k))
    out = [None, None]
    for i, name in enumerate(("29 dX", "29 dA")):
        if need[i]:
            # Compare on random values. B of LoRA starts at zero, so g is all zero in the first step, and with zeros every layout looks right
            trial = lambda: torch.randn(g.shape, generator=torch.Generator().manual_seed(29)).to(g.dtype).to(g.device)
            box = []
            draw = lambda: box[0] if box else (box.append(trial()), box[0])[1]
            kb = auto.pick(name, (g.numel() // g.shape[-1], *a.shape), lambda: plain[i](draw()), lambda k: ours[i](draw(), k), _kbs(g.shape[-1] if i == 0 else g.numel() // g.shape[-1]))
            out[i] = plain[i](g) if kb is None else ours[i](g, kb)
    return tuple(out)


def lora_dx(g, dh, x, a, weight):
    """dX of base and adapter in one step: bf16(g @ weight) + bf16(dh @ A). Not a new kernel but sum_gemm.
    Uses only K accumulation blocks that are bit-identical to the stock version (two separate products, then a sum); without one it computes in the stock order."""
    second = (1,) if a.shape[0] <= 32 else (2, 1, 4)
    tries = [(k, j) for k in (4, 16, 8, 2, 1, 12, 6, 3) for j in second]
    plain = lambda g, dh: g @ weight + lora_down_bwd(dh, x, a, (True, False))[0]
    side = a if weight.is_contiguous() else a.t().contiguous().t()  # Weights inside one program must be stored in the same direction. A is small, so make a transposed copy
    ours = lambda g, dh, i: gemm.sum_gemm([(g, weight), (dh, side)], out_dtype=x.dtype, rounds=[x.dtype] * 2, kbs=list(tries[i]))
    box = []

    def draw():  # random values for the same reason as in lora_down (dh is all zero in the first step)
        if not box:
            gen = torch.Generator().manual_seed(30)
            box.extend(torch.randn(t.shape, generator=gen).to(t.dtype).to(t.device) for t in (g, dh))
        return box

    i = auto.pick("LoRA dX", (g.numel() // g.shape[-1], *weight.shape, a.shape[0], core.tile_bytes(weight)), lambda: plain(*draw()), lambda k: ours(*draw(), k), range(len(tries)))
    return plain(g, dh) if i is None else ours(g, dh, i)
