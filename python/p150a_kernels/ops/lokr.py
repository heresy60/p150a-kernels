"""Device calls of LoKr as a factor product without expansion: separate programs, and the fused backward (intermediates pass through L1/NoC). Both can return the sum with the base output. Gradients are in autograd/lokr.py.

Layout: a flat [.., T, Q*S] has the same tile numbers as the stacked [T/32, Q*32, S] (S a multiple of 32). So stacking and unstacking move no tiles:
they just read and write the same numbers, and bf16 -> fp32 happens while reading (the value is unchanged)."""
import torch
from torch.utils.weak import WeakIdKeyDictionary

from ..config import Unsupported
from ..runtime import auto
from ..runtime import launch as core
from . import gemm


def mm_mix(x, w_sr, w1=None, *, q, out_shape, flip=False, out_dtype=torch.bfloat16, save_z=False, fidelity=None, kb=0, plan=None, grid=None, one_d=-1, addend=None):
    """Computes stack(x) @ w_sr (the intermediate Z stays in L1), multiplies by kron(w1, I32) from the left if w1 is given (w1^T with flip) and returns the flat layout out_shape.
    addend: a bf16 tensor of the output shape. The result is rounded to bf16 and addend + result is returned (bit-identical to the stock add). Nothing is modified in place.
    Flat or stacked, x has the same tiles. save_z also returns Z before the mix, [T/32, Q*32, R] fp32 (for the backward, packed from the same registers)."""
    w, turned = gemm._weight(w_sr)
    out = core.call("mm_mix", x, w, turned, w1, q, tuple(out_shape), flip, save_z, addend, out_dtype, core.fidelity(fidelity), kb, gemm._layout(plan, grid, one_d))
    return out if save_z else out[0]


def mix(x, w1, *, flip=False, stacked=False, out_shape=None, out_dtype=torch.float32, fidelity=None):
    """kron(w1, I32) @ stack(x) (w1 transposed with flip). x is flat [.., T, Q*S], or with stacked=True the stack [G, Q*32, S] itself. Without out_shape it returns the stacked [T/32, P*32, S].
    No separate stacking or format conversion."""
    return core.call("mix", x, w1, flip, stacked, out_shape, out_dtype, core.fidelity(fidelity))[0]


def token_gram(a, b, *, m, n, fidelity=None, kb=0, layout=-1, out_dtype=torch.float32):
    """sum_tokens a^T b -> [m, n]. The last axis of a and b is read in chunks of m and n (flat or stacked storage has the same tiles)."""
    return core.call("token_gram", a, b, m, n, out_dtype, core.fidelity(fidelity), kb, layout)[0]


def slice_gram(g, z, *, p, q, r, fidelity=None, kb=0, layout=-1):
    """sum_groups stack(g) @ stack(z)^T -> [p*32, q*32] (what the w1 gradient is made from). g [.., T, p*r], z [G, q*32, r] or flat [.., T, q*r]."""
    return core.call("slice_gram", g, z, p, q, r, core.fidelity(fidelity), kb, layout)[0]


def diagonals(tiles, scale=1.0):
    """[P*32, Q*32] fp32 -> [P, Q]: the sum of the diagonal of every tile, times scale. With the result of slice_gram this is the gradient of w1.
    The sum runs from the top in fp32. autograd/lokr.py does the same with stock products, whose last digits differ."""
    return core.call("diagonals", tiles, scale)[0]


def fused_backward(g, x, w1, w2t, *, fidelity=None, group_rows=0, half=0, suppliers=-1, dx_dtype=None):
    """lokr_fused. Computes (dX = U w2, dW2) in one program without writing U = kron(w1, I32)^T stack(g) to DRAM. dW2 keeps the operand order of the stock version:
    U^T X if w2 is stored as [R, S], X^T U if it is stored transposed. The returned shape is always [S, R].
    suppliers: -1/0 all cores of a group take turns building U, 1 only cores without an S column build it (on 12x10: 110 compute + 10 supply).
    dx_dtype: dtype of dX (default: that of x)."""
    w, turned = gemm._weight(w2t)
    dx, dw = core.call("lokr_fused", g, x, w1, w, turned, dx_dtype, core.fidelity(fidelity), group_rows, half, suppliers)
    return dx, dw.t() if turned else dw


def gemm_add(g, weight, acc, kb=16):
    """bf16(g @ weight) + acc. Uses the addend of the GEMM engine so that the product is not written to DRAM and read back just to be added.
    With the stock K accumulation block (4 for long products) plus the addition buffers in L1 it would be slower than the stock version, so it uses 16. A few elements can therefore differ in the last digit.
    Once per shape it is compared with the stock version; if more than 1 in 100,000 elements differ, or any differs by more than two bf16 steps (relative to the size before adding), the stock order is used. tests/card/card_reuse.py checks the error against fp64."""
    plain = lambda g, acc: g @ weight + acc
    ours = lambda g, acc: mm_mix(g, weight, None, q=1, out_shape=tuple(acc.shape), kb=kb, addend=acc)
    if _close(auto.key_of("gemm_add", (g.numel() // g.shape[-1], *weight.shape, core.tile_bytes(weight), kb)), g, acc, weight, plain, ours):
        return ours(g, acc)
    return plain(g, acc)


def _close(key, g, acc, weight, plain, ours):
    if key not in auto.CHOICE:
        gen = torch.Generator().manual_seed(31)  # if the adapter starts at zero, acc is all zero in the first step, so compare on random values
        t = [(torch.randn(v.shape, generator=gen) * k).to(v.dtype).to(v.device) for v, k in ((g, 1.0), (acc, weight.shape[0] ** 0.5 * 0.02))]
        try:
            p, q = plain(*t).cpu(), ours(*t).cpu()
        except Unsupported as e:
            auto.CHOICE[key] = str(e)
        else:
            off = p != q
            size = p[off].float().abs() + t[1].cpu()[off].float().abs()  # some sums cancel, so measure against the size before adding
            far = ((p[off].float() - q[off].float()).abs() > size * 2**-6).any()
            auto.CHOICE[key] = 1 if off.sum().item() <= p.numel() * 1e-5 and not far else f"{off.sum().item()} elements differ from the stock result"
    return isinstance(auto.CHOICE[key], int)


_MATRIX = {}  # content of the permutation -> matrix. All layers use the same permutation, so only one copy is uploaded
_OF = WeakIdKeyDictionary()  # permutation -> (its version, matrix), so that the content is not read from the card in every call


def _matrix(order):
    """The 0/1 matrix P [N, N] bf16 with x @ P == x.index_select(-1, order). A permutation that was made in inference mode must not be changed in place afterwards, nothing would tell."""
    version = None if order.is_inference() else order._version  # a change in place raises it. Tensors made in inference mode have none
    made = _OF.get(order)
    if made is None or made[0] != version:
        at = order.cpu()
        key = (str(order.device), *at.tolist())
        if key not in _MATRIX:
            _MATRIX[key] = torch.eye(len(at))[at].t().contiguous().to(torch.bfloat16).to(order.device)
        made = _OF[order] = version, _MATRIX[key]
    return made[1]


def permute(x, order, base=None):
    """x.index_select(-1, order) as a product with a permutation matrix (plus base if given). It multiplies only by 0 and 1 in HiFi4, so the values do not change.
    Two exceptions: an inf turns places multiplied by 0 into nan, and values below 1e-36 can lose low bits. Raises Unsupported if it cannot be used."""
    n = x.shape[-1]
    if not core.on_card(x) or x.dtype != torch.bfloat16 or n % 32 or len(order) != n:
        raise Unsupported("only bf16 on the card with a full permutation of a width that is a multiple of 32")
    p = _matrix(order)
    go = lambda x, base: gemm.tile_map_gemm(x, p, fidelity="HiFi4") if base is None else mm_mix(x, p, None, q=1, out_shape=tuple(x.shape), fidelity="HiFi4", addend=base)
    plain = lambda x, base: x.index_select(-1, order) if base is None else base + x.index_select(-1, order)
    box = []

    def draw():
        if not box:
            gen = torch.Generator().manual_seed(32)
            box.extend(None if t is None else torch.randn(t.shape, generator=gen).to(t.dtype).to(t.device) for t in (x, base))
        return box

    if auto.pick("permutation", (x.numel() // n, n, base is not None), lambda: plain(*draw()), lambda _: go(*draw()), (0,)) is None:
        raise Unsupported("bits differ from the stock result")
    return go(x, base)
