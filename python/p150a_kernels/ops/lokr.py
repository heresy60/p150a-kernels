"""Device calls of LoKr as a factor product without expansion: separate programs, and the fused backward (intermediates pass through L1/NoC). Both can return the sum with the base output. Gradients are in autograd/lokr.py.

Layout: a flat [.., T, Q*S] has the same tile numbers as the stacked [T/32, Q*32, S] (S a multiple of 32). So stacking and unstacking move no tiles:
they just read and write the same numbers, and bf16 -> fp32 happens while reading (the value is unchanged)."""
import torch
from torch.utils.weak import WeakIdKeyDictionary

from ..config import Unsupported
from ..runtime import auto
from ..runtime import launch as core
from ..runtime.launch import plain
from . import gemm


def _level(fidelity):
    return core.FIDELITY[core.fidelity(fidelity, "lokr")]


def mm_mix(x, w_sr, w1=None, *, q, out_shape, flip=False, out_dtype=torch.bfloat16, save_z=False, fidelity=None, kb=0, plan=None, grid=None, one_d=-1, addend=None):
    """Computes stack(x) @ w_sr (the intermediate Z stays in L1), multiplies by kron(w1, I32) from the left if w1 is given (w1^T with flip) and returns the flat layout out_shape.
    addend: a bf16 tensor of the output shape. The result is rounded to bf16 and addend + result is returned (bit-identical to the stock add). Nothing is modified in place.
    Flat or stacked, x has the same tiles. save_z also returns Z before the mix, [T/32, Q*32, R] fp32 (for the backward, packed from the same registers)."""
    s, r = w_sr.shape
    rows = x.numel() // (32 * s)
    if s % 32 or r % 32 or rows * 32 * s != x.numel() or rows % q or x.shape[-1] not in (s, q * s) or x.shape[-2] % 32:
        raise Unsupported(f"shapes do not match: x {tuple(x.shape)}, w {tuple(w_sr.shape)}, Q {q}")
    p = 0 if w1 is None else w1.shape[1 if flip else 0]
    if w1 is not None and (w1.dtype != torch.float32 or w1.shape[0 if flip else 1] != q or max(w1.shape) > 16):
        raise Unsupported("w1 must be fp32 [P, Q] with sides up to 16")
    if w1 is None and save_z:
        raise ValueError("without a mix, Z is the output itself")
    if addend is not None and (tuple(addend.shape) != tuple(out_shape) or addend.dtype != torch.bfloat16 or out_dtype != torch.bfloat16 or core.storage_format(addend).startswith("bfp")):
        raise Unsupported(f"the addend must be bf16 in the shape of the output: {tuple(addend.shape)} {addend.dtype}, output {tuple(out_shape)} {out_dtype}")
    x = plain(x)
    w, nk = gemm._weight(w_sr, s)
    seg = gemm._seg(s // 32, [s // 32], core.tile_bytes(x), core.tile_bytes(w), kb=kb)
    spec = gemm._spec(rows, [seg], [r // 32], out_dtype, fidelity=core.fidelity(fidelity, "lokr"), w_nk=nk, plan=plan, grid=grid, one_d=one_d) + ([p, q, int(save_z), int(flip)] if p else [])
    if addend is not None:
        spec += ([] if p else [0] * 4) + [1]
    shapes = [tuple(out_shape)] + ([(rows // q, q * 32, r)] if save_z else [])
    out = gemm._launch([x, w] + ([plain(w1)] if p else []) + ([] if addend is None else [plain(addend)]), spec, shapes, out_dtype, [out_dtype] + ([torch.float32] if save_z else []))
    return out if save_z else out[0]


def _run(op, tensors, spec, shapes, dtypes):
    sizes = [v for s in shapes for v in (len(s), *s)]
    return core.launch(op, tensors, spec, sizes, [core.SCALAR[d] for d in dtypes])


def mix(x, w1, *, flip=False, out_shape=None, out_dtype=torch.float32, fidelity=None):
    """kron(w1, I32) @ stack(x) (w1 transposed with flip). Given a flat x [.., T, Q*S] or a stacked [G, Q*32, S] without out_shape, returns
    the stacked [T/32, P*32, S]. No separate stacking or format conversion."""
    p, q = reversed(w1.shape) if flip else w1.shape
    if w1.dtype != torch.float32 or max(p, q) > 16:
        raise Unsupported("w1 must be fp32 with sides up to 16")
    kt_all = x.numel() // 1024  # total number of tiles
    if x.shape[-1] % 32 or x.shape[-2] % 32:
        raise Unsupported("multiples of 32 only")
    stacked = x.dim() == 3 and x.shape[-2] == q * 32 and out_shape is not None and len(out_shape) != 3
    s = x.shape[-1] if stacked else x.shape[-1] // q
    if not stacked and (x.shape[-1] % q or s % 32):
        raise Unsupported("S must be a multiple of 32")
    groups = kt_all // (q * (s // 32))
    return _run("mix", [plain(x), plain(w1)], [_level(fidelity), groups, p, q, s // 32, int(flip), core.tile_bytes(x), core.BYTES[out_dtype]], [tuple(out_shape or (groups, p * 32, s))], [out_dtype])[0]


def token_gram(a, b, *, m, n, fidelity=None, kb=0, layout=-1, out_dtype=torch.float32):
    """sum_tokens a^T b -> [m, n]. The last axis of a and b is read in chunks of m and n (flat or stacked storage has the same tiles)."""
    if a.numel() * n != b.numel() * m or m % 32 or n % 32 or a.shape[-2] % 32 or b.shape[-2] % 32:
        raise ValueError(f"token counts differ or are not a multiple of 32: {tuple(a.shape)} {tuple(b.shape)} {m} {n}")
    spec = [_level(fidelity), 0, m // 32, n // 32, a.numel() // 32 // m, 1, kb, layout, core.tile_bytes(a), core.tile_bytes(b)]
    return _run("contract", [plain(a), plain(b)], spec, [(m, n)], [out_dtype])[0]


def slice_gram(g, z, *, p, q, r, fidelity=None, kb=0, layout=-1):
    """sum_groups stack(g) @ stack(z)^T -> [p*32, q*32] (what the w1 gradient is made from). g [.., T, p*r], z [G, q*32, r] or flat [.., T, q*r]."""
    if g.numel() * q != z.numel() * p or r % 32:
        raise ValueError("the sizes of g and z do not match")
    rt = r // 32
    spec = [_level(fidelity), 1, p, q, g.numel() // 1024 // p, rt, kb, layout, core.tile_bytes(g), core.tile_bytes(z)]
    return _run("contract", [plain(g), plain(z)], spec, [(p * 32, q * 32)], [torch.float32])[0]


def fused_backward(g, x, w1, w2t, *, fidelity=None, group_rows=0, half=0, suppliers=-1, dx_dtype=None):
    """lokr_fused. Computes (dX = U w2, dW2) in one program without writing U = kron(w1, I32)^T stack(g) to DRAM. dW2 keeps the operand order of the stock version:
    U^T X if w2 is stored as [R, S], X^T U if it is stored transposed. The returned shape is always [S, R].
    suppliers: -1/0 all cores of a group take turns building U, 1 only cores without an S column build it (on 12x10: 110 compute + 10 supply).
    dx_dtype: dtype of dX (default: that of x)."""
    (p, q), (s, r) = w1.shape, w2t.shape
    t = x.numel() // (32 * q * s)
    if s % 32 or r % 32 or x.shape[-1] != q * s or g.shape[-1] != p * r or x.shape[:-1] != g.shape[:-1] or x.shape[-2] % 32 or w1.dtype != torch.float32 or max(p, q) > 16:
        raise Unsupported("shapes do not match")
    g, x, w1, dx_dtype = plain(g), plain(x), plain(w1), dx_dtype or x.dtype
    w, stored_rs = gemm._weight(w2t, s)  # stored_rs: originally stored as [R, S]
    spec = [_level(fidelity), t, p, q, r // 32, s // 32, int(not stored_rs), core.tile_bytes(g), core.tile_bytes(x), core.BYTES[dx_dtype], group_rows, half, suppliers]
    dx, dw = _run("lokr_fused", [g, x, w1, w], spec, [tuple(x.shape), (r, s) if stored_rs else (s, r)], [dx_dtype, torch.float32])
    return dx, dw.t() if stored_rs else dw


def kb_for(k, tokens):
    """K accumulation block that is bit-identical to the stock TT-NN mm in fp32, for the widths of Krea 2 with factor 8 (checked by hand). None for others: autograd/lokr_sizes.py finds those."""
    return {768: 12, 192: 3, 2048: 1 if tokens == 32 else 8}.get(k)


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
    """The 0/1 matrix P [N, N] bf16 with x @ P == x.index_select(-1, order)."""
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
    if x.device.type != "tt" or x.dtype != torch.bfloat16 or n % 32 or len(order) != n:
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
