"""16 tile_map_gemm, 1 sum_gemm, 19 multi_gemm. All three call one C++ GEMM engine (cpp/ops/gemm/gemm.cpp) with different tile addresses.

Common arguments: fidelity (default: the current setting of the stock operations, see runtime.launch.fidelity), kb (K accumulation block; bits only match if it equals the stock one; 0 = the rule of Kohaku-TT, which is the stock one for bf16 X but not for fp32 X),
plan (bm, bn, nbh, nbw, sh, sw), grid (max columns, rows), one_d (-1 = automatic)."""
import functools

import torch

from ..config import BUDGET, FIDELITY, SCALAR, Unsupported
from ..reference import gemm as reference
from ..runtime import auto, launch as core, tune
from ..runtime.launch import plain, rows, tiles


def _spec(mt, segs, nts, out_dtype, *, fidelity, direct=False, w_nk=False, plan=None, grid=None, one_d=-1):
    bm, bn, nbh, nbw, sh, sw = plan or (0,) * 6
    cap_x, cap_y = grid or (0, 0)
    head = tune.Head(FIDELITY[fidelity], int(direct), int(w_nk), mt, bm=bm, bn=bn, nbh=nbh, nbw=nbw, sh=sh, sw=sw, cap_x=cap_x, cap_y=cap_y, one_d=one_d, out_bytes=core.BYTES[out_dtype])
    return [*head, len(nts), *nts, len(segs), *(v for s in segs for v in s)]


def _seg(kt, widths, xb, wb, *, kb=0, round_fp32=False, map=0, head=(0, 0, 0), table=()):
    return [map, kt, kb, int(round_fp32), *head, xb, wb, len(widths), *widths, len(table), *table]


def _mode(mode):
    if mode not in ("reference", "strict", "auto"):
        raise ValueError(f"unknown mode {mode}")


def _same_device(ts):
    if any(t.device.type != "tt" for t in ts):
        raise ValueError("all tensors must be on the card")


def _sig(ts):
    return tuple(v for t in ts for v in (*t.shape, core.tile_bytes(t), t.is_contiguous()))


def _weight(w, k):
    """(stored tensor, transposed or not). w is [K, N]. For a transposed view the original storage [N, K] is read as is."""
    if w.dim() != 2 or w.shape[0] != k:
        raise ValueError(f"weights must be [K, N]: K {k}, got {tuple(w.shape)}")
    if not w.is_contiguous() and w.t().is_contiguous() and w.storage_offset() == 0:
        return w.t(), True
    return plain(w), False


def _check(xs, k_aligned=True):
    lead = xs[0].shape[:-1]
    for x in xs:
        if x.dim() < 2 or x.shape[:-1] != lead:
            raise ValueError(f"leading axes differ: {[tuple(v.shape) for v in xs]}")
        if x.dtype != xs[0].dtype:
            raise ValueError("X formats differ")
        if x.numel() == 0:
            raise ValueError("length 0")
        if x.device.type != "tt":
            raise Unsupported("card tensors only")
        if k_aligned and x.shape[-1] % 32:
            raise Unsupported(f"K {x.shape[-1]} is not a multiple of 32 (values in the tile padding could leak in)")
    return lead


LAST = [None]  # last configuration (for the tuner)


def _launch(tensors, spec, shapes, dtype, dtypes=None):
    LAST[0] = spec
    spec = tune.apply(spec)
    sizes = [v for s in shapes for v in (len(s), *s)]
    return core.launch("gemm", tensors, spec, sizes, [SCALAR[d] for d in dtypes or [dtype] * len(shapes)])


@auto.scoped
def tile_map_gemm(inputs, w_kn, *, mapping="concat", mode="strict", out_dtype=None, fidelity=None, kb=0, plan=None, grid=None, one_d=-1):
    """Multiplies W with several X joined along K (concat), merged heads (head_merge) or reordered K tiles (a permutation list) without copying the input.

    inputs: a tensor or a list. head_merge takes one [B, H, T, D] -> [B, T, N].  Permutation: a list of K tile numbers of the joined input."""
    xs = [inputs] if isinstance(inputs, torch.Tensor) else list(inputs)
    if not xs:
        raise ValueError("no inputs")
    _mode(mode)
    if mode == "auto":
        _same_device([*xs, w_kn])
        again = lambda *t, **k: tile_map_gemm(t[:-1], t[-1], mapping=mapping, out_dtype=out_dtype, plan=plan, grid=grid, one_d=one_d, **k)
        name = mapping if isinstance(mapping, str) else "perm" + ",".join(map(str, mapping))
        return auto.call("tile_map_gemm", (name, str(out_dtype), *_sig([*xs, w_kn])), functools.partial(again, mode="reference"), again, [*xs, w_kn])
    if mode == "reference":
        return reference.tile_map(xs, w_kn, mapping, out_dtype)
    head, table, kind = (0, 0, 0), (), 0
    if mapping == "head_merge":
        if len(xs) != 1 or xs[0].dim() != 4:
            raise ValueError("head_merge takes one [B, H, T, D]")
        b, h, t, d = xs[0].shape
        _check(xs)
        lead, k, kind, head = (b, t), h * d, 1, (h, tiles(t), tiles(d))
        mt = b * tiles(t)
    else:
        lead = _check(xs)
        k, mt = sum(x.shape[-1] for x in xs), rows((*lead, 1))
        if mapping != "concat":
            order = [int(v) for v in mapping]
            if sorted(order) != list(range(k // 32)):
                raise ValueError("the K tile permutation is not one-to-one")
            where = [(i << 24) | j for i, x in enumerate(xs) for j in range(x.shape[-1] // 32)]
            kind, table = 2, [where[v] for v in order]
            if len(table) > 200:
                raise Unsupported("the permutation table exceeds 200 tiles")
    w, nk = _weight(w_kn, k)
    dtype = out_dtype or xs[0].dtype
    xs = [plain(x) for x in xs]
    widths = [k // 32] if kind == 1 else [x.shape[-1] // 32 for x in xs]
    seg = _seg(k // 32, widths, core.tile_bytes(xs[0]), core.tile_bytes(w), kb=kb, map=kind, head=head, table=table)
    spec = _spec(mt, [seg], [tiles(w_kn.shape[1])], dtype, fidelity=core.fidelity(fidelity, "gemm"), w_nk=nk, plan=plan, grid=grid, one_d=one_d)
    return _launch([*xs, w], spec, [(*lead, w_kn.shape[1])], dtype)[0]


@auto.scoped
def sum_gemm(pairs, *, mode="strict", out_dtype=None, rounds=None, direct=False, fidelity=None, kbs=None, plan=None, grid=None, one_d=-1):
    """sum(X_i @ W_i). By default each product accumulates on its own like the stock version, rounds to rounds[i], and they are added in order (inside L1).
    direct=True runs all K through one fp32 accumulation (the value can differ if the stock version rounded separately)."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no products")
    n, dtype = pairs[0][1].shape[1], out_dtype or pairs[0][0].dtype
    rounds = list(rounds or [x.dtype for x, _ in pairs])
    if any(w.shape[1] != n or x.shape[:-1] != pairs[0][0].shape[:-1] for x, w in pairs):
        raise ValueError("leading axes or N differ")
    if len(rounds) != len(pairs):
        raise ValueError(f"{len(pairs)} products need as many formats in rounds, got {len(rounds)}")
    _mode(mode)
    if mode == "auto":
        flat = [t for p in pairs for t in p]
        _same_device(flat)
        again = lambda *t, **k: sum_gemm(zip(t[::2], t[1::2], strict=True), out_dtype=out_dtype, rounds=rounds, direct=direct, plan=plan, grid=grid, one_d=one_d, **k)
        return auto.call("sum_gemm", (direct, str(dtype), *map(str, rounds), *_sig(flat)), functools.partial(again, mode="reference"), lambda *t, kb: again(*t, kbs=[kb] * len(pairs)), flat)
    if mode == "reference":
        return reference.sum_of(pairs, rounds, dtype)
    lead, segs, xs, ws, flags = None, [], [], [], set()
    for i, (x, w) in enumerate(pairs):
        lead = _check([x])
        stored, nk = _weight(w, x.shape[-1])
        flags.add(nk)
        x = plain(x)
        xs.append(x), ws.append(stored)
        kt = x.shape[-1] // 32
        segs.append(_seg(kt, [kt], core.tile_bytes(x), core.tile_bytes(stored), kb=(kbs or [0] * 9)[i], round_fp32=rounds[i] == torch.float32))
    if len(flags) > 1:
        raise Unsupported("mixed weight storage directions (KN / NK)")
    if len(pairs) > 4:
        raise Unsupported("at most 4 products")
    spec = _spec(rows((*lead, 1)), segs, [tiles(n)], dtype, fidelity=core.fidelity(fidelity, "gemm"), direct=direct, w_nk=flags.pop(), plan=plan, grid=grid, one_d=one_d)
    return _launch([*xs, *ws], spec, [(*lead, n)], dtype)[0]


@auto.scoped
def multi_gemm(x, weights_kn, *, mode="strict", out_dtype=None, fidelity=None, kb=0, plan=None, grid=None, one_d=-1):
    """Y_i = X @ W_i for one X in one program. X is read once per group of cores and shared. The outputs are separate tensors."""
    ws = list(weights_kn)
    if not ws:
        raise ValueError("no weights")
    _mode(mode)
    if mode == "auto":
        _same_device([x, *ws])
        again = lambda x, *ws, **k: multi_gemm(x, ws, out_dtype=out_dtype, plan=plan, grid=grid, one_d=one_d, **k)
        return auto.call("multi_gemm", (str(out_dtype), *_sig([x, *ws])), functools.partial(again, mode="reference"), again, [x, *ws])
    if mode == "reference":
        return reference.multi(x, ws, out_dtype)
    lead, dtype = _check([x]), out_dtype or x.dtype
    stored = [_weight(w, x.shape[-1]) for w in ws]
    if len({nk for _, nk in stored}) > 1:
        raise Unsupported("mixed weight storage directions (KN / NK)")
    if len({core.tile_bytes(w) for w, _ in stored}) > 1:
        raise Unsupported("mixed weight formats")
    if len(ws) > 8:
        raise Unsupported("at most 8 outputs")
    x, kt = plain(x), x.shape[-1] // 32
    seg = _seg(kt, [kt], core.tile_bytes(x), core.tile_bytes(stored[0][0]), kb=kb)
    spec = _spec(rows((*lead, 1)), [seg], [tiles(w.shape[1]) for w in ws], dtype, fidelity=core.fidelity(fidelity, "gemm"), w_nk=stored[0][1], plan=plan, grid=grid, one_d=one_d)
    return tuple(_launch([x, *(w for w, _ in stored)], spec, [(*lead, w.shape[1]) for w in ws], dtype))


def explain(spec, gx, gy, budget=BUDGET):
    return core.ops().explain("gemm", spec, gx, gy, budget)
