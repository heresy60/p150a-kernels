"""16 tile_map_gemm, 1 sum_gemm, 19 multi_gemm. All three call one C++ GEMM engine (cpp/ops/gemm/gemm.cpp) with different tile addresses.

Common arguments: fidelity (default: the current setting of the stock operations, see runtime.launch.fidelity), kb (K accumulation block; bits only match if it equals the stock one; 0 = the rule in cpp/ops/gemm/gemm.cpp, which is the stock one for bf16 X but not for fp32 X),
plan (bm, bn, nbh, nbw, sh, sw), grid (max columns, rows), one_d (-1 = automatic)."""
import functools

import torch

from ..reference import gemm as reference
from ..runtime import auto, launch as core


def _layout(plan, grid, one_d):
    plan, grid = plan or (0,) * 6, grid or (0, 0)
    if len(plan) != 6 or len(grid) != 2:
        raise ValueError(f"plan is (bm, bn, nbh, nbw, sh, sw) and grid (columns, rows), not {plan} and {grid}")
    return [*plan, *grid, one_d]


def _mode(mode, kb):
    if mode not in ("reference", "strict", "auto"):
        raise ValueError(f"unknown mode {mode}")
    if mode == "auto" and kb:
        raise ValueError("the mode auto looks for the kb by itself")


def _check(x):
    if not core.on_card(x):  # before the backend is asked for a fidelity or its library
        raise core.Unsupported("a tensor is not on the card")


def _same_device(ts):
    if not all(core.on_card(t) for t in ts):
        raise ValueError("all tensors must be on the card")


def _sig(ts):
    return tuple(v for t in ts for v in (*t.shape, core.tile_bytes(t), t.is_contiguous()))


def _weight(w):
    """(stored tensor, turned or not). For a transposed view of a [N, K] tensor the kernels read that tensor as it is."""
    turned = w.dim() == 2 and not w.is_contiguous() and w.t().is_contiguous() and w.storage_offset() == 0
    return (w.t(), True) if turned else (w, False)


@auto.scoped
def tile_map_gemm(inputs, w_kn, *, mapping="concat", mode="strict", out_dtype=None, fidelity=None, kb=0, plan=None, grid=None, one_d=-1):
    """Multiplies W with several X joined along K (concat), merged heads (head_merge) or reordered K tiles (a permutation list) without copying the input.

    inputs: a tensor or a list. head_merge takes one [B, H, T, D] -> [B, T, N].  Permutation: a list of K tile numbers of the joined input."""
    xs = [inputs] if isinstance(inputs, torch.Tensor) else list(inputs)
    if not xs:
        raise ValueError("no inputs")
    _mode(mode, kb)
    if mode == "auto":
        _same_device([*xs, w_kn])
        again = lambda *t, **k: tile_map_gemm(t[:-1], t[-1], mapping=mapping, out_dtype=out_dtype, plan=plan, grid=grid, one_d=one_d, **k)
        name = mapping if isinstance(mapping, str) else "perm" + ",".join(map(str, mapping))
        return auto.call("tile_map_gemm", (name, str(out_dtype), *_sig([*xs, w_kn])), functools.partial(again, mode="reference"), again, [*xs, w_kn])
    if mode == "reference":
        return reference.tile_map(xs, w_kn, mapping, out_dtype)
    _check(xs[0])
    w, turned = _weight(w_kn)
    kind, order = (mapping, []) if isinstance(mapping, str) else ("permutation", [int(v) for v in mapping])
    return core.call("tile_map_gemm", xs, w, turned, kind, order, out_dtype, core.fidelity(fidelity), kb, _layout(plan, grid, one_d))[0]


@auto.scoped
def sum_gemm(pairs, *, mode="strict", out_dtype=None, rounds=None, direct=False, fidelity=None, kbs=None, plan=None, grid=None, one_d=-1):
    """sum(X_i @ W_i). By default each product accumulates on its own like the stock version, rounds to rounds[i], and they are added in order (inside L1).
    direct=True runs all K through one fp32 accumulation (the value can differ if the stock version rounded separately)."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no products")
    rounds = list(rounds or ())  # empty: the format of each X
    if rounds and len(rounds) != len(pairs):
        raise ValueError(f"{len(pairs)} products need as many formats in rounds, got {len(rounds)}")
    _mode(mode, kbs)
    if mode == "auto":
        flat = [t for p in pairs for t in p]
        _same_device(flat)
        again = lambda *t, **k: sum_gemm(zip(t[::2], t[1::2], strict=True), out_dtype=out_dtype, rounds=rounds, direct=direct, plan=plan, grid=grid, one_d=one_d, **k)
        return auto.call("sum_gemm", (direct, str(out_dtype or pairs[0][0].dtype), *map(str, rounds), *_sig(flat)), functools.partial(again, mode="reference"), lambda *t, kb: again(*t, kbs=[kb] * len(pairs)), flat)
    if mode == "reference":
        return reference.sum_of(pairs, rounds or [x.dtype for x, _ in pairs], out_dtype or pairs[0][0].dtype)
    _check(pairs[0][0])
    ws, turned = zip(*(_weight(w) for _, w in pairs))
    return core.call("sum_gemm", [x for x, _ in pairs], ws, turned, rounds, list(kbs or [0] * len(pairs)), direct, out_dtype, core.fidelity(fidelity), _layout(plan, grid, one_d))[0]


@auto.scoped
def multi_gemm(x, weights_kn, *, mode="strict", out_dtype=None, fidelity=None, kb=0, plan=None, grid=None, one_d=-1):
    """Y_i = X @ W_i for one X in one program. X is read once per group of cores and shared. The outputs are separate tensors."""
    ws = list(weights_kn)
    if not ws:
        raise ValueError("no weights")
    _mode(mode, kb)
    if mode == "auto":
        _same_device([x, *ws])
        again = lambda x, *ws, **k: multi_gemm(x, ws, out_dtype=out_dtype, plan=plan, grid=grid, one_d=one_d, **k)
        return auto.call("multi_gemm", (str(out_dtype), *_sig([x, *ws])), functools.partial(again, mode="reference"), again, [x, *ws])
    if mode == "reference":
        return reference.multi(x, ws, out_dtype)
    _check(x)
    stored, turned = zip(*map(_weight, ws))
    return tuple(core.call("multi_gemm", x, stored, turned, out_dtype, core.fidelity(fidelity), kb, _layout(plan, grid, one_d)))
