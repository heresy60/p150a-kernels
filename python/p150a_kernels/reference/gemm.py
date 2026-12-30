"""PyTorch operations with the same meaning as tile_map_gemm, sum_gemm and multi_gemm. What mode="reference" runs and auto compares against."""
import torch


def tile_map(xs, w, mapping, out_dtype):
    if mapping == "head_merge":
        x = xs[0].transpose(1, 2).flatten(2)
    else:
        x = torch.cat(xs, -1) if len(xs) > 1 else xs[0]
        if mapping != "concat":
            x = x[..., torch.cat([torch.arange(32) + 32 * int(v) for v in mapping]).to(x.device)]
    y = x.contiguous() @ w
    return y if out_dtype is None else y.to(out_dtype)


def sum_of(pairs, rounds, dtype):
    """Every product is rounded to its format and added in the widest of them. So a sum with an fp32 part is rounded once, at the end, as in the kernel."""
    x, w = pairs[0]
    if any(b.shape[1:] != w.shape[1:] or a.shape[:-1] != x.shape[:-1] for a, b in pairs):  # torch would stretch a size of 1
        raise ValueError("leading axes or N differ")
    wide = rounds[0]
    for r in rounds:
        wide = torch.promote_types(wide, r)
    parts = [(x @ w).to(r).to(wide) for (x, w), r in zip(pairs, rounds)]
    return sum(parts[1:], parts[0]).to(dtype)


def multi(x, ws, out_dtype):
    return tuple(y if out_dtype is None else y.to(out_dtype) for y in (x @ w for w in ws))
