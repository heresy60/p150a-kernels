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
    y = (pairs[0][0] @ pairs[0][1]).to(rounds[0])
    for (x, w), r in zip(pairs[1:], rounds[1:]):
        y = y + (x @ w).to(r).to(y.dtype)
    return y.to(dtype)


def multi(x, ws, out_dtype):
    return tuple(y if out_dtype is None else y.to(out_dtype) for y in (x @ w for w in ws))
