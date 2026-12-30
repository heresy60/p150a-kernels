"""Attention backward on rings of cores (cpp/ops/attention/attention_ring.cpp). Every ring holds the keys of some heads, and packets of query rows go round it.

precise() is what attention.attention_backward runs. ordinary() replaces the stock backward of an ordinary layer and only runs where it is called."""
import os
from typing import NamedTuple

import torch

from ..config import FIDELITY, Unsupported
from ..runtime import launch as core

HIDDEN = -1e30  # what the kernel adds to the score of a key that may not be looked at


class Rows(NamedTuple):
    """The row statistics (lse) of a stock forward and the fidelity it ran in. ordinary() computes the scores again and scales them with these statistics, so both have to come from the same fidelity.
    Both are tensors, so that an autograd function can save them next to q, k, v and out: ctx.save_for_backward(q, k, v, out, *rows). A checkpoint replaces everything that is saved this way by the
    values of its recomputation, which may run in another fidelity. What is kept as an attribute of ctx stays as it was in the first forward and would no longer belong to them."""
    lse: torch.Tensor
    level: torch.Tensor  # one number on the CPU, the value in FIDELITY

    @property
    def fidelity(self):
        return next(name for name, v in FIDELITY.items() if v == int(self.level))


def rows(lse):
    """Rows of the forward that was just queued. Call it under the same setting."""
    return Rows(lse, torch.tensor(FIDELITY[core.fidelity()], device="cpu"))


def _mask(keys, length, device):
    """What the kernel adds to the scores: [1, L] bf16."""
    if keys is None:
        return None
    if keys.dtype != torch.bool or tuple(keys.shape) != (length,):
        raise Unsupported("keys is a bool per token")
    return ((~keys).float() * HIDDEN).to(torch.bfloat16)[None].to(device)


def _rings(rings, rounds):
    return [len(r) for r in rings or ()], [v for ring in rings or () for core in ring for v in core], rounds


def precise(g, q, k, v, scale=None, keys=None, rings=None, rounds=1, both=True, fidelity="HiFi4", full=True, check=False):
    """(dq, dk, dv) of softmax(q k^T scale) v in fp32 (bf16 if not full) from fp32 inputs. Two laps: the row sums of the first are subtracted in the second. both: every product in halves, not
    only the scores. keys: bool (L,), True = may be looked at. rings and rounds: only to try a layout by hand. check: also compares the scores of the two laps.
    Always HiFi4, whatever the current setting: this mode exists for its accuracy."""
    return core.call("precise_attention_bwd", g, q, k, v, _mask(keys, q.shape[-2], q.device), scale, both, full, check, core.fidelity(fidelity), *_rings(rings, rounds))


def ordinary(g, q, k, v, out, lse, scale=None, keys=None, rings=None, rounds=1, fidelity=None, tokens=None):
    """(dq, dk, dv) in bf16 from bf16 inputs, one lap. out [H, L, D] bf16 and lse [H, L] fp32 come from the forward of the same q, k, v.
    It runs in the fidelity of that forward, whatever the current setting: pass rows(lse) as lse, which carries it. With a bare lse, `fidelity` has to name it, and nothing can check that it is right.
    Asking for another one (fidelity= next to rows(lse), or P150A_ATTENTION_ORDINARY) is a ValueError and not Unsupported, so that no caller quietly goes on with the stock operations.
    tokens: the heads of a token stand side by side. Then g, q, k, v and out are [N, H, D] as a view of [1, N, H * D] (N a multiple of 32, as many heads for k as for q), only the first
    `tokens` tokens count, and lse is [H, N]. The results are [1, N, H * D]. This is how models keep them between the layers, so nothing has to be copied into another order."""
    lse, forward = (lse.lse, lse.fidelity) if isinstance(lse, Rows) else (lse, fidelity)
    if forward is None:
        raise ValueError("the fidelity of the forward is unknown: pass attention_ring.rows(lse), or fidelity=")
    for asked in (fidelity, os.environ.get("P150A_ATTENTION_ORDINARY")):
        if asked and asked != forward:
            raise ValueError(f"the backward was asked to run in {asked}, but the forward ran in {forward}")
    heads, length = 0, q.shape[-2]
    if tokens is not None:
        n, heads, d = q.shape
        if any(t.shape != q.shape for t in (g, k, v, out)):
            raise Unsupported("with tokens: g, q, k, v and out are all [N, H, D]")
        g, q, k, v, out = (t.reshape(1, n, heads * d) for t in (g, q, k, v, out))
        length = tokens
    return core.call("ordinary_attention_bwd", g, q, k, v, out, lse, _mask(keys, length, q.device), scale, core.fidelity(forward), heads, tokens, *_rings(rings, rounds))
