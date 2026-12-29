"""Attention backward on rings of cores (cpp/ops/attention/attention_ring.cpp). Every ring holds the keys of some heads, and packets of query rows go round it.

precise() is what attention.attention_backward runs. ordinary() replaces the stock backward of an ordinary layer and only runs where it is called."""
import ctypes
import math
import os
import struct
from functools import lru_cache
from typing import NamedTuple

import torch

from ..config import BUDGET, FIDELITY, SCALAR, Unsupported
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


def check(rings, gx, gy):
    cores = [c for r in rings for c in r]
    if len(set(cores)) != len(cores) or any(not (0 <= x < gx and 0 <= y < gy) for x, y in cores) or len({len(r) for r in rings}) != 1:
        raise ValueError("rings have to be equally long, inside the grid and without a common core")
    return rings


def snake(gx, gy):
    return [(x if y % 2 == 0 else gx - 1 - x, y) for y in range(gy) for x in range(gx)]


def strips(C, gx, gy, fold=True):
    """Pieces of one snake over the grid. fold: 1, 3, 5, ... 6, 4, 2, so that no step is longer than two places; else the last core sends all the way back."""
    line = snake(gx, gy)
    out = [line[i:i + C] for i in range(0, len(line) - C + 1, C)]
    return [tuple(s[::2] + s[1::2][::-1]) if fold else tuple(s) for s in out]


def rectangle(w, h):
    """A closed walk with steps of one place, or None."""
    if min(w, h) < 2 or w * h % 2:
        return None
    if h % 2:
        return [(x, y) for y, x in rectangle(h, w)]
    body = [(1 + (x if y % 2 == 0 else w - 2 - x), y) for y in range(h) for x in range(w - 1)]
    return body + [(0, y) for y in range(h - 1, -1, -1)]


def rectangles(C, gx, gy):
    """As many w x h loops as fit, side by side."""
    best = []
    for h in range(2, gy + 1):
        w = C // h
        if C % h == 0 and 2 <= w <= gx and (loop := rectangle(w, h)):
            tiled = [tuple((i * w + x, j * h + y) for x, y in loop) for j in range(gy // h) for i in range(gx // w)]
            best = max(best, tiled, key=len)
    return best


def loop_over(cells, tries=300_000):
    """A closed walk with steps of one place through all cells, or None."""
    cells, start = set(cells), min(cells)
    near = {c: [n for n in ((c[0] + 1, c[1]), (c[0], c[1] + 1), (c[0] - 1, c[1]), (c[0], c[1] - 1)) if n in cells] for c in cells}
    if sum((x + y) % 2 for x, y in cells) * 2 != len(cells) or min(map(len, near.values())) < 2:
        return None
    walk, seen, left = [start], {start}, tries

    def go():
        nonlocal left
        left -= 1
        if len(walk) == len(cells):
            return start in near[walk[-1]]
        if left < 0:
            return False
        for n in sorted((n for n in near[walk[-1]] if n not in seen), key=lambda n: sum(m not in seen for m in near[n])):
            walk.append(n)
            seen.add(n)
            if go():
                return True
            seen.remove(walk.pop())
        return False
    return tuple(walk) if go() else None


@lru_cache(None)
def quarters(C=26, gx=11, gy=10):
    """Four loops: each half of the grid is cut between two rings by a staircase, the spare cores stay in the middle."""
    from itertools import product
    h, half = gy // 2, None
    for cut in product(range(gx // 2 - 1, gx // 2 + 3), repeat=h):
        if sum(cut) != C:
            continue
        left = loop_over([(x, y) for y in range(h) for x in range(cut[y])])
        if left is None:
            continue
        for start in product(range(gx // 2 - 1, gx // 2 + 3), repeat=h):
            if sum(gx - s for s in start) == C and all(s >= c for s, c in zip(start, cut)):
                right = loop_over([(x, y) for y in range(h) for x in range(start[y], gx)])
                if right:
                    half = left, right
                    break
        if half:
            break
    return check([tuple((x, y + dy) for x, y in ring) for dy in (0, h) for ring in half], gx, gy) if half else None


def default(C, gx=11, gy=10):
    """Loops of one-place steps where they use as many rings as the snake's pieces would, else folded pieces."""
    r = rectangles(C, gx, gy)
    if len(r) == gx * gy // C:
        return r
    q = quarters(C, gx, gy) if C == 26 and (gx, gy) == (11, 10) else None
    return q or strips(C, gx, gy)



def plans(tiles, heads, share, pairs=False, gx=11, gy=10, most=4):
    """(cores per ring, packet rounds) from the best to the worst. heads: K/V heads. The cost is the number of score tiles of the busiest core: its keys, times the rows of the largest packet of
    every step, because the ring moves in step. pairs: the kernel takes two rows at a time, so an odd one costs as much as two."""
    out = []
    for C in range(3, min(gx * gy, tiles) + 1):
        keys, per_ring = -(-tiles // C), -(-heads // (gx * gy // C)) * share
        for rounds in range(1, min(most, tiles // C) + 1):
            packets = C * rounds
            rows = [tiles // packets + (r * C < tiles % packets) for r in range(rounds)]
            out.append((per_ring * keys * C * sum(-(-r // 2) * 2 if pairs else r for r in rows), rounds, C))
    return [(C, rounds) for _, rounds, C in sorted(out)]


def _scale(scale, d, laps):
    """The scale as the kernel gets it, in fp32. One lap divides lse by it."""
    scale = ctypes.c_float(d ** -0.5 if scale is None else scale).value
    if not math.isfinite(scale) or laps == 1 and scale == 0:
        raise Unsupported("the scale has to be finite" + (" and not 0" if laps == 1 else ""))
    return scale


def _spec(fidelity, heads, share, length, width, rounds, both, masked, scale, laps, full, rings, check=False, joined=False):
    bits = struct.unpack("<I", struct.pack("<f", scale))[0]
    return [fidelity, heads, share, length, width, rounds, int(both), int(masked), bits, int(check), laps, int(full), int(joined), len(rings[0]), len(rings), *(c for ring in rings for xy in ring for c in xy)]


def layout_for(heads, share, length, width, both, masked, laps=2, full=True):
    """(rings, rounds) for this size on this card: the best of plans() that fits in L1. heads: K/V heads, width in tiles. Unsupported if there is none."""
    if length <= 64:
        raise Unsupported(f"{length} tokens: a ring has at least 3 cores with a tile row of keys each, so it needs 65 tokens or more")
    return _layout(*core.grid_key(), heads, share, length, width, both, masked, laps, full)


@lru_cache(None)
def _layout(gx, gy, heads, share, length, width, both, masked, laps, full):
    for C, rounds in plans(-(-length // 32), heads, share, laps == 1, gx, gy):
        rings = default(C, gx, gy)
        try:
            core.ops().explain("attention_ring_bwd", _spec(3, heads, share, length, width, rounds, both, masked, 1.0, laps, full, rings), gx, gy, BUDGET)
            return rings, rounds
        except (RuntimeError, ValueError) as e:
            if "no room in L1" not in str(e):
                raise
    raise Unsupported(f"no ring for {length} tokens fits in L1")


def _launch(tensors, spec, keys, out):
    """Runs the program and returns three new tensors with the shapes of q, k, v."""
    q, k, v = tensors[1:4]
    tensors = [core.plain(t) for t in tensors]
    if keys is not None:
        tensors.append(core.plain(((~keys).float() * HIDDEN).to(torch.bfloat16)[None].to(q.device)))
    return core.launch("attention_ring_bwd", tensors, spec, [n for t in (q, k, v) for n in (3, *t.shape)], [SCALAR[out]] * 3)


def _check(tensors, dtype, keys):
    """The library compares page counts only, and 63 and 64 tokens have the same. So the shapes are checked here."""
    g, q, k, v = tensors
    if any(t.dtype != dtype for t in tensors) or any(t.dim() != 3 for t in tensors) or g.shape != q.shape or k.shape != v.shape or q.shape[1:] != k.shape[1:] or not q.numel() or q.shape[0] % k.shape[0]:
        raise Unsupported(f"g and q are [H, L, D], k and v [KV, L, D], H a multiple of KV, all {dtype}")
    if q.shape[2] % 32:
        raise Unsupported("the head width has to be a multiple of 32")
    if keys is not None and (keys.dtype != torch.bool or tuple(keys.shape) != (q.shape[1],)):
        raise Unsupported("keys is a bool per token")


def precise(g, q, k, v, scale=None, keys=None, rings=None, rounds=1, both=True, fidelity="HiFi4", full=True, check=False):
    """(dq, dk, dv) of softmax(q k^T scale) v in fp32 (bf16 if not full) from fp32 inputs. Two laps: the row sums of the first are subtracted in the second. both: every product in halves, not
    only the scores. keys: bool (L,), True = may be looked at. rings and rounds: only to try a layout by hand. check: also compares the scores of the two laps.
    Always HiFi4, whatever the current setting: this mode exists for its accuracy."""
    _check((g, q, k, v), torch.float32, keys)
    level, (heads, length, d), share = FIDELITY[core.fidelity(fidelity, "precise attention")], k.shape, q.shape[0] // k.shape[0]
    scale = _scale(scale, d, 2)
    if rings is None:
        rings, rounds = layout_for(heads, share, length, d // 32, both, keys is not None, 2, full)
    spec = _spec(level, heads, share, length, d // 32, rounds, both, keys is not None, scale, 2, full, rings, check)
    return _launch([g, q, k, v], spec, keys, torch.float32 if full else torch.bfloat16)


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
    forward, joined = core.fidelity(forward, "attention"), tokens is not None
    if joined:
        n, heads, d = q.shape
        if any(t.shape != q.shape or t.dtype != torch.bfloat16 for t in (g, q, k, v, out)) or n % 32 or not n - 32 < tokens <= n or d % 32 or lse.shape != (heads, n) or lse.dtype != torch.float32:
            raise Unsupported("with tokens: g, q, k, v, out [N, H, D] bf16, N the tokens rounded up to 32, lse [H, N] fp32")
        if keys is not None and (keys.dtype != torch.bool or tuple(keys.shape) != (tokens,)):
            raise Unsupported("keys is a bool per token")
        share, length = 1, tokens
        g, q, k, v, out = (t.reshape(1, n, heads * d) for t in (g, q, k, v, out))
    else:
        _check((g, q, k, v), torch.bfloat16, keys)
        if out.shape != q.shape or out.dtype != torch.bfloat16 or lse.shape != q.shape[:2] or lse.dtype != torch.float32:
            raise Unsupported("out is [H, L, D] bf16, lse [H, L] fp32")
        (heads, length, d), share = k.shape, q.shape[0] // k.shape[0]
    scale = _scale(scale, d, 1)
    if rings is None:
        rings, rounds = layout_for(heads, share, length, d // 32, False, keys is not None, 1, False)
    spec = _spec(FIDELITY[forward], heads, share, length, d // 32, rounds, False, keys is not None, scale, 1, False, rings, joined=joined)
    return _launch([g, q, k, v, out, lse], spec, keys, torch.bfloat16)
