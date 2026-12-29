"""Tuner for GEMM plans. It keeps the K accumulation block (kb) and only tries other block and subblock shapes, so the values do not change.
Results are stored per grid in configs/hardware/<card generation>/<grid>.json (key = grid | configuration) and used only for the same grid and shape."""
import glob
import json
import os
import time
from typing import NamedTuple

from .. import config
from ..backends import registry
from . import launch as core

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "hardware", config.HARDWARE)


class Head(NamedTuple):
    """The first numbers of a GEMM configuration, in the order in which parse() in cpp/ops/gemm/gemm.cpp reads them. _spec in ops/gemm.py builds it.
    A change here changes the keys of the tuning files. tests/cpu/cpu_config.py then fails until the files have the new keys."""
    fidelity: int
    direct: int
    w_nk: int
    mt: int
    bm: int  # bm to sw are the plan, 0 = automatic
    bn: int
    nbh: int
    nbw: int
    sh: int
    sw: int
    cap_x: int
    cap_y: int
    one_d: int  # -1 = automatic
    out_bytes: int

    def planned(self, plan, one_d):
        bm, bn, nbh, nbw, sh, sw = plan
        return self._replace(bm=bm, bn=bn, nbh=nbh, nbw=nbw, sh=sh, sw=sw, one_d=one_d)


HEAD = len(Head._fields)
SEGMENT = 9  # numbers of a product before its two lists: map kt kb round heads tt dt x_bytes w_bytes


def _split(spec):
    """Configuration -> Head, the outputs [nt ..], the tile map of the first product, and what follows the products (mix_p mix_q save flip, add)."""
    at = HEAD + 1 + spec[HEAD]
    nts, products, first = spec[HEAD + 1:at], spec[at], spec[at + 1]
    at += 1
    for _ in range(products):
        at += SEGMENT
        at += 1 + spec[at]
        at += 1 + spec[at]
    return Head(*spec[:HEAD]), nts, first, spec[at:]


def _load():
    files = sorted(glob.glob(os.path.join(DIR, "*.json")))
    if not files:  # Without the tuning files the values are the same and only the speed drops, so nobody would notice. The installation is broken, so stop
        raise RuntimeError(f"tuning files are missing: {DIR}")
    table = {}
    for path in files:
        with open(path) as f:
            table.update(json.load(f))
    return table


TABLE = _load()
SUBS = ((1, 4), (4, 1), (2, 2), (1, 3), (3, 1), (1, 2), (2, 1), (1, 1))
OFF = os.environ.get("P150A_TUNED") == "0"


def key(spec):
    head, _, _, tail = _split(spec)
    rest = list(spec[HEAD:])
    if len(tail) == 5:  # the addend (base output of LoKr) is not tuned separately and uses the plan without it
        rest = rest[:-1] if any(tail[:-1]) else rest[:-5]
    return "%dx%d|" % core.grid_key() + ",".join(map(str, (*head.planned((0,) * 6, 0), *rest)))


def _near(k):
    head, tail = k.split("|")
    v = tail.split(",")
    mt = v.pop(Head._fields.index("mt"))
    return head + "|" + ",".join(v), int(mt)


def apply(spec):
    """Tuned plan for this shape. If there is none, takes the block shape of the nearest entry that differs only in M (tokens) and recounts the blocks."""
    if OFF:
        return spec
    head, _, first, tail = _split(spec)
    if head.bm or head.one_d >= 0:
        return spec
    k = key(spec)
    if k not in CACHE:
        hit = TABLE.get(k)
        if hit is None:
            near, mt = _near(k)
            same = [(abs(_near(o)[1] - mt), o) for o in TABLE if _near(o)[0] == near]
            if same and first != 1:
                hit = dict(TABLE[min(same)[1]])
                bm, bn, _, nbw, sh, sw = hit["plan"]
                gx, gy = map(int, k.split("|")[0].split("x"))
                gx, gy = min(gx, head.cap_x or gx), min(gy, head.cap_y or gy)
                unit = bm if tail and tail[0] else 1
                share = -(-(mt // unit) // (gx * gy if hit["one_d"] == 1 else gy)) * unit
                hit["plan"] = [bm, bn, -(-share // bm), nbw, sh, sw]
        CACHE[k] = hit
    hit = CACHE[k]
    return [*head.planned(hit["plan"], hit["one_d"]), *spec[HEAD:]] if hit else spec


CACHE = {}


def candidates(spec, limit=8):
    gx, gy = core.grid_key()
    head, nts, _, _ = _split(spec)
    gx, gy = min(gx, head.cap_x or gx), min(gy, head.cap_y or gy)
    mt, nt = head.mt, sum(nts)
    up = lambda a, b: -(-a // b)  # noqa: E731
    seen = set()
    for one_d in (0, 1):
        pcm, pcn = (up(mt, gx * gy), nt) if one_d else (up(mt, gy), up(nt, gx))
        most = max(limit, up(pcm, 8) * 2)  # with many tokens (LoKr: rows grow with the number of slices) split the rows more finely
        for nbh in range(1, min(pcm, most) + 1):
            for nbw in range(1, min(pcn, limit * 2) + 1):
                for sh, sw in SUBS:
                    bm, bn = up(up(pcm, nbh), sh) * sh, up(up(pcn, nbw), sw) * sw
                    if nbh * nbw > most * 2 or bm * bn > 1.35 * up(pcm, nbh) * up(pcn, nbw):
                        continue
                    c = (one_d, bm, bn, nbh, nbw, sh, sw)
                    if c not in seen:
                        seen.add(c)
                        yield c


def tune(call, spec, budget=config.BUDGET, top=6, save=True):
    """Times call(plan=..., one_d=...) for every candidate and stores the fastest. (old ms, new ms, plan)"""
    b = registry.backend()
    library, grid = b.library(), b.grid()

    def ms(n, **k):
        b.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            call(**k)
        b.synchronize()
        return (time.perf_counter() - t) * 1e3 / n

    fits = []
    for one_d, *plan in candidates(spec):
        try:
            library.explain("gemm", [*_split(spec)[0].planned(plan, one_d), *spec[HEAD:]], *grid, budget)
        except (RuntimeError, ValueError):
            continue
        k = dict(plan=plan, one_d=one_d)
        ms(1, **k)
        fits.append((ms(2, **k), k))
    if not fits:
        raise ValueError("no candidate fits")
    fits.sort(key=lambda v: v[0])
    best = min(((ms(6, **k), k) for _, k in fits[:top]), key=lambda v: v[0])
    ms(1)
    before = ms(6)
    if save:
        TABLE[key(spec)] = dict(best[1], ms=round(best[0], 4), auto_ms=round(before, 4))
        CACHE.clear()
        name = "%dx%d" % grid
        with open(os.path.join(DIR, name + ".json"), "w") as f:
            json.dump({k: v for k, v in TABLE.items() if k.startswith(name + "|")}, f, indent=0)
    return before, best[0], best[1], len(fits)
