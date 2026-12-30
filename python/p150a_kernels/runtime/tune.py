"""Tuner for the layouts of matrix products. It keeps the K accumulation block (kb) and only tries other block and subblock shapes, so the values do not change.
Results are stored per grid in configs/hardware/<chip>/<grid>.json. The build of the C++ library reads them (tools/build_common.sh), so a new entry is used after the next build.
P150A_TUNED=0 turns all of them off. It is looked at once, when the library is loaded."""
import glob
import json
import os
import time

from ..backends import registry
from . import launch as core

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "hardware")  # one folder for each chip
SUBS = ((1, 4), (4, 1), (2, 2), (1, 3), (3, 1), (1, 2), (2, 1), (1, 1))


def files(chip):
    return sorted(glob.glob(os.path.join(DIR, chip, "*.json")))


def read(path):
    with open(path) as f:
        return json.load(f)


def load(chip):
    """All entries of a chip: key -> {plan: [bm, bn, nbh, nbw, sh, sw], one_d, ms, auto_ms}. Key: the grid | the numbers that name the program (numbers() in cpp/ops/gemm/gemm.cpp), with 0 for the layout."""
    return {k: v for path in files(chip) for k, v in read(path).items()}


def candidates(key, limit=8):
    """Layouts worth a try for this product: (one_d, bm, bn, nbh, nbw, sh, sw)."""
    grid, numbers = key.split("|")
    numbers = [int(v) for v in numbers.split(",")]
    mt, most_x, most_y, outputs = numbers[3], numbers[10], numbers[11], numbers[14]
    nt = sum(numbers[15:15 + outputs])
    gx, gy = map(int, grid.split("x"))
    gx, gy = min(gx, most_x or gx), min(gy, most_y or gy)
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


def tune(call, top=6, save=True):
    """Times call(plan=..., one_d=...) for every candidate and stores the fastest. (old ms, new ms, plan, number of candidates). call starts one matrix product, with a kb of its own."""
    b = registry.backend()

    def ms(n, **k):
        b.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            call(**k)
        b.synchronize()
        return (time.perf_counter() - t) * 1e3 / n

    with core.watch() as plans:
        call()
    key, fits = plans[-1].tuning, []
    for one_d, *plan in candidates(key):
        k = dict(plan=plan, one_d=one_d)
        try:
            ms(1, **k)
        except core.Unsupported:
            continue
        fits.append((ms(2, **k), k))
    if not fits:
        raise ValueError("no candidate fits")
    fits.sort(key=lambda v: v[0])
    best = min(((ms(6, **k), k) for _, k in fits[:top]), key=lambda v: v[0])
    ms(1)
    before = ms(6)
    if save:
        chip, name = core.card()[0], key.split("|")[0]
        table = load(chip)
        table[key] = dict(best[1], ms=round(best[0], 4), auto_ms=round(before, 4))
        with open(os.path.join(DIR, chip, name + ".json"), "w") as f:
            json.dump({k: v for k, v in table.items() if k.startswith(name + "|")}, f, indent=0)
    return before, best[0], best[1], len(fits)
