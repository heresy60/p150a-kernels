"""The search for rings and the ranking of the plans, as the package had them in Python up to version 0.5. The kernels use cpp/ops/attention/rings.cpp, and cpu_rings.py compares the two.

A ring is a tuple of (x, y) in the compute grid, in the order the packets travel. The last core sends to the first."""
from functools import lru_cache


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
