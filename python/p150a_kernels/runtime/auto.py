"""The auto mode: a new shape is compared bit by bit with the stock version once, on the real input, and the dedicated kernel is used only if some K accumulation block (kb) matches.
Otherwise that shape keeps using the stock version. Results and reasons are kept in CHOICE, separately for each fidelity."""
import functools

import torch

from ..backends import registry
from ..reference import check

CHOICE = {}  # (name, grid, fidelity, shape) -> kb or a reason (str); from first_fit the name of the way


def scoped(f):
    """For functions with a mode and a fidelity: outside the strict mode they also run stock operations, so a given fidelity becomes the setting for the whole call."""
    @functools.wraps(f)
    def run(*args, mode="strict", fidelity=None, **more):
        if mode == "strict" or fidelity is None:
            return f(*args, mode=mode, fidelity=fidelity, **more)
        with registry.backend().numerics(fidelity):
            return f(*args, mode=mode, **more)
    return run


def call(name, shape, reference, candidate):
    """mode="auto": the dedicated kernel if a bit-identical kb exists, otherwise the stock operations. Shape and format of every output have to match too."""
    with torch.no_grad():
        kb = pick(name, shape, reference, candidate, same=check.same)
    return reference() if kb is None else candidate(kb)


def key_of(name, shape):
    from .launch import fidelity, grid_key

    return name, *grid_key(), fidelity(), *shape


def pick(name, shape, reference, candidate, kbs=(16, 4, 8, 2, 1, 12, 6, 3), same=torch.equal):
    """reference() -> stock result, candidate(kb) -> dedicated result. Returns the matching kb or None. Each shape is compared only once."""
    from .launch import Unsupported

    key = key_of(name, shape)
    if key not in CHOICE:
        ref, CHOICE[key] = reference(), "no bit-identical kb"
        for kb in kbs:
            try:
                hit = same(candidate(kb), ref)
            except Unsupported:  # invalid input (ValueError) is passed on
                continue
            if hit:
                CHOICE[key] = kb
                break
    hit = CHOICE[key]
    return hit if isinstance(hit, int) else None


def first_fit(name, shape, ways):
    """ways: {name of the way: function}, the preferred one first. Returns the result of the first way that is not refused (Unsupported). Later calls of the shape start from that way."""
    from .launch import Unsupported

    key, names = key_of(name, shape), list(ways)
    for way in names[names.index(CHOICE.get(key, names[0])):]:
        try:
            out = ways[way]()
        except Unsupported:
            if way == names[-1]:
                raise
            continue
        CHOICE[key] = way
        return out
