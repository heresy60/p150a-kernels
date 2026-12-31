"""The auto mode: a new shape is compared bit by bit with the stock version once, on random values, and the dedicated kernel is used only if some K accumulation block (kb) matches.
Otherwise that shape keeps using the stock version. Results and reasons are kept in CHOICE, separately for each fidelity."""
import functools

import torch

from ..backends import registry
from ..reference import check

CHOICE = {}  # (name, grid, fidelity, shape) -> kb or a reason (str); from first_fit the name of the way


def scoped(f):
    """For functions with a mode and a fidelity: outside the strict mode they run stock operations too, so a given fidelity becomes the setting for the whole call. The reference on CPU tensors has no fidelity and needs no backend."""
    @functools.wraps(f)
    def run(*args, mode="strict", fidelity=None, **more):
        if fidelity is None or mode == "strict" or mode == "reference" and not _on_card(args):
            return f(*args, mode=mode, fidelity=fidelity, **more)
        with registry.backend().numerics(fidelity):
            return f(*args, mode=mode, **more)
    return run


def _on_card(v):
    """Is there a tensor on the card in these arguments, lists and pairs of tensors included."""
    from .launch import on_card

    return on_card(v) if isinstance(v, torch.Tensor) else isinstance(v, (tuple, list)) and any(map(_on_card, v))


def random_like(seed, *tensors):
    """For each tensor one of the same shape, format and layout with random values, the same ones every time.
    Layouts are compared on these and not on the first real input. That can be all zero (B of LoRA in the first step, the text of an empty caption), and with zeros every layout looks right.
    A tensor in block float is a frozen base weight and is returned as it is."""
    from .launch import storage_format

    gen, out = torch.Generator().manual_seed(seed), []
    for t in tensors:
        turned = t.dim() == 2 and not t.is_contiguous() and t.t().is_contiguous()  # a weight read in its stored direction
        if not storage_format(t).startswith("bfp"):
            v = torch.randn(t.t().shape if turned else t.shape, generator=gen).to(t.dtype).to(t.device)
            t = v.t() if turned else v
        out.append(t)
    return out


def call(name, shape, reference, candidate, tensors=()):
    """mode="auto": the dedicated kernel if a bit-identical kb exists, otherwise the stock operations. Shape and format of every output have to match too.
    They are called as reference(*tensors) and candidate(*tensors, kb=..), for the comparison with random values in place of the tensors."""
    drawn = functools.cache(lambda: random_like(16, *tensors))
    with torch.no_grad():
        kb = pick(name, shape, lambda: reference(*drawn()), lambda kb: candidate(*drawn(), kb=kb))
    return reference(*tensors) if kb is None else candidate(*tensors, kb=kb)


def key_of(name, shape):
    from .launch import fidelity, grid_key

    return name, *grid_key(), fidelity(), *shape


def pick(name, shape, reference, candidate, kbs=(16, 4, 8, 2, 1, 12, 6, 3)):
    """reference() -> stock result, candidate(kb) -> dedicated result, both on values from random_like. Returns the matching kb or None.
    Each shape is compared only once. An error in the comparison is passed on and nothing is kept, so the next call compares again."""
    from .launch import Unsupported

    key = key_of(name, shape)
    if key not in CHOICE:
        ref, found = reference(), "no bit-identical kb"
        for kb in kbs:
            try:
                hit = check.same(candidate(kb), ref)
            except Unsupported:  # invalid input (ValueError) is passed on
                continue
            if hit:
                found = kb
                break
        CHOICE[key] = found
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
