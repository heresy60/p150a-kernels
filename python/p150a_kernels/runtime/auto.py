"""The auto mode: a new shape is compared bit by bit with the stock version once, on the real input, and the dedicated kernel is used only if some K accumulation block (kb) matches.
Otherwise that shape keeps using the stock version. Results and reasons are kept in CHOICE."""
import torch

CHOICE = {}  # (name, shape) -> kb or a reason (str)


def call(name, shape, reference, candidate):
    """mode="auto": the dedicated kernel if a bit-identical kb exists, otherwise the stock operations. Several outputs are compared as one."""
    flat = lambda y: torch.cat([v.reshape(-1).float() for v in y]) if isinstance(y, tuple) else y
    with torch.no_grad():
        kb = pick(name, shape, lambda: flat(reference()), lambda k: flat(candidate(k)))
    return reference() if kb is None else candidate(kb)


def pick(name, shape, reference, candidate, kbs=(16, 4, 8, 2, 1, 12, 6, 3)):
    """reference() -> stock result, candidate(kb) -> dedicated result. Returns the matching kb or None. Each shape is compared only once."""
    from .launch import Unsupported, grid_key

    key = (name, *grid_key(), *shape)
    if key not in CHOICE:
        ref, CHOICE[key] = reference(), "no bit-identical kb"
        for kb in kbs:
            try:
                same = torch.equal(candidate(kb), ref)
            except Unsupported:  # invalid input (ValueError) is passed on
                continue
            if same:
                CHOICE[key] = kb
                break
    hit = CHOICE[key]
    return hit if isinstance(hit, int) else None
