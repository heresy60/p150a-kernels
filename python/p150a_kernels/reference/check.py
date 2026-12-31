"""Pass criterion: identical bits, or an error against float64 of at most 1.05 times that of the stock device operations."""
import torch


def tuple_of(y):
    return y if isinstance(y, tuple) else (y,)


STORED = {2: torch.int16, 4: torch.int32, 8: torch.int64}  # bytes of a value -> the integer with these bits


def same(a, b):
    """The same number of outputs, each with the same shape, format and bits: +0 and -0 differ. A NaN is never the same as anything."""
    a, b = (tuple(v.detach().cpu() for v in tuple_of(y)) for y in (a, b))
    equal = lambda p, q: torch.equal(p, q) and torch.equal(*(v.view(STORED[v.element_size()]) for v in (p, q)))
    return len(a) == len(b) and all(p.shape == q.shape and p.dtype == q.dtype and equal(p, q) for p, q in zip(a, b))


def bits(ref, new):
    return same(ref, new), "bits"


def errors(truth, names, ref, new):
    if not len(names) == len(truth) == len(ref) == len(new):
        return False, f"{len(names)} outputs expected, stock {len(ref)}, dedicated {len(new)}"
    out, good = [], True
    for n, t, a, b in zip(names, truth, ref, new):
        size = t.norm().item()
        ea, eb = ((v.cpu().double() - t).norm().item() / (size or 1) for v in (a, b))
        good &= eb <= ea * 1.05 and bool(torch.isfinite(b.cpu()).all())
        out.append(f"{n} {ea:.3e}/{eb:.3e}")
    return good, "f64 error stock/dedicated " + " ".join(out)
