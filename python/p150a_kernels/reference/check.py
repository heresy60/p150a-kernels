"""Pass criterion: identical bits, or an error against float64 of at most 1.05 times that of the stock device operations."""
import torch


def tuple_of(y):
    return y if isinstance(y, tuple) else (y,)


def bits(ref, new):
    a, b = [v.cpu() for v in tuple_of(ref)], [v.cpu() for v in tuple_of(new)]
    return all(p.shape == q.shape and p.dtype == q.dtype and torch.equal(p, q) for p, q in zip(a, b)), "bits"


def errors(truth, names, ref, new):
    out, good = [], True
    for n, t, a, b in zip(names, truth, ref, new):
        size = t.norm().item()
        ea, eb = ((v.cpu().double() - t).norm().item() / (size or 1) for v in (a, b))
        good &= eb <= ea * 1.05 and bool(torch.isfinite(b.cpu()).all())
        out.append(f"{n} {ea:.3e}/{eb:.3e}")
    return good, "f64 error stock/dedicated " + " ".join(out)
