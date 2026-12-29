"""Reference formula of the accurate attention backward, in torch only."""
import torch


def attention_backward(grad, q, k, v, scale=None, keys=None, chunk=None):
    """(dq, dk, dv) of softmax(q k^T * scale) v. grad and q are [H, L, D], k and v [KV, L, D], H a multiple of KV (query head h uses k and v of h // (H / KV)).
    keys: bool (L,), True = may be looked at. If there is none, all gradients are 0. chunk: this many k/v heads at a time. Computed in fp32, or fp64 for fp64 inputs, and returned in the format of the inputs.

    P = softmax, T = grad v^T, dS = P * (T - rowsum(P * T)) * scale, dq = dS k, dk = dS^T q, dv = P^T grad. The row sum uses the P and T of this very formula."""
    wide, n, groups = torch.promote_types(torch.float32, q.dtype), k.shape[0], q.shape[0] // k.shape[0]
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    drop = None if keys is None else (1 - keys.to(wide)) * -1e30
    parts = []
    for g, a, b, c in zip(*(t.to(wide).split(m * (chunk or n)) for t, m in ((grad, groups), (q, groups), (k, 1), (v, 1)))):
        b, c = (t.repeat_interleave(groups, 0) for t in (b, c))
        s = (a @ b.mT) * scale
        p = s.softmax(-1) if keys is None else (s + drop).softmax(-1) * keys  # softmax spreads 1 over the hidden keys if there are no others
        t = g @ c.mT
        ds = p * (t - (p * t).sum(-1, True)) * scale
        both = lambda t: t.unflatten(0, (-1, groups)).sum(1)
        parts.append((ds @ b, both(ds.mT @ a), both(p.mT @ g)))
    return tuple(torch.cat(t).to(x.dtype) for t, x in zip(zip(*parts), (q, k, v)))
