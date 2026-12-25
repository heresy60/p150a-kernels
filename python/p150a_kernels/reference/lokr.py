"""PyTorch operations with the same meaning as the LoKr kernels, and the float64 reference. y = scale * kron(w1, w2) x, x [T, Q*S], w1 [P, Q], w2 [R, S]."""
import torch


def truth(x, w1, w2, up, scale):
    """float64 reference (y, dX, dW1, dW2). up is the gradient arriving at y."""
    t, q, s = x.shape[0], w1.shape[1], w2.shape[1]
    xd, ad, bd = (v.double().requires_grad_() for v in (x, w1, w2))
    yd = scale * torch.einsum("pq,rs,tqs->tpr", ad, bd, xd.view(t, q, s)).reshape(t, -1)
    yd.backward(up.double())
    return yd.detach(), xd.grad, ad.grad, bd.grad


def spread(n, device):
    """Selector [n*32, n] that expands one axis of w1 in units of 32."""
    return torch.eye(n).repeat_interleave(32, 0).to(device)


def composed(x, w1, w2, up, scale, mask):
    """Stock device combination: stack 32 tokens at a time and apply kron(w1, I32) from the left. mask keeps only the diagonal of each tile."""
    t, (p, q), (r, s) = x.shape[0], w1.shape, w2.shape
    full = -(-t // 32) * 32
    xx, a, b = (v.detach().clone().requires_grad_() for v in (x, w1, w2))
    k = (spread(p, x.device) @ a @ spread(q, x.device).t()) * mask
    wide = torch.nn.functional.pad(xx, (0, 0, 0, full - t)) if full != t else xx
    z = wide.to(b.dtype).view(full // 32, 32, q, s).transpose(1, 2).reshape(full // 32, q * 32, s) @ b.t()
    y = scale * (k @ z).view(full // 32, p, 32, r).transpose(1, 2).reshape(full, p * r)[:t].to(xx.dtype)
    y.backward(up)
    return y.detach(), xx.grad, a.grad, b.grad


class LeftMix(torch.autograd.Function):
    """k [P*32, Q*32] @ h [G, Q*32, d]. The gradient of k is one product per group, then the sum."""

    @staticmethod
    def forward(ctx, k, h):
        ctx.save_for_backward(k, h)
        return torch.bmm(k.expand(h.shape[0], -1, -1), h)

    @staticmethod
    def backward(ctx, g):
        k, h = ctx.saved_tensors
        return torch.bmm(g, h.transpose(1, 2)).sum(0), torch.bmm(k.t().expand(g.shape[0], -1, -1), g)


def stacked(x, w1, w2, up_p, up_q, mask, stack, unstack):
    """The fastest arrangement of stock products for y = kron(w1, w2) x, x [.., T, Q*S] in bf16: slices are stacked along the rows, and w1 is mixed on the narrower side. The kernels are compared with this one.
    stack(x, q, dtype) and unstack(h, p, shape, dtype) are the differentiable rearrangements of backends/kohakutt/tiles/retile.py (no arithmetic)."""

    (p, q), (r, s) = w1.shape, w2.shape
    k = torch.mm(torch.mm(up_p, w1), up_q.t()) * mask
    h = stack(x, q, w2.dtype)
    h = torch.matmul(LeftMix.apply(k, h), w2.t()) if s < r else LeftMix.apply(k, torch.matmul(h, w2.t()))
    return unstack(h, p, (*x.shape[:-1], p * r), x.dtype)
