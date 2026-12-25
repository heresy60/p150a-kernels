"""Reference formulas of the element-wise kernels, in torch only. Brackets and rounding places match the Kohaku-TT versions (tt_silu_backward, autograd of the product)."""
import torch


def silu_bwd(g, x):
    """Rounds to the input dtype at every step: g * (s * (x * (s * -1 + 1) + 1)), s = sigmoid(x)."""
    s = torch.sigmoid(x)
    return g * (s * (x * (s * -1.0 + 1.0) + 1.0))


def swiglu(u, v):
    return torch.nn.functional.silu(u) * v


def swiglu_bwd(g, u, v):
    """(du, dv). The stock version first forms the derivative of the product, g * v, and feeds it into the silu backward."""
    return silu_bwd(g * v, u), g * torch.nn.functional.silu(u)


def gate(y, z):
    return y * torch.sigmoid(z)


def gate_bwd(g, y, z):
    """(dy, dz). dz = ((g * s) * y) * (1 - s)"""
    s = torch.sigmoid(z)
    gs = g * s
    return gs, gs * y * (1 - s)


def gated_add(h, z, g):
    return h + g * z


def modulate(n, a, b):
    return a * n + b


def scale_bwd(d, z, a, shift=False):
    """(d * a, sum over the rows of d * z[, sum over the rows of d])"""
    return d * a, (d * z).sum_to_size(a.shape), *((d.sum_to_size(a.shape),) if shift else ())


def _situ_parts(x, up, gate):
    h, g = x.to(torch.promote_types(torch.float32, x.dtype)).chunk(2, -1)
    return torch.tanh(h / up), torch.tanh(g / gate), torch.sigmoid(g)


def situ(x, up=25.0, gate=4.0):
    """(gate tanh(g/gate) sigmoid(g)) * (up tanh(h/up)). h and g are the two halves of x. fp32 inside, rounded to the format of x once at the end."""
    th, tg, s = _situ_parts(x, up, gate)
    return ((gate * tg * s) * (up * th)).to(x.dtype)


def situ_bwd(d, x, up=25.0, gate=4.0):
    """Gradient for x, both halves in one tensor."""
    th, tg, s = _situ_parts(x, up, gate)
    d = d.to(th.dtype) * s
    dh = d * (gate * tg) * (1 - th * th)
    dg = d * (up * th) * ((1 - tg * tg) + gate * tg * (1 - s))
    return torch.cat([dh.to(x.dtype), dg.to(x.dtype)], -1)
