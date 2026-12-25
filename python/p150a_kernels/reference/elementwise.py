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
