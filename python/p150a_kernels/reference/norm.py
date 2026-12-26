"""RMS norm of a query or key followed by the half-split rotary embedding, in the steps the stock path takes. On the card every step is a stock operation, on the CPU plain torch."""
import torch
import torch.nn.functional as F

D = 128


def _heads(x):
    """(.., L, heads*128) -> (L, heads, 128) in the dtype of x."""
    return x.reshape(-1, x.shape[-1] // D, D)


def _turn(y, cos, sin):
    a, b = y.chunk(2, -1)
    return torch.cat([a * cos + b * -sin, b * cos + a * sin], -1)


def norm_rotate(x, weight, cos, sin, eps):
    """cos, sin: (L, 64), one row per token, the same for every head."""
    y = F.rms_norm(_heads(x), (D,), weight, eps)  # rounded to the dtype of x before the rotation
    return _turn(y.to(cos.dtype), cos[:, None], sin[:, None]).to(x.dtype).reshape(x.shape)


def norm_rotate_bwd(d, x, weight, cos, sin, eps):
    g = _turn(_heads(d).to(cos.dtype), cos[:, None], -sin[:, None]).to(x.dtype)
    with torch.enable_grad():
        h = _heads(x).detach().requires_grad_()
        return torch.autograd.grad(F.rms_norm(h, (D,), weight, eps), h, g)[0].reshape(x.shape)
