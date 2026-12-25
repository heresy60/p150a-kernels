"""PyTorch operations with the same meaning as lora_up_bwd, and the float64 reference."""


def up_bwd(g, h, b_rn, scale):
    """Stock device combination: convert g to fp32, then two products."""
    r, n = b_rn.shape
    f = g.to(h.dtype)
    return scale * (f @ b_rn.t()), scale * (h.reshape(-1, r).t() @ f.reshape(-1, n))


def truth(g, h, b_rn, scale):
    """float64 reference (dH, dB)."""
    r, n = b_rn.shape
    g, h, b = g.double() * scale, h.double(), b_rn.double()
    return g @ b.t(), h.reshape(-1, r).t() @ g.reshape(-1, n)
