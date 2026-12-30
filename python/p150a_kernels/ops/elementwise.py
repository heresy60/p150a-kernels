"""Element-wise kernels: SiLU backward, residual, attention gate, SwiGLU, modulation. bf16 only. Steps that the stock version runs as several programs run in one program, and every step still rounds as before."""
from ..backends import registry
from ..config import Unsupported
from ..runtime import launch as core

ONE = True, False  # the outputs of a formula that has only one


def _same_bits(op, t):
    """Raises Unsupported if the stock operations of this backend give other bits for this size. The kernel could calculate it."""
    why = registry.backend().other_bits(op, core.rows(t.shape), core.tiles(t.shape[-1]), core.grid_key) if t.dim() > 1 else None
    if why:
        raise Unsupported(why)


def _run(formula, inputs, need, way, block, vectors=()):
    """inputs all have the same shape; vectors are (1, .., 1, C) and used for every row."""
    return core.call("elementwise", formula, list(inputs), list(vectors), *need, registry.backend().ELEMENTWISE_WAY[formula] if way is None else way, block)


def _pair(formula, tensors, need, way, block):
    """Formulas with two outputs. A side that is not needed is not computed and returned as None."""
    if not any(need):
        return None, None
    out = iter(_run(formula, tensors, need, way, block))
    return tuple(next(out) if n else None for n in need)


def silu_bwd(g, x, *, way=None, block=0):
    """Derivative of torch.nn.functional.silu(x): g * silu'(x)."""
    return _run("silu_bwd", [g, x], ONE, way, block)[0]


def swiglu(u, v, *, way=None, block=0):
    """silu(u) * v"""
    return _run("swiglu", [u, v], ONE, way, block)[0]


def swiglu_bwd(g, u, v, need=(True, True), *, way=None, block=0):
    """Derivatives (du, dv) of silu(u) * v."""
    return _pair("swiglu_bwd", [g, u, v], need, way, block)


def gate(y, z, *, way=None, block=0):
    """y * sigmoid(z)"""
    return _run("gate", [y, z], ONE, way, block)[0]


def gate_bwd(g, y, z, need=(True, True), *, way=None, block=0):
    """Derivatives (dy, dz) of y * sigmoid(z)."""
    return _pair("gate_bwd", [g, y, z], need, way, block)


def gated_add(h, g, z, *, way=None, block=0):
    """h + g * z. g is (1, .., 1, C).
    way 1 rounds the sum once, to nearest even, like a CPU. The stock sum (way 0, the default) rounds twice and always away from zero, which adds up over the residuals of a deep model."""
    return _run("gated_add", [h, z], ONE, way, block, [g])[0]


def modulate(n, a, b, *, way=None, block=0):
    """a * n + b. a and b are (1, .., 1, C). The caller has already added the 1 of (1 + scale) and passes it as a."""
    _same_bits("modulate", n)
    return _run("modulate", [n], ONE, way, block, [a, b])[0]


def scale_bwd(d, z, a, shift=False, *, step=0):
    """Derivatives of h + a * z and a * z + b for a gradient d: (d * a, sum over the rows of d * z[, sum over the rows of d]). a is (1, .., 1, C) and the sums have its shape."""
    _same_bits("scale_bwd", d)
    return core.call("scale_bwd", d, z, a, shift, step)


def situ(x, up=25.0, gate=4.0):
    """(gate tanh(g/gate) sigmoid(g)) * (up tanh(h/up)). h and g are the first and second half of the last axis of x. fp32 inside."""
    return core.call("situ", x, None, up, gate)[0]


def situ_bwd(d, x, up=25.0, gate=4.0):
    """Derivative of situ for x, both halves in one tensor."""
    return core.call("situ", x, d, up, gate)[0]
