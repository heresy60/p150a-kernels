"""Half-split rotary embedding in one device kernel (p150a_tiles::rotate): out = x*cos + S(x)*sin (S = swap the two halves within width 128).

The stock path takes six launches (up to fp32, two products, the cat that swaps the halves, the sum, down to bf16). Width 128 is 4 tiles and a half is 2 tiles, so
the swap only means reading other tile numbers: within a group of 4 tiles the partner of tile j is (j+2)%4.
The kernel reads tile i and writes tile i, so it can write straight into another shape with the same tile order (same principle as retile.py):
(L*heads, 128) <-> (1, L, heads*128). So the copy that reshuffles a wide tensor per head is not needed.
The backward is the same kernel: g*cos + S(g*sin) = g*cos + S(g)*S(sin)."""
import torch

from ... import registry
from . import retile

D = 128
_OP = None


def _op():
    global _OP
    if _OP is not None:
        return _OP
    registry.require("kohakutt")
    import kohakutt.kernels as kk
    from kohakutt.dsl import metal as km

    @km.op("p150a_tiles::rotate(Tensor x, Tensor cos, Tensor sin, int[] sizes) -> Tensor", rotate_template())
    def rotate_op(x, cos, sin, sizes):
        n = kk.tile_count(x)
        ok = (x.dtype == torch.bfloat16 and cos.dtype == sin.dtype == torch.float32 and cos.shape == sin.shape and cos.shape[-1] == D
              and n == kk.tile_count(cos) == kk.tile_count(sizes) and x.shape[-1] % D == 0 and sizes[-1] % D == 0
              and not any(v % 32 for v in (*x.shape[-2:], *cos.shape[-2:], *sizes[-2:])))
        if not ok:
            raise ValueError(f"rotate: shape / dtype does not match {tuple(x.shape)} {x.dtype} table {tuple(cos.shape)} {cos.dtype} -> {tuple(sizes)}")
        return km.Call(inputs={"x": x, "cos": cos, "sin": sin}, outputs={"out": (list(sizes), x.dtype)}, runtime={"groups": n // 4})

    _OP = rotate_op.op
    return _OP


def rotate_template(ring=2):
    """One group = the 4 tiles of width 128. The reader reads 4 tiles each of x / cos / sin, compute does x_j*cos_j + x_partner*sin_j per tile, the writer writes to the same numbers."""
    from kohakutt.dsl import metal as km

    @km.program("p150a_rotate")
    def program(p, x: km.TensorRef, cos: km.TensorRef, sin: km.TensorRef, out: km.Out):
        start, count = p.split(p.runtime("groups"), min_per_core=1)
        cb_x, cb_c, cb_s = p.cb(0, like=x, pages=4 * ring), p.cb(1, like=cos, pages=4 * ring), p.cb(2, like=sin, pages=4 * ring)
        cb_out = p.cb(16, like=out, pages=4 * ring)

        @p.dm0
        def reader(k):
            for i in k.range(count):
                xs, cs, ss = cb_x.reserve(4), cb_c.reserve(4), cb_s.reserve(4)
                t = k.let("t", (start + i) * 4)
                for j in range(4):
                    k.read(x.page(t + j), xs[j])
                    k.read(cos.page(t + j), cs[j])
                    k.read(sin.page(t + j), ss[j])
                k.reads_done()
                cb_x.push(4)
                cb_c.push(4)
                cb_s.push(4)

        @p.compute(fp32_dest=True, unpack_fp32=[cb_c, cb_s])
        def compute(c):
            c.startup(cb_x, cb_c, cb_out)
            for _ in c.range(count):
                cb_x.wait(4)
                cb_c.wait(4)
                cb_s.wait(4)
                for j in range(4):
                    with c.registers():
                        c.srca_format(cb_x)
                        c.init("copy", cb_x)
                        c.copy(cb_x, j, 0)            # bf16 fits into the fp32 registers unchanged
                        c.copy(cb_x, (j + 2) % 4, 1)  # the partner from the other half
                        c.srca_format(cb_c)
                        c.init("copy", cb_c)
                        c.copy(cb_c, j, 2)
                        c.srca_format(cb_s)
                        c.init("copy", cb_s)
                        c.copy(cb_s, j, 3)
                        c.init("mul")
                        c.binary("mul", 0, 2, 0)
                        c.binary("mul", 1, 3, 1)
                        c.init("add")
                        c.binary("add", 0, 1, 0)
                        cb_out.reserve(1)
                        c.pack(0, cb_out)
                    cb_out.push(1)
                cb_x.pop(4)
                cb_c.pop(4)
                cb_s.pop(4)

        @p.dm1
        def writer(k):
            for i in k.range(count):
                t = k.let("t", (start + i) * 4)
                for j in range(4):
                    cb_out.wait(1)
                    k.write(cb_out, out.page(t + j))
                    k.flushed()
                    cb_out.pop(1)
            k.writes_done()

    return program


def _rows(x):
    """(rows, 128) read in tile order. (N, 128) stays as is; a wide (.., L, m*128) uses the order of retile.stack."""
    if x.dim() == 2 and x.shape[-1] == D:
        return x
    return retile.stack(x, x.shape[-1] // D, x.dtype).reshape(-1, D)


def _swap(x):
    return torch.cat([x[..., D // 2:], x[..., :D // 2]], -1)


def usable(x, cos, shape):
    return (x.device.type == "tt" and x.dtype == torch.bfloat16 and cos.dtype == torch.float32
            and not any(v % 32 for v in (*x.shape[-2:], *shape[-2:])) and x.shape[-1] % D == 0 and shape[-1] % D == 0)


def rotate(x, cos, sin, shape):
    """Rotates x (bf16, tile order as in the tables) into shape. Value only (Rotate has the gradient)."""
    shape = tuple(shape)
    if usable(x, cos, shape):
        return _op()(retile._plain(x), cos, sin, list(shape))
    h = _rows(x).to(cos.dtype)
    r = (h * cos + _swap(h) * sin).to(x.dtype)  # same formula as when it is not done in one step
    if r.shape == shape:
        return r
    m = shape[-1] // D
    return retile.unstack(r.reshape(-1, m * 32, D), m, shape, r.dtype)


class Rotate(torch.autograd.Function):
    """rotate. sin_back = S(sin). The gradient returns in the shape of x."""

    @staticmethod
    def forward(ctx, x, cos, sin, sin_back, shape):
        ctx.save_for_backward(cos, sin_back)
        ctx.shape = tuple(x.shape)
        return rotate(x, cos, sin, shape)

    @staticmethod
    def backward(ctx, g):
        cos, sin_back = ctx.saved_tensors
        return rotate(g, cos, sin_back, ctx.shape), None, None, None, None
