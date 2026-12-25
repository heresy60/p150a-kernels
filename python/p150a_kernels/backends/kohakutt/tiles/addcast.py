"""Base output (bf16) + adapter output (fp32) -> bf16 in one device kernel (p150a_tiles::add_cast).

The stock path takes two launches: convert the adapter output to bf16 (_to_copy), then add. This saves reading and writing a large tensor once.
The kernel unpacks both tiles into fp32 registers, adds them and packs to bf16 once. So the value can differ in the last digit from the stock path (which rounds twice).
On the CPU it is the plain formula y + d.to(y.dtype) (so that test references do not change)."""
import torch

from ... import registry

_OP = None


def _op():
    global _OP
    if _OP is not None:
        return _OP
    registry.require("kohakutt")
    import kohakutt.kernels as kk
    from kohakutt.dsl import metal as km

    @km.op("p150a_tiles::add_cast(Tensor y, Tensor d) -> Tensor", add_cast_template())
    def add_cast(y, d):
        if y.shape != d.shape or y.dtype != torch.bfloat16 or d.dtype != torch.float32:
            raise ValueError(f"add_cast: only bf16 + fp32 of the same shape {tuple(y.shape)} {y.dtype} {tuple(d.shape)} {d.dtype}")
        return km.Call(inputs={"y": y, "d": d}, outputs={"out": (list(y.shape), y.dtype)}, runtime={"tiles": kk.tile_count(y)})

    _OP = add_cast.op
    return _OP


def add_cast_template(block=2, ring=4):
    """The fp32 registers hold 4 tiles, so 2 pairs at a time (2 of y + 2 of d). Buffers are always reserved and pushed in units of block tiles (same rule as retile.py)."""
    from kohakutt.dsl import metal as km

    @km.program("p150a_add_cast")
    def program(p, y: km.TensorRef, d: km.TensorRef, out: km.Out):
        start, count = p.split(p.runtime("tiles"), min_per_core=4)
        cb_y, cb_d = p.cb(0, like=y, pages=block * ring), p.cb(1, like=d, pages=block * ring)
        cb_out = p.cb(16, like=out, pages=block * ring)

        @p.dm0
        def reader(k):
            for done, n in k.blocks(count, block):
                y_slot, d_slot = cb_y.reserve(block), cb_d.reserve(block)
                for j in k.range(block):
                    t = k.let("t", start + done + km.min(j, n - 1))  # missing places are filled with the last tile (not written)
                    k.read(y.page(t), y_slot[j])
                    k.read(d.page(t), d_slot[j])
                k.reads_done()
                cb_y.push(block)
                cb_d.push(block)

        @p.compute(fp32_dest=True, unpack_fp32=[cb_d])
        def compute(c):
            c.startup(cb_y, cb_d, cb_out)
            for _ in c.blocks(count, block):
                cb_y.wait(block)
                cb_d.wait(block)
                with c.registers():
                    c.srca_format(cb_y)
                    c.init("copy", cb_y)
                    for j in range(block):
                        c.copy(cb_y, j, j)  # bf16 fits into the fp32 registers unchanged
                    c.srca_format(cb_d)
                    c.init("copy", cb_d)
                    for j in range(block):
                        c.copy(cb_d, j, block + j)
                    c.init("add")
                    for j in range(block):
                        c.binary("add", j, block + j, j)
                    cb_out.reserve(block)
                    for j in range(block):
                        c.pack(j, cb_out)
                cb_out.push(block)
                cb_y.pop(block)
                cb_d.pop(block)

        @p.dm1
        def writer(k):
            for done, n in k.blocks(count, block):
                cb_out.wait(block)
                for j in k.range(n):
                    k.write(cb_out, out.page(start + done + j), j)
                k.flushed()
                cb_out.pop(block)
            k.writes_done()

    return program


def _plain(x):
    return x if x.is_contiguous() and x.storage_offset() == 0 else x.clone(memory_format=torch.contiguous_format)


def usable(y, d):
    """Can the kernel take this shape: on the card, bf16 + fp32, same shape, last two axes multiples of 32 (no padding inside tiles)."""
    return (y.device.type == "tt" and y.dtype == torch.bfloat16 and d.dtype == torch.float32 and y.shape == d.shape
            and y.dim() >= 2 and y.shape[-1] % 32 == 0 and y.shape[-2] % 32 == 0)


def add(y, d):
    """y + d.to(y.dtype). Value only (AddCast has the gradient)."""
    if usable(y, d):
        return _op()(_plain(y), _plain(d))
    return y + d.to(y.dtype)


class AddCast(torch.autograd.Function):
    """y (bf16) + d (fp32). Gradients as in the plain formula: unchanged to y, converted to the dtype of d for d."""

    @staticmethod
    def forward(ctx, y, d):
        ctx.dtype = d.dtype
        return add(y, d)

    @staticmethod
    def backward(ctx, g):
        return g, g.to(ctx.dtype)
