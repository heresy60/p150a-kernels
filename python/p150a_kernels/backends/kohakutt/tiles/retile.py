"""One device kernel that moves tiles under the same number and changes only shape and dtype (bf16 <-> fp32), and the stack / unstack for LoKr built on it.

(S, 32, m*n) and (S, m*32, n), the m slices of the last axis stacked along the front axis, have the same row-major tile order when n is a multiple of 32:
tile (s, r*w + c) == tile (s, r, c), w = n/32. So on the card the work of cat is just a change of label.
The kernel reads tile i and writes it to tile i through the registers. The unpacker / packer do bf16 <-> fp32 (typecast.h of the backend does the same without the SFPU).
On the CPU the same value is computed with chunk + cat (the reference)."""
import torch

from ... import registry

_OP = None


def _op():
    """Registers the kernel as the torch op p150a_tiles::retile (once, on first use)."""
    global _OP
    if _OP is not None:
        return _OP
    registry.require("kohakutt")
    import kohakutt.kernels as kk
    from kohakutt.dsl import metal as km

    @km.op("p150a_tiles::retile(Tensor a, int[] sizes, ScalarType dtype) -> Tensor", retile_template())
    def retile(a, sizes, dtype):
        if kk.tile_count(a) != kk.tile_count(sizes) or any(v % 32 for v in (*a.shape[-2:], *sizes[-2:])):
            raise ValueError(f"retile: tile counts differ or not a multiple of 32 {tuple(a.shape)} -> {tuple(sizes)}")
        return km.Call(inputs={"a": a}, outputs={"out": (list(sizes), dtype)}, runtime={"tiles": kk.tile_count(a)})

    _OP = retile.op
    return _OP


def retile_template(block=4, ring=4):
    """reader: reads tiles [start, start+count) block at a time / compute: copy + repack / writer: writes to the same numbers."""
    from kohakutt.dsl import metal as km

    @km.program("p150a_retile")
    def program(p, a: km.TensorRef, out: km.Out):
        start, count = p.split(p.runtime("tiles"), min_per_core=4)
        cb_in, cb_out = p.cb(0, like=a, pages=block * ring), p.cb(16, like=out, pages=block * ring)

        # Buffers are always reserved / pushed in units of block tiles (so the ring stays in step). If the last batch of a core is short,
        # the rest is filled with the last tile (so that uninitialised L1 is never unpacked) and not written.
        @p.dm0
        def reader(k):
            for done, n in k.blocks(count, block):
                slot = cb_in.reserve(block)
                for j in k.range(block):
                    k.read(a.page(start + done + km.min(j, n - 1)), slot[j])
                k.reads_done()
                cb_in.push(block)

        @p.compute(fp32_dest=True, unpack_fp32=[cb_in] if a.dtype == "float32" else ())
        def compute(c):
            c.startup(cb_in, None, cb_out)
            c.init("copy", cb_in)
            for _ in c.blocks(count, block):
                cb_in.wait(block)
                with c.registers():
                    for j in range(block):
                        c.copy(cb_in, j, j)
                    cb_out.reserve(block)
                    for j in range(block):
                        c.pack(j, cb_out)
                cb_out.push(block)
                cb_in.pop(block)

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
    """The kernel reads the stored tiles in order from number 0, so sliced views and expanded tensors are copied first."""
    return x if x.is_contiguous() and x.storage_offset() == 0 else x.clone(memory_format=torch.contiguous_format)


def stack(x, m, dtype):
    """(.., T, m*n) -> (T/32, m*32, n) in dtype. T and n are multiples of 32; leading axes are merged."""
    t, w = x.numel() // x.shape[-1], x.shape[-1]
    s, n = t // 32, w // m
    if x.device.type == "tt":
        return _op()(_plain(x), [s, m * 32, n], dtype)
    return torch.cat(x.reshape(s, 32, w).to(dtype).chunk(m, -1), -2)


def unstack(h, m, shape, dtype):
    """(S, m*32, n) -> shape (.., T, m*n) in dtype. The inverse of stack."""
    if h.device.type == "tt":
        return _op()(_plain(h), list(shape), dtype)
    return torch.cat(h.chunk(m, -2), -1).to(dtype).reshape(shape)


class Stack(torch.autograd.Function):
    """stack. The backward is unstack and returns the gradient in the dtype of the input."""

    @staticmethod
    def forward(ctx, x, m, dtype):
        ctx.m, ctx.shape, ctx.dtype = m, x.shape, x.dtype
        return stack(x, m, dtype)

    @staticmethod
    def backward(ctx, g):
        return unstack(g, ctx.m, ctx.shape, ctx.dtype), None, None


class Unstack(torch.autograd.Function):
    """unstack. The backward is stack and returns the gradient in the dtype of h."""

    @staticmethod
    def forward(ctx, h, m, shape, dtype):
        ctx.m, ctx.dtype = m, h.dtype
        return unstack(h, m, shape, dtype)

    @staticmethod
    def backward(ctx, g):
        return stack(g, ctx.m, ctx.dtype), None, None, None
