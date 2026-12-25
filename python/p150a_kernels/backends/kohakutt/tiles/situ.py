"""SiTU, a gated activation, in one device kernel each way (p150a_tiles::situ, p150a_tiles::situ_bwd).

y = (B tanh(g/B) sigmoid(g)) * (A tanh(h/A)), A = up, B = gate. h and g are the two halves of the last axis of one tensor, h first. The kernels read both halves from that
tensor and the backward writes both gradients into one tensor of the same shape, so nothing is copied to split or join them.
The stock path runs every step as its own program and stores every intermediate in fp32. Here the intermediates stay in the fp32 registers and every step rounds
exactly as the stock step does, so the results are bit-identical.

Two details decide the bits. h/25 has to go through the division of the stock operation (a reciprocal with corrections): a product with 1/25, or a correctly rounded
quotient, changes the last fp32 digit of some elements and a few bf16 results with it. Only a power of two may be a product. And tanh and sigmoid need different
constant registers, so they run as separate vector functions.

Input checks are in ops/elementwise.py."""
import math

from ... import registry

_OPS = {}


def _functions(up, gate):
    """Vector functions on register slots, written like the stock steps: every product and sum rounds on its own."""
    from kohakutt.dsl.metal import sfpu as f

    a, b, c = f.operands(3)
    x, y = f.operands(2)
    (z,) = f.operands(1)
    power = lambda v: math.frexp(v)[0] == 0.5  # then the product with 1/v is exact and a division is not needed
    return {
        **{f"over_{n}": f.sfpu_fn(f"situ_over_{n}", z * (1.0 / v)) for n, v in (("up", up), ("gate", gate)) if power(v)},
        "tanh": f.sfpu_fn("situ_tanh", f.tanh(z)),
        "sigmoid": f.sfpu_fn("situ_sigmoid", f.sigmoid(z)),
        # forward from (tanh h, tanh g, s)
        "forward": f.sfpu_fn("situ_forward", ((gate * b) * c) * (up * a)),
        # backward: d*s, then the bracket of dg from (tanh g, s), then dg from (d*s, tanh h, bracket) and dh from (d*s, tanh g, tanh h)
        "scale": f.sfpu_fn("situ_scale", x * y),
        "bracket": f.sfpu_fn("situ_bracket", (1.0 - x * x) + (gate * x) * (1.0 - y)),
        "dg": f.sfpu_fn("situ_dg", (a * (up * b)) * c),
        "dh": f.sfpu_fn("situ_dh", (a * (gate * b)) * (1.0 - c * c)),
    }


def _divide(c, f, name, value, slot, out, scratch):
    """out = slot / value with the bits of the stock division. scratch holds the divisor and may be out."""
    if f"over_{name}" in f:
        c.init("mul")
        c.run(f[f"over_{name}"], slot, out=out)
        return
    c.init("fill")
    c.op("fill", scratch, value=value)
    c.init("div")
    c.op("div", slot, scratch, out)


def situ_template(ring=4, block=4):
    """One output tile per step: h and g tiles in slots 0 and 1."""
    from kohakutt.dsl import metal as km

    @km.program("p150a_situ")
    def program(p, x: km.TensorRef, out: km.Out, up: km.Static, gate: km.Static):
        f = _functions(up, gate)
        start, count = p.split(p.runtime("tiles"), min_per_core=1)
        width = p.runtime("width")
        buffer = lambda i, ref, name: p.cb(i, like=ref, pages=block * ring, name=name)
        cb_h, cb_g, cb_out = buffer(0, x, "h"), buffer(1, x, "g"), buffer(16, out, "y")

        @p.dm0
        def reader(k):
            for done, n in k.blocks(count, block):
                hs, gs = cb_h.reserve(block), cb_g.reserve(block)
                for j in k.range(block):
                    t = k.let("t", start + done + km.min(j, n - 1))  # missing places repeat the last tile (not written)
                    page = k.let("page", t + (t // width) * width)
                    k.read(x.page(page), hs[j])
                    k.read(x.page(page + width), gs[j])
                k.reads_done()
                cb_h.push(block)
                cb_g.push(block)

        @p.compute(fp32_dest=True)
        def compute(c):
            c.startup(cb_h, cb_g, cb_out)
            c.init("copy", cb_h)  # one setup for all inputs, they have the same format
            for _ in c.blocks(count, block):
                cb_h.wait(block)
                cb_g.wait(block)
                for j in range(block):
                    with c.registers():
                        c.copy(cb_h, j, 0)
                        c.copy(cb_g, j, 1)
                        _divide(c, f, "up", up, 0, 0, 3)
                        _divide(c, f, "gate", gate, 1, 2, 2)
                        c.init("tanh")
                        c.run(f["tanh"], 0, out=0)
                        c.run(f["tanh"], 2, out=2)
                        c.init("silu")
                        c.run(f["sigmoid"], 1, out=1)
                        c.init("mul")
                        c.run(f["forward"], 0, 2, 1, out=0)
                        cb_out.reserve(1)
                        c.pack(0, cb_out)
                    cb_out.push(1)
                cb_h.pop(block)
                cb_g.pop(block)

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


def situ_bwd_template(ring=4, block=4):
    """One pair of output tiles per step: d, h and g in slots 0 to 2, slot 3 is scratch. dh and dg go to the two halves of one tensor, like the input."""
    from kohakutt.dsl import metal as km

    @km.program("p150a_situ_bwd")
    def program(p, d: km.TensorRef, x: km.TensorRef, out: km.Out, up: km.Static, gate: km.Static):
        f = _functions(up, gate)
        start, count = p.split(p.runtime("tiles"), min_per_core=1)
        width = p.runtime("width")
        buffer = lambda i, ref, name: p.cb(i, like=ref, pages=block * ring, name=name)
        cb_d, cb_h, cb_g = buffer(0, d, "d"), buffer(1, x, "h"), buffer(2, x, "g")
        cb_dh, cb_dg = buffer(16, out, "dh"), buffer(17, out, "dg")

        @p.dm0
        def reader(k):
            for done, n in k.blocks(count, block):
                ds, hs, gs = cb_d.reserve(block), cb_h.reserve(block), cb_g.reserve(block)
                for j in k.range(block):
                    t = k.let("t", start + done + km.min(j, n - 1))
                    page = k.let("page", t + (t // width) * width)
                    k.read(d.page(t), ds[j])
                    k.read(x.page(page), hs[j])
                    k.read(x.page(page + width), gs[j])
                k.reads_done()
                for cb in (cb_d, cb_h, cb_g):
                    cb.push(block)

        @p.compute(fp32_dest=True)
        def compute(c):
            c.startup(cb_d, cb_h, cb_dh)
            c.init("copy", cb_d)  # one setup for all inputs, they have the same format
            for _ in c.blocks(count, block):
                for cb in (cb_d, cb_h, cb_g):
                    cb.wait(block)
                for j in range(block):
                    with c.registers():
                        for slot, cb in enumerate((cb_d, cb_h, cb_g)):
                            c.copy(cb, j, slot)
                        _divide(c, f, "up", up, 1, 1, 3)
                        _divide(c, f, "gate", gate, 2, 3, 3)
                        c.init("tanh")
                        c.run(f["tanh"], 1, out=1)
                        c.run(f["tanh"], 3, out=3)
                        c.init("silu")
                        c.run(f["sigmoid"], 2, out=2)
                        c.init("mul")
                        c.run(f["scale"], 0, 2, out=0)
                        c.run(f["bracket"], 3, 2, out=2)
                        c.run(f["dg"], 0, 1, 2, out=2)
                        c.run(f["dh"], 0, 3, 1, out=0)
                        cb_dh.reserve(1)
                        c.pack(0, cb_dh)
                        cb_dg.reserve(1)
                        c.pack(2, cb_dg)
                    cb_dh.push(1)
                    cb_dg.push(1)
                for cb in (cb_d, cb_h, cb_g):
                    cb.pop(block)

        @p.dm1
        def writer(k):
            for done, n in k.blocks(count, block):
                cb_dh.wait(block)
                cb_dg.wait(block)
                for j in k.range(n):
                    t = k.let("t", start + done + j)
                    page = k.let("page", t + (t // width) * width)
                    k.write(cb_dh, out.page(page), j)
                    k.write(cb_dg, out.page(page + width), j)
                k.flushed()
                cb_dh.pop(block)
                cb_dg.pop(block)
            k.writes_done()

    return program


def _op(name):
    if name in _OPS:
        return _OPS[name]
    registry.require("kohakutt")
    import kohakutt.kernels as kk
    from kohakutt.dsl import metal as km

    if name == "situ":
        @km.op("p150a_tiles::situ(Tensor x, float up, float gate) -> Tensor", situ_template())
        def launch(x, up, gate):
            return km.Call(inputs={"x": x}, outputs={"out": ([*x.shape[:-1], x.shape[-1] // 2], x.dtype)}, static={"up": up, "gate": gate},
                           runtime={"tiles": kk.tile_count(x) // 2, "width": x.shape[-1] // 64})
    else:
        @km.op("p150a_tiles::situ_bwd(Tensor d, Tensor x, float up, float gate) -> Tensor", situ_bwd_template())
        def launch(d, x, up, gate):
            return km.Call(inputs={"d": d, "x": x}, outputs={"out": (list(x.shape), x.dtype)}, static={"up": up, "gate": gate},
                           runtime={"tiles": kk.tile_count(d), "width": d.shape[-1] // 32})
    _OPS[name] = launch.op
    return launch.op


def situ(x, up, gate):
    return _op("situ")(x, up, gate)


def situ_bwd(d, x, up, gate):
    return _op("situ_bwd")(d, x, up, gate)
