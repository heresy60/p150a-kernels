# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
# SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
#
# SPDX-License-Identifier: Apache-2.0
#
# The lines above are those of TT-Metalium's ckernel_sfpu_tanh.h, ckernel_sfpu_exp.h, ckernel_sfpu_recip.h and ckernel_sfpu_binary.h (Blackhole). The vector functions of this file
# are adapted from them and were modified. The rest of the file is this project's, see LICENSE and NOTICE.
#
# The exponential inside the sigmoid follows _sfpu_exp_fp32_accurate_ of ckernel_sfpu_exp.h, which carries this notice:
#
# The _sfpu_exp_fp32_accurate_ code is derived from code by Norbert Juffa.
#
# Copyright (c) 2015-2021, Norbert Juffa
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""SiTU, a gated activation, in one device kernel each way (p150a_tiles::situ, p150a_tiles::situ_bwd).

y = (B tanh(g/B) sigmoid(g)) * (A tanh(h/A)), A = up, B = gate. h and g are the two halves of the last axis of one tensor, h first. The kernels read both halves from that
tensor and the backward writes both gradients into one tensor of the same shape, so nothing is copied to split or join them.
The stock path runs every step as its own program and stores every intermediate in fp32. Here the intermediates stay in the fp32 registers and every step rounds
exactly as the stock step does, so the results are bit-identical.

The time is the vector unit's, and the number of instructions decides it. So the vector functions are adapted from the TT-Metalium functions named below (Apache-2.0,
see NOTICE): same arithmetic, but constants are loaded once per face instead of once per vector, and steps that follow each other share one loop.

Two details decide the bits. h/25 has to follow the division of the stock operation (a reciprocal with corrections): a product with 1/25, or a correctly rounded
quotient, changes the last fp32 digit of some elements and a few bf16 results with it. Only a power of two may be a product. And tanh and sigmoid need different
constant registers, so they run as separate vector functions.

Input checks are in ops/elementwise.py."""
import math
import re
import struct

from ... import registry

_OPS = {}


# y = tanh(x), the steps of _sfpu_tanh_fp32_accurate_ (ckernel_sfpu_tanh.h). Its init sets the three constant registers.
_TANH = """
        sfpi::vFloat j = x * sfpi::vConstFloatPrgm0;
        sfpi::vFloat p = x + x;
        sfpi::vMag m = sfpi::convert<sfpi::vUInt8>(j, sfpi::RoundMode::Nearest);
        sfpi::vInt i = m;
        j = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);
        p = sfpi::setsgn(p, 0);
        sfpi::vFloat f = j * sfpi::vConstFloatPrgm1 + p;
        sfpi::vFloat r = 1.974105835e-04f;
        r = r * f + 1.393318176e-3f;
        r = r * f + 8.331298828e-3f;
        r = r * f + TANH_C3;
        sfpi::vFloat s = f * f;
        r = r * f + sfpi::vConstFloatPrgm2;
        sfpi::vFloat w = 0.5f;
        r = __builtin_rvtt_sfpmad(r.get(), f.get(), w.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vInt e = i + 126;
        r = r * s + f;
        sfpi::vFloat scale = sfpi::setexp(sfpi::vFloat(0.0f), e);
        sfpi::vFloat bias = scale - w;
        p = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(p) - 1);
        sfpi::vFloat x0 = r * scale + bias;
        sfpi::vFloat y = p * 0.0f + 1.0f;
        sfpi::vFloat x1 = x0 + 1.0f;
        v_if(i < 61) {
            sfpi::vFloat rcp = sfpi::approx_recip(x1);
            sfpi::vFloat t = -x1 * rcp + 1.0f;
            y = x;
            rcp = rcp * t + rcp;
            sfpi::vFloat y0 = x0 * rcp;
            sfpi::vInt x_exp = sfpi::exexp(x, sfpi::ExponentMode::Biased);
            t = -x1 * y0 + x0;
            v_if(x_exp >= 115) { y = t * rcp + y0; }
            v_endif;
        }
        v_endif;
        y = sfpi::copysgn(y, x);
        sfpi::dst_reg[out * 32] = y;"""

# x = v / DIVISOR, the steps of calculate_sfpu_binary_div (ckernel_sfpu_binary.h). The divisor is MANTISSA * 2^EXPONENT and constant, so its reciprocal is found once.
_RECIPROCAL = """
    sfpi::vFloat seed = sfpi::approx_recip(sfpi::vFloat(MANTISSA));
    sfpi::vFloat miss = sfpi::vFloat(MANTISSA) * seed - 2.0f;
    const sfpi::vFloat rec = seed * -miss - 0.0f;"""
_DIVIDE = """
        const sfpi::vFloat v = sfpi::dst_reg[a * 32];
        sfpi::vInt ea = sfpi::exexp(v, sfpi::ExponentMode::Biased);
        sfpi::vFloat x;
        {
            sfpi::vFloat ma = sfpi::setexp(v, 127);
            sfpi::vFloat q = ma * rec;
            sfpi::vFloat residual = ma - q * MANTISSA;
            q = q + residual * rec;
            x = q * sfpi::setexp(sfpi::vFloat(1.0f), ea - (EXPONENT));
        }
        // zero, inf, nan and quotients outside the normal range: tanh gives 0, 1 or nan for them, a plain product is enough
        v_if(!(ea >= LOWEST && ea < HIGHEST)) { x = v * INVERSE + 0.0f; }
        v_endif;"""

# z = sigmoid(g) = 1 / (1 + exp(-g)), the steps of _sfpu_exp_fp32_accurate_ (ckernel_sfpu_exp.h) and sfpu_reciprocal_iter<2> (its init sets Prgm0)
_SIGMOID_CONSTANTS = """
    sfpi::vConstFloatPrgm1 = -6.93145752e-1f;
    sfpi::vConstFloatPrgm2 = -1.42860677e-6f;
    const sfpi::vFloat k0 = 1.442695f, k1 = 8.37312452e-3f, k2 = 4.16695364e-2f;"""
_SIGMOID = """
        sfpi::vFloat z;
        {
            sfpi::vFloat n = -sfpi::vFloat(sfpi::dst_reg[a * 32]);
            sfpi::vFloat j = k0 * n;
            sfpi::vFloat r = 1.37805939e-3f;
            sfpi::vSMag16 sm = sfpi::convert<sfpi::vSMag16>(j, sfpi::RoundMode::Nearest);
            j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
            sfpi::vFloat f = j * sfpi::vConstFloatPrgm1 + n;
            f = j * sfpi::vConstFloatPrgm2 + f;
            r = r * f + k1;
            r = r * f + k2;
            r = r * f + 1.66664720e-1f;
            r = r * f + 4.99999851e-1f;
            sfpi::vInt i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
            z = r * f + 1.0f;
            i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
            r = z * f + 1.0f;
            z *= std::numeric_limits<float>::infinity();
            sfpi::vInt e = sfpi::exexp(r, sfpi::ExponentMode::Biased) + i;
            v_if(sfpi::nearby(e < 255)) {
                z = sfpi::setexp(r, e);
                v_if(sfpi::nearby(e < 1)) { z = 0.0f; }
                v_endif;
            }
            v_endif;
        }
        z = ckernel::sfpu::sfpu_reciprocal_iter<2>(1.0f + z);"""

# forward, after the sigmoid: ((B tanh g) s) (A tanh h). Slots: a = g, b = tanh h, c = tanh g
_PRODUCT = """
        z = (GATE * sfpi::vFloat(sfpi::dst_reg[c * 32])) * z;
        z = z * (UP * sfpi::vFloat(sfpi::dst_reg[b * 32]));
        sfpi::dst_reg[out * 32] = z;"""

# backward: dg = ((d s) (A tanh h)) ((1 - tanh^2 g) + (B tanh g) (1 - s)), dh = ((d s) (B tanh g)) (1 - tanh^2 h)
# Slots: a = d and then dh, b = tanh h, c = tanh g, out = s and then dg. The builtin rounds a sum on its own, as the stock step does.
_GRADIENTS = """
        const sfpi::vFloat s = sfpi::dst_reg[out * 32];
        const sfpi::vFloat ds = sfpi::vFloat(sfpi::dst_reg[a * 32]) * s;
        sfpi::vFloat v = sfpi::dst_reg[c * 32];
        sfpi::vFloat square = v * v;
        sfpi::vFloat bracket = __builtin_rvtt_sfpmad(one.get(), one.get(), (-square).get(), 0);
        v = GATE * v;
        sfpi::vFloat right = v * (one - s);
        bracket = __builtin_rvtt_sfpmad(one.get(), bracket.get(), right.get(), 0);
        v = ds * v;
        sfpi::vFloat u = sfpi::dst_reg[b * 32];
        square = u * u;
        square = __builtin_rvtt_sfpmad(one.get(), one.get(), (-square).get(), 0);
        sfpi::dst_reg[a * 32] = v * square;
        u = UP * u;
        sfpi::dst_reg[out * 32] = (ds * u) * bracket;"""


def _literal(v):
    return f"{float(v).hex()}f"


def _vector_function(name, slots, before, body, init, **constants):
    """A vector function over one face: `before` runs once, `body` once per vector. Runs as c.run(fn, a, b, c, out=...), as many inputs as `slots`."""
    from kohakutt.dsl.metal import sfpu

    for key, value in constants.items():
        before, body = (re.sub(rf"\b{key}\b", str(value), text) for text in (before, body))
    code = f"""#ifdef TRISC_MATH
inline void {name}(uint32_t a, uint32_t b, uint32_t out{", uint32_t c" if slots > 2 else ""}) {{{before}
    for (int rows = 0; rows < 8; rows++) {{{body}
        sfpi::dst_reg++;
    }}
}}
#endif"""
    return sfpu.GeneratedFn(name, code, slots, init, ["sfpi.h", *(f"ckernel_sfpu_{n}.h" for n in ("conversions", "tanh", "exp", "recip"))], True)


def _tanh_over(name, value):
    """tanh(slot / value)."""
    value = struct.unpack("f", struct.pack("f", value))[0]  # the stock path stores the divisor in fp32
    half, exponent = math.frexp(value)
    if half == 0.5:  # a power of two: the product with 1/value is exact and a division is not needed
        load = f"\n        const sfpi::vFloat x = sfpi::vFloat(sfpi::dst_reg[a * 32]) * {_literal(1 / value)};"
        return _vector_function(name, 1, "\n    const sfpi::vFloat c3 = 4.166680202e-2f;", load + _TANH, "tanh", TANH_C3="c3")
    exponent -= 1
    return _vector_function(name, 1, _RECIPROCAL, _DIVIDE + _TANH, "tanh", TANH_C3="4.166680202e-2f", MANTISSA=_literal(2 * half), EXPONENT=exponent,
                            LOWEST=max(1, 1 + exponent), HIGHEST=min(255, 255 + exponent), INVERSE=_literal(1 / value))


def _functions(up, gate):
    """The vector functions of both kernels. Every product and sum rounds as the stock step does."""
    scales = {"UP": _literal(up), "GATE": _literal(gate)}
    return {
        "tanh_h": _tanh_over("situ_tanh_h", up),
        "tanh_g": _tanh_over("situ_tanh_g", gate),
        "forward": _vector_function("situ_forward", 3, _SIGMOID_CONSTANTS, _SIGMOID + _PRODUCT, "silu", **scales),
        "sigmoid": _vector_function("situ_sigmoid", 1, _SIGMOID_CONSTANTS, _SIGMOID + "\n        sfpi::dst_reg[out * 32] = z;", "silu"),
        "gradients": _vector_function("situ_gradients", 3, "\n    const sfpi::vFloat one = 1.0f;", _GRADIENTS, "mul", **scales),
    }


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
                        c.init("tanh")
                        c.run(f["tanh_h"], 0, out=0)
                        c.run(f["tanh_g"], 1, out=2)
                        c.init("silu")
                        c.run(f["forward"], 1, 0, 2, out=0)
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
    """One pair of output tiles per step: d, h and g in slots 0 to 2, tanh g in slot 3. dh and dg go to the two halves of one tensor, like the input."""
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
                        c.init("tanh")
                        c.run(f["tanh_h"], 1, out=1)
                        c.run(f["tanh_g"], 2, out=3)
                        c.init("silu")
                        c.run(f["sigmoid"], 2, out=2)
                        c.init("mul")
                        c.run(f["gradients"], 0, 1, 3, out=2)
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
