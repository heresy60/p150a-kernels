// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0
//
// The lines above are those of TT-Metalium's ckernel_sfpu_tanh.h, ckernel_sfpu_exp.h, ckernel_sfpu_recip.h and ckernel_sfpu_binary.h (Blackhole). The vector functions of this file
// are adapted from them and were modified. The rest of the file is this project's, see LICENSE and NOTICE.
//
// The exponential inside the sigmoid follows _sfpu_exp_fp32_accurate_ of ckernel_sfpu_exp.h, which carries this notice:
//
// The _sfpu_exp_fp32_accurate_ code is derived from code by Norbert Juffa.
//
// Copyright (c) 2015-2021, Norbert Juffa
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// The vector functions of SiTU, y = (B tanh(g/B) sigmoid(g)) * (A tanh(h/A)) with A = UP and B = GATE, and of its derivative. Each runs over one face of the registers (8 vectors).
// Their time decides that of the kernel, so constants are loaded once per face instead of once per vector and steps that follow each other share one loop. Every step still rounds exactly as the stock step does.
// Two details decide the bits. h / A has to follow the division of the stock operation (a reciprocal with corrections): a product with 1/A, or a correctly rounded quotient, changes the last fp32 digit of some
// elements and a few bf16 results with it. Only a power of two may be a product. And tanh and sigmoid need different constant registers, so they are separate functions, each after its own init.
// Defines: UP, GATE (fp32 literals).
#pragma once
#ifdef TRISC_MATH
#include <limits>

#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_tanh.h"
#include "sfpi.h"

namespace situ {
    struct Up {
        static constexpr float value = UP;
    };
    struct Gate {
        static constexpr float value = GATE;
    };

    // v = mantissa * 2^exponent with a mantissa from 1 to 2
    struct Parts {
        float mantissa;
        int exponent;
    };
    constexpr Parts parts(float v) {
        int e = 0;
        for (; v >= 2.0f; ++e) v *= 0.5f;
        for (; v < 1.0f; --e) v *= 2.0f;
        return {v, e};
    }

    // tanh(x), the steps of _sfpu_tanh_fp32_accurate_ (ckernel_sfpu_tanh.h). tanh_tile_init sets the three constant registers. c3 is a coefficient, in a register (vFloat) if one is free, else a literal
    constexpr float tanh_c3 = 4.166680202e-2f;
    template <typename C>
    sfpi_inline sfpi::vFloat tanh_of(const sfpi::vFloat x, const C c3) {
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
        r = r * f + c3;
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
        return sfpi::copysgn(y, x);
    }

    // Slot out = tanh(slot a / Divisor)
    template <typename Divisor>
    inline void tanh_over(uint32_t a, uint32_t, uint32_t out) {
        constexpr Parts d = parts(Divisor::value);
        constexpr float inverse = 1.0 / static_cast<double>(Divisor::value);
        if constexpr (d.mantissa == 1.0f) {  // a power of two: the product with the inverse is exact
            const sfpi::vFloat c3 = tanh_c3;
            for (int rows = 0; rows < 8; rows++) {
                const sfpi::vFloat x = sfpi::vFloat(sfpi::dst_reg[a * 32]) * inverse;
                sfpi::dst_reg[out * 32] = tanh_of(x, c3);
                sfpi::dst_reg++;
            }
        } else {  // the steps of calculate_sfpu_binary_div (ckernel_sfpu_binary.h). The divisor is constant, so its reciprocal is found once
            constexpr int lowest = d.exponent > 0 ? 1 + d.exponent : 1, highest = d.exponent < 0 ? 255 + d.exponent : 255;
            sfpi::vFloat seed = sfpi::approx_recip(sfpi::vFloat(d.mantissa));
            sfpi::vFloat miss = sfpi::vFloat(d.mantissa) * seed - 2.0f;
            const sfpi::vFloat rec = seed * -miss - 0.0f;
            for (int rows = 0; rows < 8; rows++) {
                const sfpi::vFloat v = sfpi::dst_reg[a * 32];
                sfpi::vInt ea = sfpi::exexp(v, sfpi::ExponentMode::Biased);
                sfpi::vFloat x;
                {
                    sfpi::vFloat ma = sfpi::setexp(v, 127);
                    sfpi::vFloat q = ma * rec;
                    sfpi::vFloat residual = ma - q * d.mantissa;
                    q = q + residual * rec;
                    x = q * sfpi::setexp(sfpi::vFloat(1.0f), ea - d.exponent);
                }
                // zero, inf, nan and quotients outside the normal range: tanh gives 0, 1 or nan for them, a plain product is enough
                v_if(!(ea >= lowest && ea < highest)) { x = v * inverse + 0.0f; }
                v_endif;
                sfpi::dst_reg[out * 32] = tanh_of(x, tanh_c3);
                sfpi::dst_reg++;
            }
        }
    }

    // sigmoid(g) = 1 / (1 + exp(-g)), the steps of _sfpu_exp_fp32_accurate_ (ckernel_sfpu_exp.h) and sfpu_reciprocal_iter<2>. silu_tile_init sets Prgm0, sigmoid_constants the others
    sfpi_inline void sigmoid_constants() {
        sfpi::vConstFloatPrgm1 = -6.93145752e-1f;
        sfpi::vConstFloatPrgm2 = -1.42860677e-6f;
    }
    sfpi_inline sfpi::vFloat sigmoid_of(const sfpi::vFloat g, const sfpi::vFloat k0, const sfpi::vFloat k1, const sfpi::vFloat k2) {
        sfpi::vFloat z;
        {
            sfpi::vFloat n = -g;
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
        return ckernel::sfpu::sfpu_reciprocal_iter<2>(1.0f + z);
    }

    // Slot out = sigmoid(slot a)
    inline void sigmoid(uint32_t a, uint32_t, uint32_t out) {
        sigmoid_constants();
        const sfpi::vFloat k0 = 1.442695f, k1 = 8.37312452e-3f, k2 = 4.16695364e-2f;
        for (int rows = 0; rows < 8; rows++) {
            sfpi::dst_reg[out * 32] = sigmoid_of(sfpi::dst_reg[a * 32], k0, k1, k2);
            sfpi::dst_reg++;
        }
    }

    // Slot out = ((B tanh g) sigmoid(g)) (A tanh h). Slots: a = g, b = tanh h, c = tanh g
    inline void forward(uint32_t a, uint32_t b, uint32_t out, uint32_t c) {
        sigmoid_constants();
        const sfpi::vFloat k0 = 1.442695f, k1 = 8.37312452e-3f, k2 = 4.16695364e-2f;
        for (int rows = 0; rows < 8; rows++) {
            sfpi::vFloat z = sigmoid_of(sfpi::dst_reg[a * 32], k0, k1, k2);
            z = (Gate::value * sfpi::vFloat(sfpi::dst_reg[c * 32])) * z;
            z = z * (Up::value * sfpi::vFloat(sfpi::dst_reg[b * 32]));
            sfpi::dst_reg[out * 32] = z;
            sfpi::dst_reg++;
        }
    }

    // dg = ((d s) (A tanh h)) ((1 - tanh^2 g) + (B tanh g) (1 - s)), dh = ((d s) (B tanh g)) (1 - tanh^2 h), s = sigmoid(g)
    // Slots: a = d and then dh, b = tanh h, c = tanh g, out = s and then dg. The builtin rounds a sum on its own, as the stock step does.
    inline void gradients(uint32_t a, uint32_t b, uint32_t out, uint32_t c) {
        const sfpi::vFloat one = 1.0f;
        for (int rows = 0; rows < 8; rows++) {
            const sfpi::vFloat s = sfpi::dst_reg[out * 32];
            const sfpi::vFloat ds = sfpi::vFloat(sfpi::dst_reg[a * 32]) * s;
            sfpi::vFloat v = sfpi::dst_reg[c * 32];
            sfpi::vFloat square = v * v;
            sfpi::vFloat bracket = __builtin_rvtt_sfpmad(one.get(), one.get(), (-square).get(), 0);
            v = Gate::value * v;
            sfpi::vFloat right = v * (one - s);
            bracket = __builtin_rvtt_sfpmad(one.get(), bracket.get(), right.get(), 0);
            v = ds * v;
            sfpi::vFloat u = sfpi::dst_reg[b * 32];
            square = u * u;
            square = __builtin_rvtt_sfpmad(one.get(), one.get(), (-square).get(), 0);
            sfpi::dst_reg[a * 32] = v * square;
            u = Up::value * u;
            sfpi::dst_reg[out * 32] = (ds * u) * bracket;
            sfpi::dst_reg++;
        }
    }
}  // namespace situ
#endif
