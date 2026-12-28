// Vector code of the ring attention backward. One call works on whole tiles of the register section: 0 = scores, 1 = g v^T, 2 = row statistics, 3 = mask.
// A tile is 8 groups of 4 rows with 4 vectors each (even and odd columns of the left and right half). A statistics tile keeps, per group, the maximum, the sum of e and the sum of e T
// in the first three vectors. While they are collected every lane has its own maximum and sums; stats_close joins the 8 lanes of a row and leaves the maximum, 1 / sum(e) and m.
// Maxima are those of q k^T without the scale.
#pragma once
#ifdef TRISC_MATH
#include "ckernel_sfpu_binary.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {
    namespace attention {
        constexpr float kScale = __builtin_bit_cast(float, uint32_t(SCALE_BITS)), kLog = kScale * 1.4426950408889634f;  // e^(scale s) = 2^(kLog s)
        constexpr float kLowest = -1e15f;  // the maximum before any key was seen: below every score, far above the mask value -1e30, so a hidden key never becomes the maximum
        constexpr uint32_t MAX = 0, SUM = 1, DOT = 2;
        constexpr uint32_t at(uint32_t tile, uint32_t vector) { return tile * 32 + (vector & 1) + (vector >> 1) * 8; }  // in the current group

        // Calls f for the 8 groups of a tile. Not unrolled: the program memory of a core has no room for 8 copies.
        template <typename F>
        sfpi_inline void every_group(F f) {
            for (uint32_t r = 0; r < 12; ++r) {
                if ((r & 4) == 0) {  // 4 to 7 are the right half of the groups before
                    f();
                }
                sfpi::dst_reg += 2;
            }
        }

        // 2^f for 0 <= f < 1 as 1 + f (a + f (b + f c)), relative error 1.0e-4. a + b + c = 1, and power(639) is exactly 1: the sums are multiplied by it at every key tile.
        inline void power_init() {
            sfpi::vConstFloatPrgm0 = 0.69542437f;
            sfpi::vConstFloatPrgm1 = 0.22630768f;
            sfpi::vConstFloatPrgm2 = 0.07826797f;
        }
        // 2^(u - 639) for u < 640, and 0 from 2^-127 down. In [512, 1024) the mantissa of u is a fixed point number with 14 places after the point: above them is the exponent of the result.
        sfpi_inline sfpi::vFloat power(sfpi::vFloat u) {
            u = sfpi::max(u, sfpi::vFloat(512.0f));
            sfpi::vInt bits = sfpi::as<sfpi::vInt>(u);
            sfpi::vFloat f = sfpi::setexp(sfpi::as<sfpi::vFloat>(sfpi::shft(bits, 9, sfpi::ShiftMode::Logical)), 127) - 1.0f;
            sfpi::vFloat y = sfpi::vConstFloatPrgm2 * f + sfpi::vConstFloatPrgm1;
            y = y * f + sfpi::vConstFloatPrgm0;
            y = y * f + 1.0f;
            return sfpi::setexp(y, sfpi::shft(bits, -14, sfpi::ShiftMode::Logical));
        }

        template <bool LARGEST>
        sfpi_inline sfpi::vFloat join(sfpi::vFloat a, sfpi::vFloat b) {
            if constexpr (LARGEST) {
                return sfpi::max(a, b);
            } else {
                return a + b;
            }
        }
        sfpi_inline sfpi::vFloat rotate(sfpi::vFloat v) { return sfpi::vFloat(sfpi::subvec_shflror1(v)); }
        // Every lane gets the sum (maximum) of the 8 lanes of its row.
        template <bool LARGEST>
        sfpi_inline sfpi::vFloat over_row(sfpi::vFloat v) {
            sfpi::vFloat t = rotate(v);
            v = join<LARGEST>(v, t);
            t = rotate(rotate(v));
            v = join<LARGEST>(v, t);
            t = rotate(rotate(rotate(rotate(v))));
            return join<LARGEST>(v, t);
        }
        sfpi_inline void scale_sums(uint32_t tile, sfpi::vFloat f) {
            sfpi::vFloat z = sfpi::dst_reg[at(tile, SUM)];
            sfpi::dst_reg[at(tile, SUM)] = z * f;
            sfpi::vFloat n = sfpi::dst_reg[at(tile, DOT)];
            sfpi::dst_reg[at(tile, DOT)] = n * f;
        }
        // Moves the sums of one statistics group to a new maximum, `by` below it: they are relative to the maximum they were made with.
        sfpi_inline void shift(uint32_t tile, sfpi::vFloat by) { scale_sums(tile, power(by * kLog + 639.0f)); }
    }  // namespace attention

    // 0 = x -> 0 = x rounded to bf16, 1 = x - that
    template <int ITERATIONS>
    inline void halves(const uint32_t, const uint32_t, const uint32_t) {  // the only one that is called once per face
        for (int i = 0; i < ITERATIONS; ++i) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat hi = float32_to_bf16_rne(x);
            sfpi::dst_reg[0] = hi;
            sfpi::dst_reg[32] = x - hi;
            sfpi::dst_reg++;
        }
    }

    template <int>
    inline void stats_begin(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        every_group([] {
            sfpi::dst_reg[at(2, MAX)] = sfpi::vFloat(kLowest);
            sfpi::dst_reg[at(2, SUM)] = sfpi::vFloat(0.0f);
            sfpi::dst_reg[at(2, DOT)] = sfpi::vFloat(0.0f);
        });
    }

    // Adds one score tile to the statistics and leaves 0 and 1 as zeros for the next one.
    template <bool MASKED>
    inline void stats_add(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        every_group([] {
            sfpi::vFloat top = sfpi::dst_reg[at(2, MAX)];
#pragma GCC unroll 4
            for (uint32_t c = 0; c < 4; ++c) {
                sfpi::vFloat v = sfpi::dst_reg[at(0, c)];
                if constexpr (MASKED) {
                    sfpi::vFloat m = sfpi::dst_reg[at(3, c)];
                    v = v + m;
                    sfpi::dst_reg[at(0, c)] = v;
                }
                top = sfpi::max(top, v);
            }
            sfpi::vFloat before = sfpi::dst_reg[at(2, MAX)];
            sfpi::dst_reg[at(2, MAX)] = top;
            shift(2, before - top);
            top = sfpi::dst_reg[at(2, MAX)];
            // First the difference, then the scale: scaled scores of 12,000 are only good to 0.001, and that is an error of 0.1 % in e.
            sfpi::vFloat scale = kLog, z = sfpi::dst_reg[at(2, SUM)], n = sfpi::dst_reg[at(2, DOT)];
#pragma GCC unroll 4
            for (uint32_t c = 0; c < 4; ++c) {
                sfpi::vFloat v = sfpi::dst_reg[at(0, c)];
                sfpi::vFloat e = power((v - top) * scale + 639.0f);
                z = z + e;
                sfpi::vFloat t = sfpi::dst_reg[at(1, c)];
                n = e * t + n;
                sfpi::dst_reg[at(0, c)] = sfpi::vFloat(0.0f);
                sfpi::dst_reg[at(1, c)] = sfpi::vFloat(0.0f);
            }
            sfpi::dst_reg[at(2, SUM)] = z;
            sfpi::dst_reg[at(2, DOT)] = n;
        });
    }

    // Statistics 0 and 1 -> 0
    template <int>
    inline void stats_merge(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        every_group([] {
            sfpi::vFloat a = sfpi::dst_reg[at(0, MAX)], b = sfpi::dst_reg[at(1, MAX)];
            sfpi::vFloat top = join<true>(a, b);
            sfpi::dst_reg[at(0, MAX)] = top;
            shift(0, a - top);
            b = sfpi::dst_reg[at(1, MAX)];
            top = sfpi::dst_reg[at(0, MAX)];
            shift(1, b - top);
#pragma GCC unroll 2
            for (uint32_t i = SUM; i <= DOT; ++i) {
                sfpi::vFloat x = sfpi::dst_reg[at(0, i)], y = sfpi::dst_reg[at(1, i)];
                sfpi::dst_reg[at(0, i)] = x + y;
            }
        });
    }

    // Needs sfpu_reciprocal_init.
    template <int>
    inline void stats_close(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        every_group([] {
            sfpi::vFloat own = sfpi::dst_reg[at(0, MAX)];
            sfpi::vFloat top = over_row<true>(own);
            own = sfpi::dst_reg[at(0, MAX)];
            sfpi::dst_reg[at(0, MAX)] = top;
            scale_sums(0, _sfpu_exp_fp32_accurate_((own - top) * kScale));  // the reciprocal needs a constant register of power()
            sfpi::vFloat z = sfpi::dst_reg[at(0, SUM)];
            z = over_row<false>(z);
            v_if(z == 0.0f) { z = 1.0f; }  // no open key in this row: P and all its gradients are 0
            v_endif;
            z = sfpu_reciprocal<false>(z);
            sfpi::dst_reg[at(0, SUM)] = z;
            sfpi::vFloat n = sfpi::dst_reg[at(0, DOT)];
            n = over_row<false>(n);
            z = sfpi::dst_reg[at(0, SUM)];
            sfpi::dst_reg[at(0, DOT)] = n * z;
        });
    }

    // 0 = scores, 1 = T, 2 = closed statistics -> 0 = P rounded to bf16, 1 = P (T - m), 2 = the rest of P, rounded to bf16
    template <bool MASKED>
    inline void weights_of(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        every_group([] {
            sfpi::vFloat top = sfpi::dst_reg[at(2, MAX)];
            sfpi::vFloat scale = kLog, z = sfpi::dst_reg[at(2, SUM)], m = sfpi::dst_reg[at(2, DOT)];
#pragma GCC unroll 4
            for (uint32_t c = 0; c < 4; ++c) {
                sfpi::vFloat v = sfpi::dst_reg[at(0, c)];
                if constexpr (MASKED) {
                    sfpi::vFloat hide = sfpi::dst_reg[at(3, c)];
                    v = v + hide;
                }
                sfpi::vFloat e = power((v - top) * scale + 639.0f) * z;
                sfpi::vFloat t = sfpi::dst_reg[at(1, c)];
                sfpi::dst_reg[at(1, c)] = (t - m) * e;
                sfpi::vFloat hi = float32_to_bf16_rne(e);
                sfpi::dst_reg[at(0, c)] = hi;
                e = e - hi;
                sfpi::dst_reg[at(2, c)] = float32_to_bf16_rne(e);
            }
        });
    }

    // The scale of D, on the finished gradients: tiles 0 to TILES - 1
    template <int TILES>
    inline void scale_tiles(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        sfpi::vFloat scale = kScale;
        for (uint32_t t = 0; t < TILES; ++t) {
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 32; ++i) {
                sfpi::dst_reg[0] = sfpi::dst_reg[0] * scale;
                sfpi::dst_reg++;
            }
        }
    }

    // The first 7 significant bits of x, the most that HiFi2 takes from the first factor.
    sfpi_inline sfpi::vFloat part_of(sfpi::vFloat x) { return sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x) & 0xfffe0000); }
    // ONE_LAP. Tile 2, first vector: running sum of tile 0 (g) x tile 1 (output of the forward) over the row, every lane on its own. The sum is m, and D = P (T - m) only cancels as it should if m is
    // made from the same digits of g as T = g v^T: up to HiFi2 those are 7.
    template <bool FIRST>
    inline void add_products(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        every_group([] {
            sfpi::vFloat sum = 0.0f;
            if constexpr (!FIRST) {
                sum = sfpi::dst_reg[at(2, 0)];
            }
#pragma GCC unroll 4
            for (uint32_t c = 0; c < 4; ++c) {
                sfpi::vFloat x = sfpi::dst_reg[at(0, c)], y = sfpi::dst_reg[at(1, c)];
                if constexpr (MATH_FIDELITY <= ckernel::MathFidelity::HiFi2) {
                    x = part_of(x);
                }
                sum = x * y + sum;
            }
            sfpi::dst_reg[at(2, 0)] = sum;
        });
    }
    // 2 = sums of add_products, 3 = lse -> 0 and 1 = extra tiles of q, 2 = first extra tile of g (the second is not used). With them the matrix product gives s - lse / scale and T - m.
    template <int>
    inline void extra_tiles(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        every_group([] {
            sfpi::vFloat x = -over_row<false>(sfpi::dst_reg[at(2, 0)]);
            sfpi::vFloat part = part_of(x);
            sfpi::dst_reg[at(2, 0)] = part;
            sfpi::dst_reg[at(2, 2)] = x - part;
            x = sfpi::dst_reg[at(3, 0)] * (-1.0f / kScale);
            part = part_of(x);
            sfpi::dst_reg[at(0, 0)] = part;
            x = x - part;
            part = part_of(x);
            sfpi::dst_reg[at(0, 2)] = part;
            sfpi::dst_reg[at(1, 0)] = x - part;
            sfpi::dst_reg[at(1, 2)] = sfpi::vFloat(-1e30f);
            for (uint32_t t = 0; t < 3; ++t) {
                sfpi::dst_reg[at(t, 1)] = sfpi::vFloat(0.0f);
                sfpi::dst_reg[at(t, 3)] = sfpi::vFloat(0.0f);
            }
        });
    }
    // For ROWS row tiles: r = scale-free score - lse / scale, 2 + r = T - m -> r = P, 2 + r = P (T - m)
    template <int ROWS>
    inline void weights_at_once(const uint32_t, const uint32_t, const uint32_t) {
        using namespace attention;
        for (uint32_t t = 0; t < ROWS; ++t) {
            sfpi::vFloat log = kLog;
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 32; ++i) {
                sfpi::vFloat s = sfpi::dst_reg[0];
                sfpi::vFloat e = power(s * log + 639.0f);
                sfpi::dst_reg[0] = e;
                sfpi::dst_reg[64] = sfpi::dst_reg[64] * e;
                sfpi::dst_reg++;
            }
        }
    }
}  // namespace ckernel::sfpu
#endif
