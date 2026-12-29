// The vector functions of norm_rotate and the two steps that its forward and its backward share. For norm_rotate_compute.cpp and norm_rotate_bwd_compute.cpp.
// Every function works on the 32-row tiles in the fp32 registers ("slots" of 32 vectors each) and rounds exactly like the stock steps, so do not reorder a sum or join two operations.
// The loops over whole steps in the two kernels are not unrolled on purpose: that copies the setup code to every step (18 instead of 9 KB for the unpacker) and makes the backward 7% slower.
// Define: NORM_EPS (fp32 literal).
#pragma once
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "ckernel.h"
#include "ckernel_ops.h"
#include "llk_math_eltwise_binary_sfpu_params.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_sqrt.h"

namespace norm_rotate {
    constexpr float inverse_width = 0x1p-7f;  // 1 / 128, the width of a head
    // The three constant registers as _calculate_sqrt_body_<false, true, false> in TT-Metalium's ckernel_sfpu_sqrt.h expects them (its sqrt_init, v0.81.1).
    // They belong to that very function: compare them when TT-Metalium changes. Nothing else in this kernel writes these registers.
    inline void set_constants() {
        sfpi::vConstIntPrgm0 = 0x5f1110a0;
        sfpi::vConstFloatPrgm1 = 2.2825186f;
        sfpi::vConstFloatPrgm2 = 2.2533049f;
    }
    constexpr uint32_t group(uint32_t r) { return (r >> 2) * 16 + (r & 3) * 2; }   // 4 rows
    constexpr uint32_t column(uint32_t c) { return (c & 1) + (c >> 1) * 8; }        // the even or odd columns of a face
    sfpi_inline sfpi::vFloat to_bf16(sfpi::vFloat v) { return sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest); }
    sfpi_inline sfpi::vFloat fused(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) { return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), 0); }
    // a + b where a is a product that has to be rounded first
    sfpi_inline sfpi::vFloat plus(sfpi::vFloat a, sfpi::vFloat b) { return fused(sfpi::vFloat(1.0f), a, b); }
    // The 32 lanes of v hold one value per column (as after a transpose of the first row). Writes that row to `rows` groups of 4 equal rows.
    sfpi_inline void spread(sfpi::vFloat v, uint32_t at, uint32_t rows) {
        sfpi::vFloat a = v, b = v, c = v, d = v, e = v, f = v, g = v, h = v;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
#pragma GCC unroll 8
        for (uint32_t r = 0; r < rows; r++) {
            sfpi::dst_reg[at + group(r) + column(0)] = a;
            sfpi::dst_reg[at + group(r) + column(1)] = b;
            sfpi::dst_reg[at + group(r) + column(2)] = c;
            sfpi::dst_reg[at + group(r) + column(3)] = d;
        }
    }
    template <uint32_t T, uint32_t I, uint32_t J>
    inline void squares() {
        constexpr uint32_t at = T * 64 + I * 32 + J * 4;
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, at);
        TTI_SFPLOAD(p_sfpu::LREG1, 0, ADDR_MOD_7, at + 2);
        TTI_SFPLOAD(p_sfpu::LREG2, 0, ADDR_MOD_7, at + 16);
        TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, at + 18);
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG6, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::LREG6, p_sfpu::LREG6, 0);
        TTI_SFPNOP;
    }
    template <uint32_t T>
    inline void squares_of_tile() {
        squares<T, 0, 0>(); squares<T, 0, 1>(); squares<T, 0, 2>(); squares<T, 0, 3>();
        squares<T, 1, 0>(); squares<T, 1, 1>(); squares<T, 1, 2>(); squares<T, 1, 3>();
    }

    // Slots 0 to 3: the transposed tiles of a head. Leaves the sum of squares per row in the first vector of slot 0
    inline void sum(uint32_t, uint32_t, uint32_t) {
        TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        squares_of_tile<0>();
        squares_of_tile<1>();
        squares_of_tile<2>();
        squares_of_tile<3>();
        TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG5, 0, ADDR_MOD_7, 0);
        TTI_SFPNOP;
    }
    // Slot 0: every row becomes r of the 32 rows. Unpacked transposed, every column is r of its row
    inline void root(uint32_t, uint32_t, uint32_t) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        v = v * sfpi::vFloat(inverse_width);
        v = plus(v, sfpi::vFloat(NORM_EPS));
        v = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(v);
        spread(v, 0, 8);
    }
    // Slots 0 and 1: the weight tiles of the two halves (first row). Slot 2: both, 4 equal rows each
    inline void weight(uint32_t, uint32_t, uint32_t) {
        for (uint32_t t = 0; t < 2; t++) {
            sfpi::vFloat a = sfpi::dst_reg[t * 32 + column(0)], b = sfpi::dst_reg[t * 32 + column(1)];
            sfpi::vFloat c = sfpi::dst_reg[t * 32 + column(2)], d = sfpi::dst_reg[t * 32 + column(3)];
            sfpi::vFloat e = a, f = b, g = c, h = d;
            sfpi::subvec_transp(a, b, c, d, e, f, g, h);  // a: the 32 columns of the first row
            spread(a, 64 + group(t), 1);
        }
    }
    // Slots 0 and 1: x of the two halves, 2: r, 3: weight. x -> bf16(x * r * w)
    inline void scale(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; g++) {
            const sfpi::vFloat r = sfpi::dst_reg[64 + group(g)];
#pragma GCC unroll 4
            for (uint32_t c = 0; c < 4; c++) {
#pragma GCC unroll 2
                for (uint32_t t = 0; t < 2; t++) {
                    sfpi::vFloat v = sfpi::dst_reg[t * 32 + group(g) + column(c)];
                    v = v * r;
                    v = v * sfpi::dst_reg[96 + group(t) + column(c)];
                    sfpi::dst_reg[t * 32 + group(g) + column(c)] = to_bf16(v);
                }
            }
        }
    }
    // Slots 0 and 1: the two halves, 2: cos, 3: sin. (a, b) -> (a cos - b sin, b cos + a sin), or with -sin in the backward and then rounded to bf16
    template <bool BACK>
    inline void turn(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; i++) {
            const sfpi::vFloat a = sfpi::dst_reg[i], b = sfpi::dst_reg[32 + i];
            const sfpi::vFloat c = sfpi::dst_reg[64 + i], s = sfpi::dst_reg[96 + i];
            sfpi::vFloat ac = a * c, bs = b * s, bc = b * c, as = a * s;
            if constexpr (BACK) {
                sfpi::dst_reg[i] = to_bf16(plus(ac, bs));
                sfpi::dst_reg[32 + i] = to_bf16(plus(bc, -as));
            } else {
                sfpi::dst_reg[i] = plus(ac, -bs);
                sfpi::dst_reg[32 + i] = plus(bc, as);
            }
        }
    }
    // Slots 0 and 1: the gradient of the norm, 2: r, 3: weight. d -> d * w * r
    inline void gradient(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; g++) {
            const sfpi::vFloat r = sfpi::dst_reg[64 + group(g)];
#pragma GCC unroll 4
            for (uint32_t c = 0; c < 4; c++) {
#pragma GCC unroll 2
                for (uint32_t t = 0; t < 2; t++) {
                    sfpi::vFloat v = sfpi::dst_reg[t * 32 + group(g) + column(c)];
                    v = v * sfpi::dst_reg[96 + group(t) + column(c)];
                    sfpi::dst_reg[t * 32 + group(g) + column(c)] = v * r;
                }
            }
        }
    }
    // Slot 3 = 0
    inline void zero(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; i++) {
            sfpi::dst_reg[96 + i] = 0.0f;
        }
    }
    // Slot 0: d * w * r, 1: x, 2: r, 3: running sum. sum += slot 0 * (x * r)
    inline void dot(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; g++) {
            const sfpi::vFloat r = sfpi::dst_reg[64 + group(g)];
#pragma GCC unroll 4
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t at = group(g) + column(c);
                sfpi::vFloat v = sfpi::dst_reg[32 + at];
                v = v * r;
                sfpi::dst_reg[96 + at] = fused(sfpi::dst_reg[at], v, sfpi::dst_reg[96 + at]);
            }
        }
    }
    // Slot 3: the sums per column -> their row sum / 128, next to r in slot 2
    inline void row_sum(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; g++) {
            sfpi::vFloat a = sfpi::dst_reg[96 + group(g) + column(2)];
            a = a + sfpi::dst_reg[96 + group(g) + column(3)];
            a = sfpi::vFloat(sfpi::dst_reg[96 + group(g) + column(1)]) + a;
            a = sfpi::vFloat(sfpi::dst_reg[96 + group(g) + column(0)]) + a;
            sfpi::vFloat t = sfpi::subvec_shflror1(a);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            a = a + t;
            t = sfpi::subvec_shflror1(a);
            t = sfpi::subvec_shflror1(t);
            a = a + t;
            t = sfpi::subvec_shflror1(a);
            a = a + t;
            sfpi::dst_reg[64 + group(g) + column(1)] = a * sfpi::vFloat(inverse_width);
        }
    }
    // Slot 0: d * w * r, 1: x, 2: r and the row sums. slot 0 - (x * r) * sum
    inline void last(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; g++) {
            const sfpi::vFloat r = sfpi::dst_reg[64 + group(g)], b = sfpi::dst_reg[64 + group(g) + column(1)];
#pragma GCC unroll 4
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t at = group(g) + column(c);
                sfpi::vFloat v = sfpi::dst_reg[32 + at];
                v = v * r;
                v = v * b;
                sfpi::dst_reg[at] = plus(-v, sfpi::dst_reg[at]);
            }
        }
    }
}  // namespace norm_rotate
#endif

// Runs a function of this file once on the slots
#define RUN(...) MATH((_llk_math_eltwise_binary_sfpu_params_(norm_rotate::__VA_ARGS__, 0, 1, 0, VectorMode::None)))

namespace norm_rotate {
    constexpr uint32_t cb_x = 0, cb_d = 1, cb_cos = 2, cb_sin = 3, cb_weight = 4, cb_root = 5, cb_weight2 = 6, cb_grad = 7, cb_sum = 8, cb_out = 16;

    // Unpacks from this buffer from now on, tile by tile as it is, or transposed
    ALWI void from(uint32_t cb) {
        reconfig_data_format_srca(cb);
        copy_init(cb);
    }
    ALWI void from_transposed(uint32_t cb) {
        reconfig_data_format_srca(cb);
        transpose_init(cb);
    }

    // Start-up and the weight: its 4 tiles become 2 (tile k holds the columns of tiles k and k + 2) that `scale` and `gradient` can use for every row
    ALWI void start() {
        compute_kernel_hw_startup(cb_x, cb_out);
        MATH((_llk_math_eltwise_binary_sfpu_init_<SfpuType::unused>()));
        MATH((set_constants()));
        cb_wait_front(cb_weight, 4);
        cb_reserve_back(cb_weight2, 2);
        for (uint32_t k = 0; k < 2; ++k) {
            tile_regs_acquire();
            from(cb_weight);
            copy_tile(cb_weight, k, 0);
            copy_tile(cb_weight, k + 2, 1);
            RUN(weight);
            pack_reconfig_data_format(cb_weight2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(2, cb_weight2, k);
            tile_regs_release();
        }
        cb_push_back(cb_weight2, 2);
        cb_pop_front(cb_weight, 4);
        cb_wait_front(cb_weight2, 2);
    }

    // r = 1 / sqrt(mean(x^2) + eps) of the 32 rows of the head in cb_x, as columns of one tile in cb_root
    ALWI void find_root() {
        tile_regs_acquire();
        from_transposed(cb_x);
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) transpose_tile(cb_x, j, j);
        RUN(sum);
        RUN(root);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_root, 1);
        pack_reconfig_data_format(cb_root);
        pack_tile(0, cb_root);
        tile_regs_release();
        cb_push_back(cb_root, 1);
        cb_wait_front(cb_root, 1);
    }
}  // namespace norm_rotate
