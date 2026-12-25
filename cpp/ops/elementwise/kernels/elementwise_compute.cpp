// Formulas on tensors of one shape. PATTERN 0 silu_bwd, 1 swiglu, 2 swiglu_bwd, 3 gate, 4 gate_bwd.  WAY 0 calls the device functions of the stock operations in the same order. WAY 1 puts those formulas into one SFPU function.
// DST is 16 bits wide, so both ways round to bf16 at every step. Stock order (Kohaku-TT tt_silu_backward): g * (s * (x * (s * -1 + 1) + 1)), s = sigmoid(x).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/tile_move_copy.h"

#if WAY > 0 && defined(TRISC_MATH)
namespace ckernel::sfpu {
    // Exactly the bf16 formula of mul_binary_tile: round to nearest even, +0 when either side is 0
    sfpi_inline sfpi::vFloat times(sfpi::vFloat a, sfpi::vFloat b) {
        sfpi::vFloat r = float32_to_bf16_rne(a * b);
        v_if(a == 0 || b == 0) { r = 0.0f; }
        v_endif;
        return r;
    }
    sfpi_inline sfpi::vFloat narrow(sfpi::vFloat a) {  // The last line of sigmoid_tile and silu_tile
        return sfpi::convert<sfpi::vFloat16b>(a, sfpi::RoundMode::Nearest);
    }
    // Same value as the FPU bf16 addition a + 1. When the FPU aligns the smaller number to the larger exponent it keeps only 3 extra low bits, and it rounds ties away from zero. Reducing the sum to bf16 works the same way.
    // Adding 12288 rounds to steps of 2^-10, and growing the value by 2^-12 first sends ties away from zero. Matches the card on all 65,280 finite bf16 values (2026-12-23)
    sfpi_inline sfpi::vFloat plus_one(sfpi::vFloat a) {
        sfpi::vFloat r = a * 1.000244140625f + 12288.0f;
        return narrow(r - 12287.0f);
    }
    constexpr uint32_t row = 32;  // rows of one tile as seen by sfpi

    // DST: at = G, at + 1 = x -> at = dx
    template <int ITERATIONS>
    inline void silu_bwd_rows(const uint32_t at, const uint32_t, const uint32_t) {
        for (int d = 0; d < ITERATIONS; ++d) {
            sfpi::vFloat x = sfpi::dst_reg[(at + 1) * row];
            sfpi::vFloat s = narrow(_sfpu_sigmoid_<false>(x));
            sfpi::vFloat r = times(s, plus_one(times(x, plus_one(-s))));
            sfpi::vFloat g = sfpi::dst_reg[at * row];
            sfpi::dst_reg[at * row] = times(g, r);
            sfpi::dst_reg++;
        }
    }
    // DST: at = u, at + 1 = v -> at = silu(u) * v
    template <int ITERATIONS>
    inline void swiglu_rows(const uint32_t at, const uint32_t, const uint32_t) {
        for (int d = 0; d < ITERATIONS; ++d) {
            sfpi::vFloat x = sfpi::dst_reg[at * row];
            sfpi::vFloat y = narrow(x * _sfpu_sigmoid_<false>(x));
            sfpi::vFloat v = sfpi::dst_reg[(at + 1) * row];
            sfpi::dst_reg[at * row] = times(y, v);
            sfpi::dst_reg++;
        }
    }
    // DST: at = G, at + 1 = u, at + 2 = v -> at = du, at + 1 = dv
    template <int ITERATIONS>
    inline void swiglu_bwd_rows(const uint32_t at, const uint32_t, const uint32_t) {
        for (int d = 0; d < ITERATIONS; ++d) {
            sfpi::vFloat x = sfpi::dst_reg[(at + 1) * row];
            sfpi::vFloat wide = _sfpu_sigmoid_<false>(x);
#if NEED & 1
            {
                sfpi::vFloat s = narrow(wide);
                sfpi::dst_reg[(at + 3) * row] = times(s, plus_one(times(x, plus_one(-s))));  // functions of u alone
            }
#endif
            sfpi::vFloat y = narrow(x * wide);
            sfpi::vFloat g = sfpi::dst_reg[at * row];
#if NEED & 2
            sfpi::dst_reg[(at + 1) * row] = times(g, y);
#endif
#if NEED & 1
            sfpi::vFloat v = sfpi::dst_reg[(at + 2) * row];
            sfpi::vFloat gv = times(g, v);
            sfpi::vFloat r = sfpi::dst_reg[(at + 3) * row];
            sfpi::dst_reg[at * row] = times(gv, r);
#endif
            sfpi::dst_reg++;
        }
    }
    // DST: at = y, at + 1 = z -> at = y * sigmoid(z)
    template <int ITERATIONS>
    inline void gate_rows(const uint32_t at, const uint32_t, const uint32_t) {
        for (int d = 0; d < ITERATIONS; ++d) {
            sfpi::vFloat z = sfpi::dst_reg[(at + 1) * row];
            sfpi::vFloat s = narrow(_sfpu_sigmoid_<false>(z));
            sfpi::vFloat y = sfpi::dst_reg[at * row];
            sfpi::dst_reg[at * row] = times(y, s);
            sfpi::dst_reg++;
        }
    }
    // DST: at = G, at + 1 = y, at + 2 = z -> at = dy = G * s, at + 1 = dz = (dy * y) * (1 - s)
    template <int ITERATIONS>
    inline void gate_bwd_rows(const uint32_t at, const uint32_t, const uint32_t) {
        for (int d = 0; d < ITERATIONS; ++d) {
            sfpi::vFloat z = sfpi::dst_reg[(at + 2) * row];
            sfpi::vFloat s = narrow(_sfpu_sigmoid_<false>(z));
            sfpi::vFloat g = sfpi::dst_reg[at * row];
            sfpi::vFloat gs = times(g, s);
            sfpi::dst_reg[at * row] = gs;
#if NEED & 2
            sfpi::vFloat y = sfpi::dst_reg[(at + 1) * row];
            sfpi::vFloat t = times(gs, y);
            sfpi::dst_reg[(at + 1) * row] = times(t, plus_one(-s));
#endif
            sfpi::dst_reg++;
        }
    }
}  // namespace ckernel::sfpu
#endif

namespace {
    constexpr uint32_t cb_one = 3, cb_out = 16;
    constexpr uint32_t dst = 8;  // tiles that fit in half of a 16-bit DST

    ALWI void load(uint32_t cb, uint32_t n, uint32_t at, uint32_t step) {
        copy_init(cb);
        for (uint32_t k = 0; k < n; ++k) {
            copy_tile(cb, k, at + k * step);
        }
    }
    ALWI void multiply(uint32_t a, uint32_t b, uint32_t out, uint32_t n, uint32_t step) {
        mul_binary_tile_init();
        for (uint32_t k = 0; k < n; ++k) {
            mul_binary_tile(a + k * step, b + k * step, out + k * step);
        }
    }
    // The DST value is SrcA and the tile of ones is SrcB, the same places as in the stock add_tiles(value, constant)
    ALWI void plus_one(uint32_t at, uint32_t n, uint32_t step) {
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_one);
        for (uint32_t k = 0; k < n; ++k) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_one, 0, at + k * step);
        }
    }
    ALWI void sigmoid(uint32_t cb, uint32_t at, uint32_t n, uint32_t step) {
        load(cb, n, at, step);
        sigmoid_tile_init<false>();
        for (uint32_t k = 0; k < n; ++k) {
            sigmoid_tile<VectorMode::RC, false>(at + k * step);
        }
    }
    // t = 1 - s
    ALWI void one_minus(uint32_t s, uint32_t t, uint32_t n, uint32_t step) {
        copy_dest_values_init();
        for (uint32_t k = 0; k < n; ++k) {
            copy_dest_values<DataFormat::Float16_b>(s + k * step, t + k * step);
        }
        negative_tile_init();
        for (uint32_t k = 0; k < n; ++k) {
            negative_tile(t + k * step);
        }
        plus_one(t, n, step);
    }
    // Leaves dx in the g slot of DST. s, t and c are scratch
    ALWI void silu_bwd_steps(uint32_t cb_x, uint32_t g, uint32_t s, uint32_t t, uint32_t c, uint32_t n, uint32_t step) {
        sigmoid(cb_x, s, n, step);
        one_minus(s, t, n, step);
        load(cb_x, n, c, step);
        multiply(c, t, t, n, step);
        plus_one(t, n, step);
        multiply(s, t, t, n, step);
        multiply(g, t, g, n, step);
    }
}  // namespace

// Core arguments: tile count.
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
#if PATTERN == 0
    constexpr uint32_t inputs = 2, regs = WAY ? 2 : 4;
#elif PATTERN == 1
    constexpr uint32_t inputs = 2, regs = 2;
#elif PATTERN == 2
    constexpr uint32_t inputs = 3, regs = WAY ? 4 : 8;
#elif PATTERN == 3
    constexpr uint32_t inputs = 2, regs = 2;
#else
    constexpr uint32_t inputs = 3, regs = 4;
#endif
    constexpr uint32_t group = dst / regs;
    // The packer is set up with an output CB that exists. With NEED 2 there is no CB 16, and setting up with a missing CB (format 255) hangs the card (seen on 2026-12-23)
    compute_kernel_hw_startup(0, cb_one, NEED & 1 ? cb_out : cb_out + 1);
    cb_wait_front(cb_one, 1);
#if WAY > 0
    copy_init(0);
    MATH((SFPU_BINARY_INIT_FN(unused, sfpu::sigmoid_init, (false))));
#endif
    for (uint32_t t = 0; t < count; t += group) {
        const uint32_t n = count - t < group ? count - t : group;
        for (uint32_t cb = 0; cb < inputs; ++cb) {
            cb_wait_front(cb, n);
        }
        tile_regs_acquire();
#if WAY > 0
        for (uint32_t cb = 0; cb < inputs; ++cb) {
            for (uint32_t k = 0; k < n; ++k) {
                copy_tile(cb, k, k * regs + cb);
            }
        }
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t at = k * regs;
#if PATTERN == 0
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, silu_bwd_rows, (8), at, at, at, VectorMode::RC)));
#elif PATTERN == 3
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gate_rows, (8), at, at, at, VectorMode::RC)));
#elif PATTERN == 4
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gate_bwd_rows, (8), at, at, at, VectorMode::RC)));
#elif PATTERN == 1
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, swiglu_rows, (8), at, at, at, VectorMode::RC)));
#else
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, swiglu_bwd_rows, (8), at, at, at, VectorMode::RC)));
#endif
        }
        constexpr uint32_t second = 1;
#elif PATTERN == 0
        load(0, n, 0, regs);
        silu_bwd_steps(1, 0, 1, 2, 3, n, regs);
#elif PATTERN == 1
        load(0, n, 0, regs);
        silu_tile_init();
        for (uint32_t k = 0; k < n; ++k) {
            silu_tile(k * regs);
        }
        load(1, n, 1, regs);
        multiply(0, 1, 0, n, regs);
#elif PATTERN == 3
        load(0, n, 0, regs);
        sigmoid(1, 1, n, regs);
        multiply(0, 1, 0, n, regs);
#elif PATTERN == 4
        load(0, n, 0, regs);  // G
        sigmoid(2, 2, n, regs);
        multiply(0, 2, 0, n, regs);  // dy = G * s
        load(1, n, 1, regs);         // y
        multiply(0, 1, 1, n, regs);
        one_minus(2, 3, n, regs);
        multiply(1, 3, 1, n, regs);  // dz = (dy * y) * (1 - s)
        constexpr uint32_t second = 1;
#else
        load(0, n, 0, regs);  // G
        load(1, n, 5, regs);  // u
        silu_tile_init();
        silu_tile(5);
        multiply(0, 5, 5, n, regs);  // dv = G * silu(u)
        load(2, n, 1, regs);         // v
        multiply(0, 1, 0, n, regs);  // G * v is the gradient that enters the silu backward
        silu_bwd_steps(1, 0, 1, 2, 3, n, regs);
#endif
#if PATTERN == 2 && WAY == 0
        constexpr uint32_t second = 5;
#endif
        tile_regs_commit();
        for (uint32_t cb = 0; cb < inputs; ++cb) {
            cb_pop_front(cb, n);
        }
        tile_regs_wait();
#if NEED & 1
        cb_reserve_back(cb_out, n);
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile(k * regs, cb_out);
        }
        cb_push_back(cb_out, n);
#endif
#if NEED & 2
        cb_reserve_back(cb_out + 1, n);
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile(k * regs + second, cb_out + 1);
        }
        cb_push_back(cb_out + 1, n);
#endif
        tile_regs_release();
    }
}
