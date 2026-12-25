// Formulas that use one vector for every row. PATTERN 5 gated_add: h + g * z,  6 modulate: a * n + b
// The stock steps round differently. The product (vector first) is a TT-NN bf16 product, so nearest even; adding h is an FPU addition; adding b is ktt_binary of Kohaku-TT, which adds in fp32 and lets the packer reduce to bf16.
// WAY 0 of modulate adds in a 32-bit DST and reduces in the packer like ktt_binary (only the product is rounded explicitly to nearest even). WAY 1 does everything in one SFPU function in a 16-bit DST. gated_add only has the 16-bit DST.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

#if PATTERN == 6 && WAY == 1 && defined(TRISC_MATH)
namespace ckernel::sfpu {
    // DST: at = n, va = a, vb = b -> at = a * n + b
    template <int ITERATIONS>
    inline void modulate_rows(const uint32_t at, const uint32_t va, const uint32_t vb) {
        constexpr uint32_t row = 32;  // rows of one tile as seen by sfpi
        for (int d = 0; d < ITERATIONS; ++d) {
            sfpi::vFloat n = sfpi::dst_reg[at * row], a = sfpi::dst_reg[va * row];
            sfpi::vFloat p = float32_to_bf16_rne(a * n);
            v_if(a == 0 || n == 0) { p = 0.0f; }
            v_endif;
            sfpi::vFloat b = sfpi::dst_reg[vb * row];
            sfpi::dst_reg[at * row] = sfpi::convert<sfpi::vFloat16b>(p + b, sfpi::RoundMode::Nearest);
            sfpi::dst_reg++;
        }
    }
}  // namespace ckernel::sfpu
#endif

namespace {
    constexpr uint32_t cb_in = 0, cb_vector = 4, cb_out = 16;
    constexpr uint32_t cb_x = PATTERN == 5 ? 1 : 0;                       // the tensor that the vector multiplies
    constexpr bool wide = PATTERN == 6 && WAY == 0;                       // 32-bit DST: 4 tiles per half, otherwise 8
    constexpr uint32_t group = wide ? 3 : PATTERN == 6 ? 6 : 7, spread = group;  // the other slots hold the broadcast vector

    // DST 0.. = the next n tiles of the CB. Popped one at a time, so it never wraps at the end of the CB
    ALWI void take(uint32_t cb, uint32_t n) {
        copy_init(cb);
        cb_wait_front(cb, n);
        for (uint32_t k = 0; k < n; ++k) {
            copy_tile(cb, 0, k);
            cb_pop_front(cb, 1);
        }
    }
    ALWI void spread_row(uint32_t cb, uint32_t at) {
        cb_wait_front(cb, 1);
        unary_bcast_init<BroadcastType::ROW>(cb);
        unary_bcast<BroadcastType::ROW>(cb, 0, at);
    }
    // Even in a 32-bit DST the product rounds to bf16 nearest even (the last false)
    ALWI void scale(uint32_t n) {
        mul_binary_tile_init();
        for (uint32_t k = 0; k < n; ++k) {
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 8, false), k, spread, k, VectorMode::RC)));
        }
    }
}  // namespace

// Common: tiles per column.  Core: tile count, row of the first tile.
void kernel_main() {
    const uint32_t rows = get_common_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(0);
    uint32_t row = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    for (uint32_t t = 0; t < count;) {
        uint32_t n = count - t < group ? count - t : group;
        n = n < rows - row ? n : rows - row;
        tile_regs_acquire();
        take(cb_x, n);
        spread_row(cb_vector, spread);
#if PATTERN == 5
        scale(n);
        cb_wait_front(cb_in, n);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in);
        for (uint32_t k = 0; k < n; ++k) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in, 0, k);
            cb_pop_front(cb_in, 1);
        }
#elif WAY == 0
        scale(n);
        spread_row(cb_vector + 1, spread);
        add_binary_tile_init();
        for (uint32_t k = 0; k < n; ++k) {
            add_binary_tile(k, spread, k);
        }
#else
        spread_row(cb_vector + 1, spread + 1);
        mul_binary_tile_init();
        for (uint32_t k = 0; k < n; ++k) {
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, modulate_rows, (8), k, spread, spread + 1, VectorMode::RC)));
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) {
            cb_reserve_back(cb_out, 1);
            pack_tile(k, cb_out);
            cb_push_back(cb_out, 1);
        }
        tile_regs_release();
        t += n, row += n;
        if (row == rows) {
            row = 0;
            cb_pop_front(cb_vector, 1);
#if PATTERN == 6
            cb_pop_front(cb_vector + 1, 1);
#endif
        }
    }
}
