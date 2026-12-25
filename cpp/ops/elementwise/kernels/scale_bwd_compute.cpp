// scale_bwd: per column, out = d * a and the sums over the rows of d * z (and of d if SUMS is 2).
// Rounding as in the stock operations: d * z is a TT-NN bf16 product (nearest even, 0 if either side is 0), d * a is ktt_binary (fp32 product, reduced by the packer), and the sum is the FPU column
// reduce of TT-NN in a 32-bit DST. Between two steps the running sum is kept as fp32, so cutting a column into steps does not change it.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
    // DST: at = d, at + 1 = z, at + 2 = a -> at = d * a in fp32, at + 1 = d * z in bf16
    template <int ITERATIONS>
    inline void scale_bwd_rows(const uint32_t at, const uint32_t, const uint32_t) {
        constexpr uint32_t row = 32;  // rows of one tile as seen by sfpi
        for (int i = 0; i < ITERATIONS; ++i) {
            sfpi::vFloat d = sfpi::dst_reg[at * row], z = sfpi::dst_reg[(at + 1) * row];
            sfpi::vFloat p = float32_to_bf16_rne(d * z);
            v_if(d == 0 || z == 0) { p = 0.0f; }
            v_endif;
            sfpi::dst_reg[(at + 1) * row] = p;
            sfpi::vFloat a = sfpi::dst_reg[(at + 2) * row];
            sfpi::dst_reg[at * row] = d * a;
            sfpi::dst_reg++;
        }
    }
}  // namespace ckernel::sfpu
#endif

// Common: rows, step.  Core: column count.
void kernel_main() {
    const uint32_t rows = get_common_arg_val<uint32_t>(0), step = get_common_arg_val<uint32_t>(1), columns = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_d = 0, cb_z = 1, cb_one = 3, cb_vector = 4, cb_row = 5, cb_product = 6, cb_partial = 7, cb_out = 16, cb_sum = 17;
    constexpr uint32_t summed[2] = {cb_product, cb_d};
    compute_kernel_hw_startup(cb_d, cb_one, cb_out);
    cb_wait_front(cb_one, 1);
    for (uint32_t c = 0; c < columns; ++c) {
        cb_wait_front(cb_vector, 1);  // the vector tile with its first row copied to every row
        cb_reserve_back(cb_row, 1);
        tile_regs_acquire();
        unary_bcast_init<BroadcastType::ROW>(cb_vector);
        unary_bcast<BroadcastType::ROW>(cb_vector, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_row);
        tile_regs_release();
        cb_push_back(cb_row, 1);
        cb_pop_front(cb_vector, 1);
        cb_wait_front(cb_row, 1);
        for (uint32_t r = 0; r < rows; r += step) {
            const uint32_t n = rows - r < step ? rows - r : step;
            const bool last = r + n == rows;
            cb_wait_front(cb_d, step);
            cb_wait_front(cb_z, step);
            cb_reserve_back(cb_product, step);
            cb_reserve_back(cb_out, step);
            copy_init(cb_d);
            mul_binary_tile_init();
            for (uint32_t k = 0; k < n; ++k) {
                tile_regs_acquire();
                copy_tile(cb_d, k, 0);
                copy_tile(cb_z, k, 1);
                copy_tile(cb_row, 0, 2);
                MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, scale_bwd_rows, (8), 0, 0, 0, VectorMode::RC)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                pack_tile(1, cb_product);
                tile_regs_release();
            }
            cb_push_back(cb_out, step);
            cb_push_back(cb_product, step);
            cb_pop_front(cb_z, step);

            const uint32_t to = last ? cb_sum : cb_partial;
            cb_wait_front(cb_product, step);
            tile_regs_acquire();
            if (r) {
                cb_wait_front(cb_partial, SUMS);
                reconfig_data_format_srca(cb_d, cb_partial);
                copy_init(cb_partial);
                for (uint32_t s = 0; s < SUMS; ++s) {
                    copy_tile(cb_partial, s, s);
                }
                cb_pop_front(cb_partial, SUMS);
                reconfig_data_format_srca(cb_partial, cb_d);
            }
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_d, cb_one, to);
            for (uint32_t s = 0; s < SUMS; ++s) {
                for (uint32_t k = 0; k < n; ++k) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(summed[s], cb_one, k, 0, s);
                }
            }
            tile_regs_commit();
            cb_reserve_back(to, SUMS);
            tile_regs_wait();
            pack_reconfig_data_format(to);
            for (uint32_t s = 0; s < SUMS; ++s) {
                pack_tile(s, to);
            }
            tile_regs_release();
            reduce_uninit(cb_d);
            pack_reconfig_data_format(cb_out);
            cb_push_back(to, SUMS);
            cb_pop_front(cb_product, step);
            cb_pop_front(cb_d, step);
        }
        cb_pop_front(cb_row, 1);
    }
}
