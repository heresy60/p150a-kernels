// For tile j of each group of 4: x_j * cos_j + x_partner * sin_j in the fp32 registers, packed to buffer 16 (bf16). The partner is the tile of the other half, (j + 2) % 4.
// Common arguments: base, extra (in groups). Argument: core number.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_out = 16;
    const uint32_t base = get_common_arg_val<uint32_t>(0);
    const uint32_t extra = get_common_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    compute_kernel_hw_startup(cb_x, cb_cos, cb_out);
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_x, 4);
        cb_wait_front(cb_cos, 4);
        cb_wait_front(cb_sin, 4);
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_x);
            copy_init(cb_x);
            copy_tile(cb_x, j, 0);  // bf16 fits into the fp32 registers unchanged
            copy_tile(cb_x, (j + 2) % 4, 1);
            reconfig_data_format_srca(cb_cos);
            copy_init(cb_cos);
            copy_tile(cb_cos, j, 2);
            reconfig_data_format_srca(cb_sin);
            copy_init(cb_sin);
            copy_tile(cb_sin, j, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_x, 4);
        cb_pop_front(cb_cos, 4);
        cb_pop_front(cb_sin, 4);
    }
}
