// Adds tile i of buffer 1 (fp32) to tile i of buffer 0 (bf16) in the fp32 registers and packs the sum to buffer 16 (bf16), 2 tiles at a time.
// Common arguments: base, extra. Argument: core number.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

static_assert(BATCH == 2, "the registers are filled with 2 tiles of each input");

void kernel_main() {
    constexpr uint32_t cb_y = 0, cb_d = 1, cb_out = 16;
    const uint32_t base = get_common_arg_val<uint32_t>(0);
    const uint32_t extra = get_common_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    compute_kernel_hw_startup(cb_y, cb_d, cb_out);
    for (uint32_t done = 0; done < count; done += 2) {
        cb_wait_front(cb_y, 2);
        cb_wait_front(cb_d, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_y);
        copy_init(cb_y);
        copy_tile(cb_y, 0, 0);  // bf16 fits into the fp32 registers unchanged
        copy_tile(cb_y, 1, 1);
        reconfig_data_format_srca(cb_d);
        copy_init(cb_d);
        copy_tile(cb_d, 0, 2);
        copy_tile(cb_d, 1, 3);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 2);
        pack_tile(0, cb_out);
        pack_tile(1, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 2);
        cb_pop_front(cb_y, 2);
        cb_pop_front(cb_d, 2);
    }
}
