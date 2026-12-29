// Copies tiles from buffer 0 through the registers to buffer 16. The unpacker and the packer change the format.
// Common arguments: base, extra. Argument: core number.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"

static_assert(BATCH == 4, "the registers are filled with 4 tiles");

void kernel_main() {
    constexpr uint32_t cb_in = 0, cb_out = 16;
    const uint32_t base = get_common_arg_val<uint32_t>(0);
    const uint32_t extra = get_common_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    for (uint32_t done = 0; done < count; done += 4) {
        cb_wait_front(cb_in, 4);
        tile_regs_acquire();
        copy_tile(cb_in, 0, 0);
        copy_tile(cb_in, 1, 1);
        copy_tile(cb_in, 2, 2);
        copy_tile(cb_in, 3, 3);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 4);
        pack_tile(0, cb_out);
        pack_tile(1, cb_out);
        pack_tile(2, cb_out);
        pack_tile(3, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 4);
        cb_pop_front(cb_in, 4);
    }
}
