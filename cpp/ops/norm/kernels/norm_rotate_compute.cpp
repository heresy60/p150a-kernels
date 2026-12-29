// RMS norm of a head of 128 values, times the weight, rounded to bf16, then its rotary embedding. A group is the 4 tiles of a head in a tile row; its halves go through in pairs (tile k and tile k + 2).
// Common arguments: base, extra (in groups), heads, rows (table rows in the buffers). Argument: core number. Define: NORM_EPS.
#include "norm_rotate.hpp"

void kernel_main() {
    using namespace norm_rotate;
    const uint32_t base = get_common_arg_val<uint32_t>(0);
    const uint32_t extra = get_common_arg_val<uint32_t>(1);
    const uint32_t heads = get_common_arg_val<uint32_t>(2);
    const uint32_t rows = get_common_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    const uint32_t first = (core * base) + (core < extra ? core : extra);
    start();
    // Also on a core without work: the reader fills these buffers on every core
    cb_wait_front(cb_cos, 2 * rows);
    cb_wait_front(cb_sin, 2 * rows);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t at = (((first + i) / heads) - (first / heads)) * 2;  // of the table rows in the buffers, the one of this group
        cb_wait_front(cb_x, 4);
        find_root();
        cb_reserve_back(cb_out, 4);
        for (uint32_t k = 0; k < 2; ++k) {
            tile_regs_acquire();
            from(cb_x);
            copy_tile(cb_x, k, 0);
            copy_tile(cb_x, k + 2, 1);
            from_transposed(cb_root);
            transpose_tile(cb_root, 0, 2);
            from(cb_weight2);
            copy_tile(cb_weight2, k, 3);
            RUN(scale);
            from(cb_cos);
            copy_tile(cb_cos, at + k, 2);
            from(cb_sin);
            copy_tile(cb_sin, at + k, 3);
            RUN(turn<false>);
            pack_reconfig_data_format(cb_out);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_out, k);
            pack_tile<true>(1, cb_out, k + 2);
            tile_regs_release();
        }
        cb_push_back(cb_out, 4);
        cb_pop_front(cb_root, 1);
        cb_pop_front(cb_x, 4);
    }
    cb_pop_front(cb_cos, 2 * rows);
    cb_pop_front(cb_sin, 2 * rows);
    cb_pop_front(cb_weight2, 2);
}
