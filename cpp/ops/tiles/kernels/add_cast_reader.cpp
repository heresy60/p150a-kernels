// Reads the tiles of this core from two tensors with the same tile numbers, y into buffer 0 and d into buffer 1, BATCH at a time.
// The buffers always move by BATCH pages. A short last batch is filled up with its last tile (as in tiles_reader.cpp).
// Common arguments: address of y, address of d, base, extra. Argument: core number. Defines: PAGE_Y, PAGE_D (bytes of a tile), BATCH.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr auto d_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_y = 0, cb_d = 1;
    const uint32_t y_address = get_common_arg_val<uint32_t>(0);
    const uint32_t d_address = get_common_arg_val<uint32_t>(1);
    const uint32_t base = get_common_arg_val<uint32_t>(2);
    const uint32_t extra = get_common_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    const uint32_t start = (core * base) + (core < extra ? core : extra);
    const auto y = TensorAccessor(y_args, y_address, PAGE_Y);
    const auto d = TensorAccessor(d_args, d_address, PAGE_D);
    for (uint32_t done = 0; done < count; done += BATCH) {
        const uint32_t n = (count - done) < BATCH ? count - done : BATCH;
        cb_reserve_back(cb_y, BATCH);
        const uint32_t y_to = get_write_ptr(cb_y);
        cb_reserve_back(cb_d, BATCH);
        const uint32_t d_to = get_write_ptr(cb_d);
        for (uint32_t i = 0; i < BATCH; ++i) {
            const uint32_t t = start + done + (i < (n - 1) ? i : n - 1);
            noc_async_read_page(t, y, y_to + i * PAGE_Y);
            noc_async_read_page(t, d, d_to + i * PAGE_D);
        }
        noc_async_read_barrier();
        cb_push_back(cb_y, BATCH);
        cb_push_back(cb_d, BATCH);
    }
}
