// Reads tile t of both halves of x, h into buffer 0 and g into buffer 1, and with BACKWARD tile t of the gradient d into buffer 2, BATCH at a time.
// A row of x is `width` tiles of h and then `width` tiles of g; d has the shape of one half. A short last batch is filled up with its last tile (as in tiles_reader.cpp).
// Common arguments: address of x (BACKWARD: and of d), base, extra, width. Argument: core number. Defines: PAGE (bytes of a tile), BATCH.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_h = 0, cb_g = 1;
    constexpr auto x_args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), PAGE);
#ifdef BACKWARD
    constexpr uint32_t cb_d = 2, first = 2;
    constexpr auto d_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto d = TensorAccessor(d_args, get_common_arg_val<uint32_t>(1), PAGE);
#else
    constexpr uint32_t first = 1;
#endif
    const uint32_t base = get_common_arg_val<uint32_t>(first);
    const uint32_t extra = get_common_arg_val<uint32_t>(first + 1);
    const uint32_t width = get_common_arg_val<uint32_t>(first + 2);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    const uint32_t start = (core * base) + (core < extra ? core : extra);
    for (uint32_t done = 0; done < count; done += BATCH) {
        const uint32_t n = (count - done) < BATCH ? count - done : BATCH;
        cb_reserve_back(cb_h, BATCH);
        const uint32_t h_to = get_write_ptr(cb_h);
        cb_reserve_back(cb_g, BATCH);
        const uint32_t g_to = get_write_ptr(cb_g);
#ifdef BACKWARD
        cb_reserve_back(cb_d, BATCH);
        const uint32_t d_to = get_write_ptr(cb_d);
#endif
        for (uint32_t i = 0; i < BATCH; ++i) {
            const uint32_t t = start + done + (i < (n - 1) ? i : n - 1);
            const uint32_t page = t + ((t / width) * width);
            noc_async_read_page(page, x, h_to + i * PAGE);
            noc_async_read_page(page + width, x, g_to + i * PAGE);
#ifdef BACKWARD
            noc_async_read_page(t, d, d_to + i * PAGE);
#endif
        }
        noc_async_read_barrier();
        cb_push_back(cb_h, BATCH);
        cb_push_back(cb_g, BATCH);
#ifdef BACKWARD
        cb_push_back(cb_d, BATCH);
#endif
    }
}
