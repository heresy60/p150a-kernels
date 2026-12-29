// Writes dh (buffer 16) and dg (buffer 17) into the two halves of one tensor, laid out like x (see situ_reader.cpp), BATCH at a time. Only the real tiles of a short last batch are written.
// Common arguments: address, base, extra, width. Argument: core number. Defines: PAGE (bytes of a tile), BATCH.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_dh = 16, cb_dg = 17;
    const uint32_t address = get_common_arg_val<uint32_t>(0);
    const uint32_t base = get_common_arg_val<uint32_t>(1);
    const uint32_t extra = get_common_arg_val<uint32_t>(2);
    const uint32_t width = get_common_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    const uint32_t start = (core * base) + (core < extra ? core : extra);
    const auto out = TensorAccessor(args, address, PAGE);
    for (uint32_t done = 0; done < count; done += BATCH) {
        const uint32_t n = (count - done) < BATCH ? count - done : BATCH;
        cb_wait_front(cb_dh, BATCH);
        cb_wait_front(cb_dg, BATCH);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t t = start + done + i;
            const uint32_t page = t + ((t / width) * width);
            noc_async_write_page(page, out, get_read_ptr(cb_dh) + i * PAGE);
            noc_async_write_page(page + width, out, get_read_ptr(cb_dg) + i * PAGE);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_dh, BATCH);
        cb_pop_front(cb_dg, BATCH);
    }
    noc_async_write_barrier();
}
