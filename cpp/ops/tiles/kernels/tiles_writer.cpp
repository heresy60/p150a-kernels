// Writes the tiles of this core from buffer 16, BATCH at a time. A short last batch still takes BATCH pages from the buffer, but only its real tiles are written.
// Common arguments: address, base, extra. Argument: core number. Defines: PAGE (bytes of a tile), BATCH, and GROUP if base and extra count groups of that many tiles (then a multiple of BATCH).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#ifndef GROUP
#define GROUP 1
#endif

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr uint32_t cb = 16;
    const uint32_t address = get_common_arg_val<uint32_t>(0);
    const uint32_t base = get_common_arg_val<uint32_t>(1);
    const uint32_t extra = get_common_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = (base + (core < extra ? 1 : 0)) * GROUP;
    const uint32_t start = ((core * base) + (core < extra ? core : extra)) * GROUP;
    const auto out = TensorAccessor(args, address, PAGE);
    for (uint32_t done = 0; done < count; done += BATCH) {
        const uint32_t n = (count - done) < BATCH ? count - done : BATCH;
        cb_wait_front(cb, BATCH);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_page(start + done + i, out, get_read_ptr(cb) + i * PAGE);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb, BATCH);
    }
    noc_async_write_barrier();
}
