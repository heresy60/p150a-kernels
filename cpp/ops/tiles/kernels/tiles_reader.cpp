// Reads the tiles of this core into buffer 0, BATCH at a time.
// The buffer always moves by BATCH pages. A short last batch is filled up with its last tile, so that the unpacker never sees uninitialised L1; the writer leaves those out.
// Common arguments: address, base, extra. Argument: core number. Defines: PAGE (bytes of a tile), BATCH.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr uint32_t cb = 0;
    const uint32_t address = get_common_arg_val<uint32_t>(0);
    const uint32_t base = get_common_arg_val<uint32_t>(1);
    const uint32_t extra = get_common_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    const uint32_t start = (core * base) + (core < extra ? core : extra);
    const auto in = TensorAccessor(args, address, PAGE);
    for (uint32_t done = 0; done < count; done += BATCH) {
        const uint32_t n = (count - done) < BATCH ? count - done : BATCH;
        cb_reserve_back(cb, BATCH);
        const uint32_t to = get_write_ptr(cb);
        for (uint32_t i = 0; i < BATCH; ++i) {
            noc_async_read_page(start + done + (i < (n - 1) ? i : n - 1), in, to + i * PAGE);
        }
        noc_async_read_barrier();
        cb_push_back(cb, BATCH);
    }
}
