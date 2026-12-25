// Reader (READER, RISCV_1) and writer (RISCV_0) of scale_bwd. Each core takes whole columns of tiles from top to bottom.
// Common: rows, columns, step, sums, addresses (d, z, a, d * a, sum of d * z, sum of d).  Core: first column, column count.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t rows = get_common_arg_val<uint32_t>(0), width = get_common_arg_val<uint32_t>(1), step = get_common_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(0), end = first + get_arg_val<uint32_t>(1);
    constexpr uint32_t addresses = 4, tile = 2048;
    constexpr auto dram = TensorAccessorArgs<0>();
    const auto at = [&](uint32_t i) { return TensorAccessor(dram, get_common_arg_val<uint32_t>(addresses + i), tile); };
#ifdef READER
    constexpr uint32_t cb_d = 0, cb_z = 1, cb_one = 3, cb_vector = 4;
    cb_reserve_back(cb_one, 1);  // The scaler of the reduce: 1.0 in the first row of each face, as in the stock sum
    volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) {
        one[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(cb_one, 1);
    const auto d = at(0), z = at(1), a = at(2);
    for (uint32_t c = first; c < end; ++c) {
        cb_reserve_back(cb_vector, 1);
        noc_async_read_page(c, a, get_write_ptr(cb_vector));
        for (uint32_t r = 0; r < rows; r += step) {
            const uint32_t n = rows - r < step ? rows - r : step;
            cb_reserve_back(cb_d, step), cb_reserve_back(cb_z, step);  // always a whole step, so a step never wraps around the end of the CB
            uint32_t to_d = get_write_ptr(cb_d), to_z = get_write_ptr(cb_z), page = r * width + c;
            for (uint32_t i = 0; i < n; ++i, page += width, to_d += tile, to_z += tile) {
                noc_async_read_page(page, d, to_d);
                noc_async_read_page(page, z, to_z);
            }
            noc_async_read_barrier();
            if (r == 0) {
                cb_push_back(cb_vector, 1);
            }
            cb_push_back(cb_d, step), cb_push_back(cb_z, step);
        }
    }
#else
    constexpr uint32_t cb_out = 16, cb_sum = 17;
    const uint32_t sums = get_common_arg_val<uint32_t>(3);
    const auto out = at(3);
    for (uint32_t c = first; c < end; ++c) {
        for (uint32_t r = 0; r < rows; r += step) {
            const uint32_t n = rows - r < step ? rows - r : step;
            cb_wait_front(cb_out, step);
            uint32_t from = get_read_ptr(cb_out), page = r * width + c;
            for (uint32_t i = 0; i < n; ++i, page += width, from += tile) {
                noc_async_write_page(page, out, from);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, step);
        }
        cb_wait_front(cb_sum, sums);
        for (uint32_t s = 0; s < sums; ++s) {
            noc_async_write_page(c, at(4 + s), get_read_ptr(cb_sum) + s * tile);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_sum, sums);
    }
    noc_async_write_barrier();
#endif
}
