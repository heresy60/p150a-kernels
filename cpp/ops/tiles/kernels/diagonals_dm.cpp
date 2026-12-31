// One row of tiles per core: adds the 32 values on the diagonal of each tile, from the top, and multiplies the sum by SCALE. No compute kernel: these are few numbers, and the processor adds them in fp32.
// The output is one tile. A core writes the 32 values of its row, 0 behind the last column, and the last core also the rows below as 0. So the hidden part of the tile is 0 as well.
// Common arguments: address of the input, address of the output, rows, columns, scale (the bits of an fp32). Argument: core number, which is the row.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr uint32_t cb = 0, page = 4096, face = 1024, half = 64;  // bytes of a tile, of a quarter of it, and of the part of a row in it
    const uint32_t rows = get_common_arg_val<uint32_t>(2), columns = get_common_arg_val<uint32_t>(3), scale = get_common_arg_val<uint32_t>(4), row = get_arg_val<uint32_t>(0);
    const auto in = TensorAccessor(args, get_common_arg_val<uint32_t>(0), page);
    const auto out = TensorAccessor(args, get_common_arg_val<uint32_t>(1), page);
    cb_reserve_back(cb, columns + 1);
    const uint32_t from = get_write_ptr(cb), sums = from + columns * page;  // the last page holds the results, and behind them a row of zeros
    for (uint32_t q = 0; q < columns; ++q) {
        noc_async_read_page(row * columns + q, in, from + q * page);
    }
    noc_async_read_barrier();
    const auto to = reinterpret_cast<volatile tt_l1_ptr float*>(sums);
    for (uint32_t i = 0; i < 64; ++i) {
        to[i] = 0;
    }
    const float by = __builtin_bit_cast(float, scale);
    for (uint32_t q = 0; q < columns; ++q) {
        const auto tile = reinterpret_cast<volatile tt_l1_ptr float*>(from + q * page);
        float sum = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            sum += tile[(i < 16 ? 0 : 768) + i % 16 * 17];  // the first and the last quarter hold the diagonal
        }
        to[q] = sum * by;
    }
    const uint32_t end = row + 1 == rows ? 32 : row + 1;
    for (uint32_t r = row; r < end; ++r) {
        for (uint32_t side = 0; side < 2; ++side) {
            noc_async_write(sums + (r == row ? 0 : 2 * half) + side * half, out.get_noc_addr(0, (r / 16 * 2 + side) * face + r % 16 * half), half);
        }
    }
    noc_async_write_barrier();
}
