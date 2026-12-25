// Reader (READER, RISCV_1) and writer (RISCV_0) of the element-wise programs. All tensors share the same tile numbers, and each core takes one contiguous range.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
    // Tile numbers of this core's range in order. With vector inputs (rows > 0) it walks down the columns
    struct Walk {
        uint32_t page, row, rows, width;
        Walk(uint32_t at, uint32_t rows, uint32_t width) : page(rows ? at % rows * width + at / rows : at), row(rows ? at % rows : 0), rows(rows), width(width) {}
        uint32_t next() {
            const uint32_t now = page;
            if (rows == 0) {
                ++page;
            } else if (++row < rows) {
                page += width;
            } else {
                page -= (rows - 1) * width - 1, row = 0;
            }
            return now;
        }
    };
}  // namespace

// Common: input count, output count, block, vector count, width, rows, addresses (inputs, vectors, outputs), output CB numbers.  Core: position of the first tile, tile count.
void kernel_main() {
    const uint32_t inputs = get_common_arg_val<uint32_t>(0), block = get_common_arg_val<uint32_t>(2), vectors = get_common_arg_val<uint32_t>(3);
    const uint32_t width = get_common_arg_val<uint32_t>(4), rows = get_common_arg_val<uint32_t>(5);
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    constexpr uint32_t addresses = 6;
    constexpr auto dram = TensorAccessorArgs<0>();
    Walk walk(first, rows, width);
#ifdef READER
    constexpr uint32_t cb_one = 3;  // A tile filled with 1.0. The stock constant addition adds a tile filled the same way
    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) {
        one[i] = 0x3f803f80;
    }
    cb_push_back(cb_one, 1);
    for (uint32_t v = 0; v < vectors; ++v) {  // Only the vector tiles of this core's columns, once each
        const uint32_t cb = 4 + v, tile = get_tile_size(cb), from_column = first / rows, columns = (first + count - 1) / rows - from_column + 1;
        const auto from = TensorAccessor(dram, get_common_arg_val<uint32_t>(addresses + inputs + v), tile);
        cb_reserve_back(cb, columns);
        uint32_t to = get_write_ptr(cb);
        for (uint32_t i = 0; i < columns; ++i, to += tile) {
            noc_async_read_page(from_column + i, from, to);
        }
        noc_async_read_barrier();
        cb_push_back(cb, columns);
    }
    for (uint32_t t = 0; t < count; t += block) {
        const uint32_t n = count - t < block ? count - t : block;
        Walk at = walk;
        for (uint32_t cb = 0; cb < inputs; ++cb) {
            const uint32_t tile = get_tile_size(cb);
            const auto from = TensorAccessor(dram, get_common_arg_val<uint32_t>(addresses + cb), tile);
            cb_reserve_back(cb, n);
            uint32_t to = get_write_ptr(cb);
            at = walk;
            for (uint32_t i = 0; i < n; ++i, to += tile) {
                noc_async_read_page(at.next(), from, to);
            }
        }
        walk = at;
        noc_async_read_barrier();
        for (uint32_t cb = 0; cb < inputs; ++cb) {
            cb_push_back(cb, n);
        }
    }
#else
    const uint32_t outputs = get_common_arg_val<uint32_t>(1);
    for (uint32_t t = 0; t < count; t += block) {
        const uint32_t n = count - t < block ? count - t : block;
        Walk at = walk;
        for (uint32_t o = 0; o < outputs; ++o) {
            const uint32_t cb = get_common_arg_val<uint32_t>(addresses + inputs + vectors + outputs + o), tile = get_tile_size(cb);
            const auto to = TensorAccessor(dram, get_common_arg_val<uint32_t>(addresses + inputs + vectors + o), tile);
            cb_wait_front(cb, n);
            uint32_t from = get_read_ptr(cb);
            at = walk;
            for (uint32_t i = 0; i < n; ++i, from += tile) {
                noc_async_write_page(at.next(), to, from);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb, n);
        }
        walk = at;
    }
    noc_async_write_barrier();
#endif
}
