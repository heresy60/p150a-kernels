// Reader (READER, RISCV_1) and writer (RISCV_0) of the left mix. Flat or stacked, X has the same tile numbers: (group * Q + q) * Kt + c.
// The kron(w1, I32) tiles are built from the single w1 tile (tile (p, q) = w1[p, q] * I32).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "kron.hpp"

// Common: X address, w1 address, output address, P Q Kt sw, w1 transpose.  Core: first slice, end slice (slice = sw of the K tiles of one group).
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    [[maybe_unused]] const uint32_t x_addr = next(), w_addr = next(), out_addr = next();
    const uint32_t p_n = next(), q_n = next(), kt = next(), sw = next();
    [[maybe_unused]] const bool flip = next() != 0;
    const uint32_t u0 = get_arg_val<uint32_t>(0), u1 = get_arg_val<uint32_t>(1), chunks = kt / sw;
    constexpr auto dram = TensorAccessorArgs<0>();
#ifdef READER
    constexpr uint32_t cb = 0;
    const uint32_t tile = get_tile_size(cb), n = q_n * sw;
    const auto x = TensorAccessor(dram, x_addr, tile);
    for (uint32_t u = u0; u < u1; ++u) {
        cb_reserve_back(cb, n);
        uint32_t to = get_write_ptr(cb);
        for (uint32_t q = 0; q < q_n; ++q) {
            for (uint32_t c = 0; c < sw; ++c, to += tile) {
                noc_async_read_page((u / chunks * q_n + q) * kt + u % chunks * sw + c, x, to);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb, n);
    }
#else
    constexpr uint32_t cb_k = 1, cb = 16, cb_w = 2;
    cb_reserve_back(cb_k, p_n * q_n);
    p150a::kron_tiles(TensorAccessor(dram, w_addr, get_tile_size(cb_w)), get_write_ptr(cb_w), get_write_ptr(cb_k), get_tile_size(cb_k), p_n, q_n, flip);
    cb_push_back(cb_k, p_n * q_n);
    const uint32_t tile = get_tile_size(cb);
    const auto out = TensorAccessor(dram, out_addr, tile);
    for (uint32_t u = u0; u < u1; ++u) {
        for (uint32_t p = 0; p < p_n; ++p) {
            cb_wait_front(cb, sw);
            const uint32_t from = get_read_ptr(cb);
            for (uint32_t c = 0; c < sw; ++c) {
                noc_async_write_page((u / chunks * p_n + p) * kt + u % chunks * sw + c, out, from + c * tile);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb, sw);
        }
    }
    noc_async_write_barrier();
#endif
}
