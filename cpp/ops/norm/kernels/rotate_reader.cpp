// Reads the groups of this core, 4 tiles each of x, cos and sin with the same tile numbers, into buffers 0, 1 and 2.
// Common arguments: address of x, address of cos, address of sin, base, extra (in groups). Argument: core number. Defines: PAGE_X, PAGE_TABLE (bytes of a tile).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto cos_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2;
    const uint32_t x_address = get_common_arg_val<uint32_t>(0);
    const uint32_t cos_address = get_common_arg_val<uint32_t>(1);
    const uint32_t sin_address = get_common_arg_val<uint32_t>(2);
    const uint32_t base = get_common_arg_val<uint32_t>(3);
    const uint32_t extra = get_common_arg_val<uint32_t>(4);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    const uint32_t start = (core * base) + (core < extra ? core : extra);
    const auto x = TensorAccessor(x_args, x_address, PAGE_X);
    const auto cos = TensorAccessor(cos_args, cos_address, PAGE_TABLE);
    const auto sin = TensorAccessor(sin_args, sin_address, PAGE_TABLE);
    for (uint32_t i = 0; i < count; ++i) {
        cb_reserve_back(cb_x, 4);
        const uint32_t x_to = get_write_ptr(cb_x);
        cb_reserve_back(cb_cos, 4);
        const uint32_t cos_to = get_write_ptr(cb_cos);
        cb_reserve_back(cb_sin, 4);
        const uint32_t sin_to = get_write_ptr(cb_sin);
        const uint32_t t = (start + i) * 4;
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            noc_async_read_page(t + j, x, x_to + j * PAGE_X);
            noc_async_read_page(t + j, cos, cos_to + j * PAGE_TABLE);
            noc_async_read_page(t + j, sin, sin_to + j * PAGE_TABLE);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, 4);
        cb_push_back(cb_cos, 4);
        cb_push_back(cb_sin, 4);
    }
}
