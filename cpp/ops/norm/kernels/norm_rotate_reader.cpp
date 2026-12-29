// Reads the weight and the table rows this core needs once, then its groups, 4 tiles each of x (buffer 0) and with BACKWARD of the gradient d (buffer 1).
// Common arguments: addresses of x, weight, cos, sin (and d), base, extra (in groups), heads, table_rows (rows of tiles in a table), rows (how many of them go into the buffers).
// Argument: core number. Defines: PAGE_X, PAGE_WEIGHT, PAGE_TABLE (bytes of a tile).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x = 0, cb_d = 1, cb_cos = 2, cb_sin = 3, cb_weight = 4;
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), PAGE_X);
    const auto weight = TensorAccessor(weight_args, get_common_arg_val<uint32_t>(1), PAGE_WEIGHT);
    const auto cos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(2), PAGE_TABLE);
    const auto sin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(3), PAGE_TABLE);
#ifdef BACKWARD
    constexpr auto d_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    const auto d = TensorAccessor(d_args, get_common_arg_val<uint32_t>(4), PAGE_X);
    constexpr uint32_t values = 5;
#else
    constexpr uint32_t values = 4;
#endif
    const uint32_t base = get_common_arg_val<uint32_t>(values);
    const uint32_t extra = get_common_arg_val<uint32_t>(values + 1);
    const uint32_t heads = get_common_arg_val<uint32_t>(values + 2);
    const uint32_t table_rows = get_common_arg_val<uint32_t>(values + 3);
    const uint32_t rows = get_common_arg_val<uint32_t>(values + 4);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    const uint32_t start = (core * base) + (core < extra ? core : extra);
    // Also on a core without work: the compute kernel takes these on every core
    cb_reserve_back(cb_weight, 4);
    const uint32_t weight_to = get_write_ptr(cb_weight);
    for (uint32_t j = 0; j < 4; ++j) {
        noc_async_read_page(j, weight, weight_to + j * PAGE_WEIGHT);
    }
    noc_async_read_barrier();
    cb_push_back(cb_weight, 4);
    cb_reserve_back(cb_cos, 2 * rows);
    const uint32_t cos_to = get_write_ptr(cb_cos);
    cb_reserve_back(cb_sin, 2 * rows);
    const uint32_t sin_to = get_write_ptr(cb_sin);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t wanted = start / heads + r;
        const uint32_t row = wanted < table_rows ? wanted : table_rows - 1;  // a core may need fewer rows than it has room for
        for (uint32_t j = 0; j < 2; ++j) {
            noc_async_read_page(row * 2 + j, cos, cos_to + (r * 2 + j) * PAGE_TABLE);
            noc_async_read_page(row * 2 + j, sin, sin_to + (r * 2 + j) * PAGE_TABLE);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_cos, 2 * rows);
    cb_push_back(cb_sin, 2 * rows);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t t = (start + i) * 4;
        cb_reserve_back(cb_x, 4);
        const uint32_t x_to = get_write_ptr(cb_x);
#ifdef BACKWARD
        cb_reserve_back(cb_d, 4);
        const uint32_t d_to = get_write_ptr(cb_d);
#endif
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            noc_async_read_page(t + j, x, x_to + j * PAGE_X);
#ifdef BACKWARD
            noc_async_read_page(t + j, d, d_to + j * PAGE_X);
#endif
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, 4);
#ifdef BACKWARD
        cb_push_back(cb_d, 4);
#endif
    }
}
