// out[p] = sum_q k[p, q] X[q]. Same operand order and accumulation as the stock bmm(kron(w1, I32), X).
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

// Common: P Q sw.  Core: slice count.
void kernel_main() {
    const uint32_t p_n = get_common_arg_val<uint32_t>(0), q_n = get_common_arg_val<uint32_t>(1), sw = get_common_arg_val<uint32_t>(2);
    const uint32_t units = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = 0, cb_k = 1, cb_out = 16;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_x, cb_out);
    matmul_block_init(cb_k, cb_x, 0, sw, 1, q_n);
    cb_wait_front(cb_k, p_n * q_n);
    for (uint32_t u = 0; u < units; ++u) {
        cb_wait_front(cb_x, q_n * sw);
        for (uint32_t p = 0; p < p_n; ++p) {
            tile_regs_acquire();
            for (uint32_t q = 0; q < q_n; ++q) {
                matmul_block(cb_k, cb_x, p * q_n + q, q * sw, 0, 0, sw, 1, q_n);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, sw);
            tile_regs_wait();
            for (uint32_t t = 0; t < sw; ++t) {
                pack_tile(t, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, sw);
        }
        cb_pop_front(cb_x, q_n * sw);
    }
}
