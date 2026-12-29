// SiTU of h (buffer 0) and g (buffer 1), one output tile at a time to buffer 16, or with BACKWARD both gradients for the gradient d (buffer 2): dh to buffer 16, dg to buffer 17.
// Everything between the unpacked bf16 inputs and the packed bf16 outputs stays in the fp32 registers. The formulas are in situ.hpp.
// Common arguments: base, extra. Argument: core number. Defines: UP, GATE (fp32 literals), BATCH.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "ckernel.h"
#include "ckernel_ops.h"
#include "llk_math_eltwise_binary_sfpu_params.h"
#include "situ.hpp"

// Runs a function of situ.hpp on the four faces of the slots a, b, out (and c)
#define RUN(function, a, b, out, ...) MATH((_llk_math_eltwise_binary_sfpu_params_(situ::function, a, b, out, VectorMode::RC, ##__VA_ARGS__)))

void kernel_main() {
    constexpr uint32_t cb_h = 0, cb_g = 1, cb_y = 16;
    const uint32_t base = get_common_arg_val<uint32_t>(0);
    const uint32_t extra = get_common_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t count = base + (core < extra ? 1 : 0);
    compute_kernel_hw_startup(cb_h, cb_g, cb_y);
    copy_init(cb_h);  // one setup for all inputs, they have the same format
#ifdef BACKWARD
    constexpr uint32_t cb_d = 2, cb_dh = 16, cb_dg = 17;
#endif
    for (uint32_t done = 0; done < count; done += BATCH) {
        cb_wait_front(cb_h, BATCH);
        cb_wait_front(cb_g, BATCH);
#ifdef BACKWARD
        cb_wait_front(cb_d, BATCH);
#endif
        for (uint32_t j = 0; j < BATCH; ++j) {
            tile_regs_acquire();
#ifdef BACKWARD
            copy_tile(cb_d, j, 0);
            copy_tile(cb_h, j, 1);
            copy_tile(cb_g, j, 2);
            tanh_tile_init();
            RUN(tanh_over<situ::Up>, 1, 1, 1);
            RUN(tanh_over<situ::Gate>, 2, 2, 3);
            silu_tile_init();
            RUN(sigmoid, 2, 2, 2);
            mul_binary_tile_init();
            RUN(gradients, 0, 1, 2, 3);
#else
            copy_tile(cb_h, j, 0);
            copy_tile(cb_g, j, 1);
            tanh_tile_init();
            RUN(tanh_over<situ::Up>, 0, 0, 0);
            RUN(tanh_over<situ::Gate>, 1, 1, 2);
            silu_tile_init();
            RUN(forward, 1, 0, 0, 2);
#endif
            tile_regs_commit();
            tile_regs_wait();
#ifdef BACKWARD
            cb_reserve_back(cb_dh, 1);
            pack_tile(0, cb_dh);
            cb_reserve_back(cb_dg, 1);
            pack_tile(2, cb_dg);
            tile_regs_release();
            cb_push_back(cb_dh, 1);
            cb_push_back(cb_dg, 1);
#else
            cb_reserve_back(cb_y, 1);
            pack_tile(0, cb_y);
            tile_regs_release();
            cb_push_back(cb_y, 1);
#endif
        }
        cb_pop_front(cb_h, BATCH);
        cb_pop_front(cb_g, BATCH);
#ifdef BACKWARD
        cb_pop_front(cb_d, BATCH);
#endif
    }
}
