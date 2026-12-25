// Accumulates the partials sum_k A B in L1 in fp32 (packer L1 accumulation) and adds the gathered pieces in index order (fp32 SFPU addition).
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

// Common: M bn kb block-count sh sw A-transpose B-transpose cr member-count.  Core: number of rounds this core owns.
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    const uint32_t m_n = next(), bn = next(), kb = next(), blocks = next(), sh = next(), sw = next();
    const uint32_t flip_a = next(), flip_b = next(), c = next(), members = next();
    const uint32_t rounds = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_t = 2, cb_part = 24, cb_recv = 25, cb_out = 16;
    const uint32_t a = flip_a ? cb_t : cb_a, a_block = m_n * kb, b_block = kb * bn, tiles = m_n * bn;
    compute_kernel_hw_startup<SrcOrder::Reverse>(a, cb_b, cb_part);
    matmul_block_init(a, cb_b, flip_b, sw, sh, kb);
    cb_reserve_back(cb_part, tiles);
    for (uint32_t b = 0; b < blocks; ++b) {
        if (flip_a) {
            reconfig_data_format_srca(cb_a);
            transpose_init(cb_a);
            pack_reconfig_data_format(cb_t);
            pack_reconfig_l1_acc(0);
            for (uint32_t t = 0; t < a_block; t += 4) {
                const uint32_t n = a_block - t < 4 ? a_block - t : 4;
                cb_wait_front(cb_a, t + n);
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    transpose_tile(cb_a, t + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_t, n);
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_t);
                }
                tile_regs_release();
                cb_push_back(cb_t, n);
            }
            cb_pop_front(cb_a, a_block);
            reconfig_data_format_srca(cb_b);
            reconfig_data_format_srcb(a);
            matmul_block_init(a, cb_b, flip_b, sw, sh, kb);
            pack_reconfig_data_format(cb_part);
        }
        cb_wait_front(a, a_block);
        cb_wait_front(cb_b, b_block);
        pack_reconfig_l1_acc(b > 0 ? 1 : 0);
        for (uint32_t i = 0; i < m_n; i += sh) {
            for (uint32_t j = 0; j < bn; j += sw) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < kb; ++k) {
                    matmul_block(a, cb_b, i * kb + k, k * bn + j, 0, flip_b, sw, sh, kb);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0, t = 0; r < sh; ++r) {
                    for (uint32_t s = 0; s < sw; ++s, ++t) {
                        pack_tile<true>(t, cb_part, (i + r) * bn + j + s);
                    }
                }
                tile_regs_release();
            }
        }
        cb_pop_front(a, a_block);
        cb_pop_front(cb_b, b_block);
    }
    pack_reconfig_l1_acc(0);
    cb_push_back(cb_part, tiles);
    reconfig_data_format_srca(cb_recv);
    pack_reconfig_data_format(cb_out);
    for (uint32_t r = 0; r < rounds; ++r) {
    cb_wait_front(cb_recv, members * c);
    for (uint32_t i = 0; i < c; ++i) {
        tile_regs_acquire();
        copy_init(cb_recv);
        copy_tile(cb_recv, i, 0);
        for (uint32_t s = 1; s < members; ++s) {
            copy_init(cb_recv);
            copy_tile(cb_recv, s * c + i, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    cb_pop_front(cb_recv, members * c);
    }
}
