// Compute kernel of lora_bwd. With one dY block [bm, pn] held in the CB, it runs dH += dY B^T (dY in SrcB) and dB += H^T dY (dY in SrcA) back to back.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

// If B is stored as [N, r] (nr), it computes dB = dY^T H as [N, r]: the operand order of the autograd of the stock F.linear. dY is transposed inside the core.
// Common: rt bm pm pn block-count, row members ch, column members cb, subblocks hw (columns of dH) bh bw (dB).  Core: owns dH or not, owns dB or not.
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    const uint32_t rt = next(), bm = next(), pm = next(), pn = next(), blocks = next(), cols = next(), ch = next(), rows = next(), cb = next();
    const uint32_t hh = next(), hw = next(), bh = next(), bw = next(), nr = next();
    constexpr uint32_t cb_g = 0, cb_h = 1, cb_b = 2, cb_t = 3, out_h = 16, out_b = 17, recv_h = 24, recv_b = 25, part_h = 26, part_b = 27;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_g, cb_b, part_h);
    cb_wait_front(cb_b, pn * rt);
    cb_reserve_back(part_h, blocks * bm * rt);
    cb_reserve_back(part_b, pn * rt);
    for (uint32_t k = 0; k < blocks; ++k) {
        cb_wait_front(cb_h, bm * rt);
        if (!nr) {
        reconfig_data_format_srca(cb_h);
        transpose_init(cb_h);
        pack_reconfig_data_format(cb_t);
        cb_reserve_back(cb_t, bm * rt);
        for (uint32_t r = 0; r < rt; ++r) {  // [bm, rt] -> [rt, bm]
            for (uint32_t i = 0; i < bm; ++i) {
                tile_regs_acquire();
                transpose_tile(cb_h, i * rt + r, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_t, r * bm + i);
                tile_regs_release();
            }
        }
        cb_push_back(cb_t, bm * rt);
        cb_pop_front(cb_h, bm * rt);
        cb_wait_front(cb_t, bm * rt);
        }
        cb_wait_front(cb_g, bm * pn);
        reconfig_data_format_srca(cb_b);
        reconfig_data_format_srcb(cb_g);
        matmul_block_init(cb_g, cb_b, !nr, hw, hh, pn);
        pack_reconfig_data_format(part_h);
        for (uint32_t i = 0; i < bm; i += hh) {
            for (uint32_t j = 0; j < rt; j += hw) {
                tile_regs_acquire();
                for (uint32_t n = 0; n < pn; ++n) {
                    matmul_block(cb_g, cb_b, i * pn + n, n * rt + j, 0, !nr, hw, hh, pn);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0, t = 0; r < hh; ++r) {
                    for (uint32_t s = 0; s < hw; ++s, ++t) {
                        pack_tile<true>(t, part_h, (k * bm + i + r) * rt + j + s);
                    }
                }
                tile_regs_release();
            }
        }
        if (nr) {
            reconfig_data_format_srca(cb_g);
            transpose_init(cb_g);
            pack_reconfig_data_format(cb_t);
            for (uint32_t n = 0; n < pn; ++n) {  // [bm, pn] -> [pn, bm]
                tile_regs_acquire();
                for (uint32_t i = 0; i < bm; ++i) {
                    transpose_tile(cb_g, i * pn + n, i);
                }
                tile_regs_commit();
                cb_reserve_back(cb_t, bm);
                tile_regs_wait();
                for (uint32_t i = 0; i < bm; ++i) {
                    pack_tile(i, cb_t);
                }
                tile_regs_release();
                cb_push_back(cb_t, bm);
            }
            cb_wait_front(cb_t, bm * pn);
            reconfig_data_format_srca(cb_h);
            reconfig_data_format_srcb(cb_t);
            matmul_block_init(cb_t, cb_h, 0, bh, bw, bm);
            pack_reconfig_data_format(part_b);
            pack_reconfig_l1_acc(k > 0 ? 1 : 0);
            for (uint32_t i = 0; i < pn; i += bw) {
                for (uint32_t j = 0; j < rt; j += bh) {
                    tile_regs_acquire();
                    for (uint32_t m = 0; m < bm; ++m) {
                        matmul_block(cb_t, cb_h, i * bm + m, m * rt + j, 0, 0, bh, bw, bm);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t r = 0, t = 0; r < bw; ++r) {
                        for (uint32_t s = 0; s < bh; ++s, ++t) {
                            pack_tile<true>(t, part_b, (i + r) * rt + j + s);
                        }
                    }
                    tile_regs_release();
                }
            }
            pack_reconfig_l1_acc(0);
            cb_pop_front(cb_t, bm * pn);
            cb_pop_front(cb_h, bm * rt);
            cb_pop_front(cb_g, bm * pn);
            continue;
        }
        reconfig_data_format_srca(cb_g);
        reconfig_data_format_srcb(cb_t);
        matmul_block_init(cb_t, cb_g, 0, bw, bh, bm);
        pack_reconfig_data_format(part_b);
        pack_reconfig_l1_acc(k > 0 ? 1 : 0);
        for (uint32_t i = 0; i < rt; i += bh) {
            for (uint32_t j = 0; j < pn; j += bw) {
                tile_regs_acquire();
                for (uint32_t m = 0; m < bm; ++m) {
                    matmul_block(cb_t, cb_g, i * bm + m, m * pn + j, 0, 0, bw, bh, bm);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0, t = 0; r < bh; ++r) {
                    for (uint32_t s = 0; s < bw; ++s, ++t) {
                        pack_tile<true>(t, part_b, (i + r) * pn + j + s);
                    }
                }
                tile_regs_release();
            }
        }
        pack_reconfig_l1_acc(0);
        cb_pop_front(cb_t, bm * rt);
        cb_pop_front(cb_g, bm * pn);
    }
    cb_push_back(part_h, blocks * bm * rt);
    cb_push_back(part_b, pn * rt);
    const auto reduce = [&](uint32_t recv, uint32_t out, uint32_t members, uint32_t c) {
        cb_wait_front(recv, members * c);
        reconfig_data_format_srca(recv);
        pack_reconfig_data_format(out);
        for (uint32_t i = 0; i < c; ++i) {
            tile_regs_acquire();
            copy_init(recv);
            copy_tile(recv, i, 0);
            for (uint32_t s = 1; s < members; ++s) {
                copy_init(recv);
                copy_tile(recv, s * c + i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            cb_reserve_back(out, 1);
            tile_regs_wait();
            pack_tile(0, out);
            tile_regs_release();
            cb_push_back(out, 1);
        }
        cb_pop_front(recv, members * c);
    };
    if (get_arg_val<uint32_t>(0)) {
        reduce(recv_h, out_h, cols, ch);
    }
    if (get_arg_val<uint32_t>(1)) {
        reduce(recv_b, out_b, rows, cb);
    }
    (void)pm;
}
