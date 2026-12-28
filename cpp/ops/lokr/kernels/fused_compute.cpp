// Compute kernel of lokr_fused. Slice order: token group t, Q half, R block. dX is one accumulation in R order (the value of the previous block is reloaded into Dst), so it is bit-identical to the separate programs.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

// If w2t is stored as [S, R], dW2^T = X^T U, otherwise dW2 = U^T X: the operand order of the stock autograd (with HiFi2 the order changes the value). Transposes happen inside the core.
// Common: P Q Rt qh kb w sc w2-transposed first-supplier step suppliers members cr, dX subblock sh sw, dB subblock dh dw.  Core: own index, t count, active, own round count.
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    const uint32_t p_n = next(), q_n = next(), rt = next(), qh = next(), kb = next(), w = next(), sc = next(), w2_t = next();
    const uint32_t first_owner = next(), step = next(), owners = next(), members = next(), cr = next(), sh = next(), sw = next(), dh = next(), dw = next();
    const uint32_t me = get_arg_val<uint32_t>(0), tn = get_arg_val<uint32_t>(1), rounds = get_arg_val<uint32_t>(3);
    const bool active = get_arg_val<uint32_t>(2) != 0;
    const uint32_t kblks = rt / kb, halves = q_n / qh, chunks = tn * halves * kblks, chunk = qh * kb, tiles = w * rt, sub = sh * sw;
    constexpr uint32_t cb_g = 0, cb_x = 1, cb_t = 2, cb_b = 4, cb_k = 5, cb_own = 6, cb_u = 7, cb_ut = 8, cb_dx = 16, cb_db = 17, cb_mid = 24, cb_recv = 25, cb_part = 26;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_g, cb_own);
    cb_wait_front(cb_k, p_n * q_n);
    const auto use = [&](uint32_t in0, uint32_t in1, uint32_t flip, uint32_t ct, uint32_t r, uint32_t k) {
        reconfig_data_format_srca(in1);
        reconfig_data_format_srcb(in0);
        matmul_block_init(in0, in1, flip, ct, r, k);
    };
    const auto make = [&](uint32_t b) {
        const uint32_t q0 = b / kblks % halves * qh;
        use(cb_k, cb_g, 0, sc, 1, p_n);
        pack_reconfig_data_format(cb_own);
        pack_reconfig_l1_acc(0);
        cb_reserve_back(cb_own, chunk);
        for (uint32_t s = 0; s < kb; s += sc) {
            cb_wait_front(cb_g, p_n * sc);
            for (uint32_t q = 0; q < qh; ++q) {
                tile_regs_acquire();
                for (uint32_t p = 0; p < p_n; ++p) {
                    matmul_block(cb_k, cb_g, (q0 + q) * p_n + p, p * sc, 0, 0, sc, 1, p_n);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < sc; ++j) {
                    pack_tile<true>(j, cb_own, q * kb + s + j);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_g, p_n * sc);
        }
        cb_push_back(cb_own, chunk);
    };
    uint32_t mine = me >= first_owner && (me - first_owner) % step == 0 ? (me - first_owner) / step : chunks;
    if (mine < chunks) {
        make(mine);
    }
    if (active) {
        cb_wait_front(cb_b, tiles);
        cb_reserve_back(cb_part, tiles);
    }
    for (uint32_t b = 0; b < chunks; ++b) {
        const uint32_t kblk = b % kblks;
        if (active) {
            if (kblk == 0) {
                cb_wait_front(cb_x, qh * w);
            }
            if (kblk == 0 && w2_t) {  // X [qh, w] -> tile-transposed [w, qh]
                reconfig_data_format_srca(cb_x);
                transpose_init(cb_x);
                pack_reconfig_data_format(cb_t);
                pack_reconfig_l1_acc(0);
                for (uint32_t j = 0; j < w; ++j) {
                    for (uint32_t q = 0; q < qh; q += 4) {
                        const uint32_t m = qh - q < 4 ? qh - q : 4;
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < m; ++i) {
                            transpose_tile(cb_x, (q + i) * w + j, i);
                        }
                        tile_regs_commit();
                        cb_reserve_back(cb_t, m);
                        tile_regs_wait();
                        for (uint32_t i = 0; i < m; ++i) {
                            pack_tile(i, cb_t);
                        }
                        tile_regs_release();
                        cb_push_back(cb_t, m);
                    }
                }
                cb_pop_front(cb_x, qh * w);
                cb_wait_front(cb_t, qh * w);
            }
            cb_wait_front(cb_u, chunk);
            // dX = U B
            const uint32_t to = kblk == kblks - 1 ? cb_dx : cb_mid;
            use(cb_u, cb_b, w2_t, sw, sh, kb);
            pack_reconfig_data_format(to);
            pack_reconfig_l1_acc(0);
            for (uint32_t i = 0; i < qh; i += sh) {
                for (uint32_t j = 0; j < w; j += sw) {
                    tile_regs_acquire();
                    if (kblk > 0) {
                        reconfig_data_format_srca(cb_b, cb_mid);
                        copy_init(cb_mid);
                        cb_wait_front(cb_mid, sub);
                        copy_block(cb_mid, 0, 0, sub);
                        cb_pop_front(cb_mid, sub);
                        reconfig_data_format_srca(cb_mid, cb_b);
                        matmul_block_init(cb_u, cb_b, w2_t, sw, sh, kb);
                    }
                    for (uint32_t k = 0; k < kb; ++k) {
                        matmul_block(cb_u, cb_b, i * kb + k, (kblk * kb + k) * w + j, 0, w2_t, sw, sh, kb);
                    }
                    tile_regs_commit();
                    cb_reserve_back(to, sub);
                    tile_regs_wait();
                    for (uint32_t t = 0; t < sub; ++t) {
                        pack_tile(t, to);
                    }
                    tile_regs_release();
                    cb_push_back(to, sub);
                }
            }
            if (!w2_t) {  // dB [R, w] += U^T X. Slice of U [qh, kb] -> tile-transposed [kb, qh]
                reconfig_data_format_srca(cb_u);
                transpose_init(cb_u);
                pack_reconfig_data_format(cb_ut);
                for (uint32_t k = 0; k < kb; ++k) {
                    for (uint32_t q = 0; q < qh; q += 4) {
                        const uint32_t m = qh - q < 4 ? qh - q : 4;
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < m; ++i) {
                            transpose_tile(cb_u, (q + i) * kb + k, i);
                        }
                        tile_regs_commit();
                        cb_reserve_back(cb_ut, m);
                        tile_regs_wait();
                        for (uint32_t i = 0; i < m; ++i) {
                            pack_tile(i, cb_ut);
                        }
                        tile_regs_release();
                        cb_push_back(cb_ut, m);
                    }
                }
                cb_wait_front(cb_ut, chunk);
                use(cb_ut, cb_x, 0, dh, dw, qh);
                pack_reconfig_data_format(cb_part);
                pack_reconfig_l1_acc(b >= kblks ? 1 : 0);
                for (uint32_t i = 0; i < kb; i += dw) {
                    for (uint32_t j = 0; j < w; j += dh) {
                        tile_regs_acquire();
                        for (uint32_t q = 0; q < qh; ++q) {
                            matmul_block(cb_ut, cb_x, i * qh + q, q * w + j, 0, 0, dh, dw, qh);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t r = 0, t = 0; r < dw; ++r) {
                            for (uint32_t s = 0; s < dh; ++s, ++t) {
                                pack_tile<true>(t, cb_part, (kblk * kb + i + r) * w + j + s);
                            }
                        }
                        tile_regs_release();
                    }
                }
                pack_reconfig_l1_acc(0);
                cb_pop_front(cb_ut, chunk);
                if (kblk == kblks - 1) {
                    cb_pop_front(cb_x, qh * w);
                }
            } else {
            // dB^T [w, R] += X^T U
            use(cb_t, cb_u, 0, dw, dh, qh);
            pack_reconfig_data_format(cb_part);
            pack_reconfig_l1_acc(b >= kblks ? 1 : 0);
            for (uint32_t i = 0; i < w; i += dh) {
                for (uint32_t j = 0; j < kb; j += dw) {
                    tile_regs_acquire();
                    for (uint32_t q = 0; q < qh; ++q) {
                        matmul_block(cb_t, cb_u, i * qh + q, q * kb + j, 0, 0, dw, dh, qh);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t r = 0, t = 0; r < dh; ++r) {
                        for (uint32_t s = 0; s < dw; ++s, ++t) {
                            pack_tile<true>(t, cb_part, (i + r) * rt + kblk * kb + j + s);
                        }
                    }
                    tile_regs_release();
                }
            }
            pack_reconfig_l1_acc(0);
            if (kblk == kblks - 1) {
                cb_pop_front(cb_t, qh * w);
            }
            }
        } else {
            cb_wait_front(cb_u, chunk);
        }
        cb_pop_front(cb_u, chunk);
        if (b == mine) {
            mine += owners;
            if (mine < chunks) {
                make(mine);
            }
        }
    }
    if (!active) {
        return;
    }
    cb_push_back(cb_part, tiles);
    reconfig_data_format_srca(cb_recv);
    pack_reconfig_data_format(cb_db);
    for (uint32_t r = 0; r < rounds; ++r) {
        cb_wait_front(cb_recv, members * cr);
        for (uint32_t i = 0; i < cr; ++i) {
            tile_regs_acquire();
            copy_init(cb_recv);
            copy_tile(cb_recv, i, 0);
            for (uint32_t s = 1; s < members; ++s) {
                copy_init(cb_recv);
                copy_tile(cb_recv, s * cr + i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            cb_reserve_back(cb_db, 1);
            tile_regs_wait();
            pack_tile(0, cb_db);
            tile_regs_release();
            cb_push_back(cb_db, 1);
        }
        cb_pop_front(cb_recv, members * cr);
    }
}
