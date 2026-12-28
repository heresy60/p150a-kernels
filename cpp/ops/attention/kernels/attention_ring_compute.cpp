// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The two lines above are those of tt-metal's relay_sdpa_bw_compute.cpp (tt-train, pull request #69796, commit 562a6022b3). Two short functions of this file are adapted from it and were
// modified: fence (there unpacker_fence, other buffer) and round_for_matrix_unit (there set_pack_round_10b_mant, other name). The rest of the file is this project's, see LICENSE and NOTICE.

// Ring attention backward, compute (precise mode). With e = exp(score - max) over the keys of a row:
//   P = e / sum(e),  T = g v^T,  m = sum(P T),  D = P (T - m),  dq = scale D k,  dk^T = scale q^T D,  dv^T = g^T P.
// ONE_LAP (ordinary mode): P = exp(s - lse) with lse from the forward and m = sum(g out) with its output, all products once, in bf16.
// Large scores: the matrix unit drops digits of both factors, so q k^T is made of three products, q_hi k_hi + q_lo k_hi + q k_lo, where hi is the factor rounded to bf16 and lo the exact rest in fp32.
// `both`: g v^T and the three gradients also take the rest of q, g, k and v. There the rest of q, g and v is rounded to bf16, and g v^T leaves out g_lo v_lo.
// Scores are always q k^T, never k q^T: below HiFi4 the matrix unit keeps other digits of the first factor than of the second.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "attention_ring.hpp"
#include "attention_ring_sfpu.hpp"

using namespace ring;

namespace {
    Plan p;
    uint32_t keys, sub;  // key tiles of this core, tiles of the width per register section

    // Register tiles of a score section
    constexpr uint32_t S = 0, T = 1;
#define VECTOR(FN, ...) \
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, (__VA_ARGS__), 0, 0, 0, VectorMode::None))); \
    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)))
    void vector_init() { MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(ckernel::sfpu::attention::power_init))); }
    void reciprocal_init() { MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(ckernel::sfpu::sfpu_reciprocal_init<false>))); }

    // Everything packed so far is in L1 before the next unpack.
    void fence() {
        cb_reserve_back(FENCE, 1);
        cb_push_back(FENCE, 1);
        cb_wait_front(FENCE, 1);
        cb_pop_front(FENCE, 1);
    }
    void push(uint32_t token) {
        cb_reserve_back(token, 1);
        cb_push_back(token, 1);
    }
    void take(uint32_t token) {
        cb_wait_front(token, 1);
        cb_pop_front(token, 1);
    }
    // D, and P of one lap, are read back with 11 significant bits. Rounded by the packer, not cut by the unpacker.
    void round_for_matrix_unit(bool on) {
        PACK(TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK));
        PACK(cfg_reg_rmw_tensix<PCK_DEST_RD_CTRL_Round_10b_mant_RMW>(on ? 1 : 0));
    }
    void copy_from(uint32_t cb) {
        reconfig_data_format_srca(cb);
        copy_init(cb);
    }

    // x -> its bf16 part and, if lo is given, the exact rest
    void halve(uint32_t in, uint32_t from, uint32_t hi, uint32_t lo, uint32_t to) {
        tile_regs_acquire();
        copy_tile(in, from, 0);
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, halves, (8), 0, 0, 0, VectorMode::RC)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(hi);
        pack_tile<true>(0, hi, to);
        if (lo) {
            pack_reconfig_data_format(lo);
            pack_tile<true>(1, lo, to);
        }
        tile_regs_release();
    }

    // Tiles [from, from + n) of a bf16 buffer as they are, to places `to` on
    void copy_tiles(uint32_t in, uint32_t from, uint32_t out, uint32_t to, uint32_t n) {
        for (uint32_t i = 0; i < n; i += sub) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < sub; ++j) {
                copy_tile(in, from + i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < sub; ++j) {
                pack_tile<true>(j, out, to + i + j);
            }
            tile_regs_release();
        }
    }
    void load_keys_once() {
        copy_from(KV_IN);
        pack_reconfig_data_format(K_HI);
        for (const uint32_t cb : {K_HI, V_HI}) {
            for (uint32_t b = 0; b < keys; ++b) {
                cb_wait_front(KV_IN, p.width);
                copy_tiles(KV_IN, 0, cb, b * p.stride(), p.width);
                cb_pop_front(KV_IN, p.width);
            }
        }
        fence();
    }

    void load_keys() {
        vector_init();
        copy_from(KV_IN);
        const uint32_t hi[2] = {K_HI, V_HI}, lo[2] = {K_LO, p.both ? uint32_t(V_LO) : 0};
        for (uint32_t i = 0; i < 2; ++i) {
            for (uint32_t b = 0; b < keys; ++b) {
                cb_wait_front(KV_IN, p.width);
                for (uint32_t d = 0; d < p.width; ++d) {
                    halve(KV_IN, d, hi[i], lo[i], b * p.width + d);
                }
                cb_pop_front(KV_IN, p.width);
            }
        }
        fence();
    }

    void transpose_rows(uint32_t from, uint32_t to, const Step& now) {
        const uint32_t base = now.slot * p.most_rows * p.width, stride = p.stride();
        reconfig_data_format_srca(from);
        transpose_init(from);
        pack_reconfig_data_format(to);
        for (uint32_t a = 0; a < now.rows; ++a) {
            for (uint32_t d = 0; d < p.width; ++d) {
                tile_regs_acquire();
                transpose_tile(from, (now.slot * p.most_rows + a) * stride + d, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, to, base + d * now.rows + a);
                tile_regs_release();
            }
        }
    }
    void load_packet_once(const Step& now) {
        vector_init();
        pack_reconfig_data_format(Q_HI);
        for (uint32_t a = 0; a < now.rows; ++a) {
            const uint32_t row = (now.slot * p.most_rows + a) * p.stride();
            tile_regs_acquire();
            copy_from(LSE);
            copy_tile(LSE, a, 3);
            copy_from(G_HI);
            for (uint32_t d = 0; d < p.width; ++d) {
                copy_tile(G_HI, row + d, 0);
                copy_tile(FORWARD, a * p.width + d, 1);
                if (d) {
                    VECTOR(add_products, false);
                } else {
                    VECTOR(add_products, true);
                }
            }
            VECTOR(extra_tiles, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, Q_HI, row + p.width);
            pack_tile<true>(1, Q_HI, row + p.width + 1);
            pack_tile<true>(2, G_HI, row + p.width);
            tile_regs_release();
        }
        fence();
        transpose_rows(Q_HI, Q_HI_T, now);
        transpose_rows(G_HI, G_HI_T, now);
        fence();
    }
    void load_packet(const Step& now) {
        const uint32_t base = now.slot * p.most_rows * p.width;
        vector_init();
        copy_from(Q_IN);
        for (uint32_t i = 0; i < now.rows * p.width; ++i) {
            halve(Q_IN, base + i, Q_HI, Q_LO, base + i);
        }
        copy_from(G_IN);
        for (uint32_t i = 0; i < now.rows * p.width; ++i) {
            halve(G_IN, i, G_HI, p.both ? uint32_t(G_LO) : 0, base + i);
        }
        fence();
        transpose_rows(Q_HI, Q_HI_T, now);
        transpose_rows(G_HI, G_HI_T, now);
        if (p.both) {
            transpose_rows(Q_LO, Q_LO_T, now);
            transpose_rows(G_LO, G_LO_T, now);
        }
        fence();
    }

    bool hides(uint32_t b) { return p.masked || b == p.last_key_tile(); }

    // Register S += q[a] k[b]^T, T += g[a] v[b]^T. Both laps call this and nothing else for the scores, so they get the same bits.
    void dot(uint32_t x, uint32_t y, uint32_t at_x, uint32_t at_y, uint32_t to) {
        for (uint32_t d = 0; d < p.width; ++d) {
            matmul_block(x, y, at_x + d, at_y + d, to, 1, 1, 1, 1);
        }
    }
    void scores(const Step& now, uint32_t a, uint32_t b) {
        const uint32_t row = (now.slot * p.most_rows + a) * p.width, key = b * p.width;
        // Small products first: every addition rounds to the digits of the sum so far, so what is added after q_hi k_hi loses its own. (Measured: no visible difference.)
        reconfig_data_format_srca(K_LO);
        reconfig_data_format_srcb(Q);
        matmul_block_init(Q, K_LO, 1, 1, 1, 1);
        dot(Q, K_LO, row, key, S);
        reconfig_data_format_srca(K_HI);
        dot(Q_LO, K_HI, row, key, S);
        reconfig_data_format_srcb(Q_HI);
        dot(Q_HI, K_HI, row, key, S);
        if (p.both) {
            dot(G_LO, V_HI, row, key, T);
            dot(G_HI, V_LO, row, key, T);
        }
        dot(G_HI, V_HI, row, key, T);
    }
#ifdef CHECK_LAPS
    void show_scores(const Step& now) {
        pack_reconfig_data_format(CHECK);
        for (uint32_t a = 0; a < now.rows; ++a) {
            for (uint32_t b = 0; b < keys; ++b) {
                tile_regs_acquire();
                scores(now, a, b);
                tile_regs_commit();
                cb_reserve_back(CHECK, 1);
                tile_regs_wait();
                pack_tile(S, CHECK);
                tile_regs_release();
                cb_push_back(CHECK, 1);
            }
        }
    }
#endif

    // Lap 0: maximum, sum of e and sum of e T over the keys of this core, merged with what the cores before found.
    void collect(const Step& now) {
        const uint32_t base = now.slot * p.most_rows;
        const bool first = now.turn == 0;
        vector_init();
        pack_reconfig_data_format(STATS);
        for (uint32_t a = 0; a < now.rows; ++a) {
            tile_regs_acquire();
            VECTOR(stats_begin, 0);
            for (uint32_t b = 0; b < keys; ++b) {
                if (hides(b)) {
                    copy_from(MASK);
                    copy_tile(MASK, b, 3);
                }
                scores(now, a, b);
                if (hides(b)) {
                    VECTOR(stats_add, true);
                } else {
                    VECTOR(stats_add, false);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(2, first ? STATS : LOCAL, first ? base + a : a);
            tile_regs_release();
        }
        if (first) {
            return;
        }
        fence();
        take(LATE);
        copy_from(STATS);
        for (uint32_t a = 0; a < now.rows; ++a) {
            tile_regs_acquire();
            copy_tile(LOCAL, a, 0);
            copy_tile(STATS, base + a, 1);
            VECTOR(stats_merge, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, STATS, base + a);
            tile_regs_release();
        }
    }
    void close(const Step& now) {
        const uint32_t base = now.slot * p.most_rows;
        reciprocal_init();
        copy_from(STATS);
        pack_reconfig_data_format(STATS);
        for (uint32_t a = 0; a < now.rows; ++a) {
            tile_regs_acquire();
            copy_tile(STATS, base + a, 0);
            VECTOR(stats_close, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, STATS, base + a);
            tile_regs_release();
        }
    }

    // Lap 1: P and D of this core's keys.
    void weights(const Step& now) {
        const uint32_t base = now.slot * p.most_rows;
        vector_init();
        for (uint32_t a = 0; a < now.rows; ++a) {
            for (uint32_t b = 0; b < keys; ++b) {
                tile_regs_acquire();
                copy_from(STATS);
                copy_tile(STATS, base + a, 2);
                if (hides(b)) {
                    copy_from(MASK);
                    copy_tile(MASK, b, 3);
                }
                scores(now, a, b);
                if (hides(b)) {
                    VECTOR(weights_of, true);
                } else {
                    VECTOR(weights_of, false);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(P);
                pack_tile<true>(S, P, a * keys + b);
                pack_tile<true>(2, P, p.most_rows * keys + a * keys + b);
                pack_reconfig_data_format(D);
                round_for_matrix_unit(true);
                pack_tile<true>(T, D, a * keys + b);
                tile_regs_release();
            }
        }
        round_for_matrix_unit(false);
    }

    // The same with one lap, for two rows of tiles at a time
    void weights_once(const Step& now) {
        vector_init();
        reconfig_data_format_srca(K_HI);
        reconfig_data_format_srcb(Q_HI);
        pack_reconfig_data_format(P);
        round_for_matrix_unit(true);
        for (uint32_t a = 0; a < now.rows; a += 2) {
            const uint32_t n = now.rows - a < 2 ? 1 : 2, row = (now.slot * p.most_rows + a) * p.stride();
            matmul_block_init(Q_HI, K_HI, 1, 1, n, p.stride());
            for (uint32_t b = 0; b < keys; ++b) {
                tile_regs_acquire();
                for (uint32_t d = 0; d < p.stride(); ++d) {
                    matmul_block(Q_HI, K_HI, row + d, b * p.stride() + d, 0, 1, 1, n, p.stride());
                }
                for (uint32_t d = 0; d < p.width + 1; ++d) {
                    matmul_block(G_HI, V_HI, row + d, b * p.stride() + d, 2, 1, 1, n, p.stride());
                }
                if (n == 2) {
                    VECTOR(weights_at_once, 2);
                } else {
                    VECTOR(weights_at_once, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, P, (a + i) * keys + b);
                    pack_tile<true>(2 + i, D, (a + i) * keys + b);
                }
                tile_regs_release();
            }
        }
        round_for_matrix_unit(false);
    }

    // dq[a] += sum over b of D[a, b] k[b]
    void add_rows(const Step& now) {
        reconfig_data_format_srca(K_HI);
        reconfig_data_format_srcb(D);
        matmul_block_init(D, K_HI, 0, sub, 1, keys);
        pack_reconfig_data_format(DQ);
        pack_reconfig_l1_acc(now.turn ? 1 : 0);
        for (uint32_t a = 0; a < now.rows; ++a) {
            for (uint32_t d = 0; d < p.width; d += sub) {
                tile_regs_acquire();
                for (uint32_t b = 0; b < keys; ++b) {
                    matmul_block(D, K_HI, a * keys + b, b * p.stride() + d, 0, 0, sub, 1, keys);
                }
                if (p.both) {
                    reconfig_data_format_srca(K_LO);
                    for (uint32_t b = 0; b < keys; ++b) {
                        matmul_block(D, K_LO, a * keys + b, b * p.width + d, 0, 0, sub, 1, keys);
                    }
                    reconfig_data_format_srca(K_HI);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < sub; ++i) {
                    pack_tile<true>(i, DQ, (now.slot * p.most_rows + a) * p.width + d + i);
                }
                tile_regs_release();
            }
        }
        pack_reconfig_l1_acc(0);
    }

    // to[b] += sum over a of x[a]^T table[a, b]: dk^T from q and D, dv^T from g and P. The table is the factor of which the matrix unit takes only 10 significant bits. That is enough
    // for dk, but the parts of dv can cancel (68 to 1 on a real input), and there it doubled the error. So P comes in two parts of 8 bits, the rest behind the first table.
    void add_columns(const Step& now, uint32_t hi, uint32_t lo, uint32_t table, uint32_t to, bool begins, bool in_parts = false) {
        const uint32_t base = now.slot * p.most_rows * p.width;
        reconfig_data_format_srca(table);
        reconfig_data_format_srcb(hi);
        matmul_block_init(hi, table, 0, 1, sub, now.rows);
        pack_reconfig_data_format(to);
        pack_reconfig_l1_acc(begins ? 0 : 1);
        for (uint32_t b = 0; b < keys; ++b) {
            for (uint32_t d = 0; d < p.width; d += sub) {
                tile_regs_acquire();
                for (uint32_t part = 0; part < (p.both ? 2u : 1u); ++part) {
                    for (uint32_t a = 0; a < now.rows; ++a) {
                        matmul_block(part ? lo : hi, table, base + d * now.rows + a, a * keys + b, 0, 0, 1, sub, now.rows);
                    }
                }
                if (in_parts) {
                    for (uint32_t a = 0; a < now.rows; ++a) {
                        matmul_block(hi, table, base + d * now.rows + a, (p.most_rows + a) * keys + b, 0, 0, 1, sub, now.rows);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < sub; ++i) {
                    pack_tile<true>(i, to, b * p.width + d + i);
                }
                tile_regs_release();
            }
        }
        pack_reconfig_l1_acc(0);
    }

    void write_rows(const Step& now) {
        fence();
        vector_init();
        copy_from(DQ);
        pack_reconfig_data_format(OUT);
        const uint32_t base = now.slot * p.most_rows * p.width;
        for (uint32_t i = 0; i < now.rows * p.width; i += sub) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < sub; ++j) {
                copy_tile(DQ, base + i + j, j);
            }
            if (sub == 4) {
                VECTOR(scale_tiles, 4);
            } else if (sub == 2) {
                VECTOR(scale_tiles, 2);
            } else {
                VECTOR(scale_tiles, 1);
            }
            tile_regs_commit();
            cb_reserve_back(OUT, sub);
            tile_regs_wait();
            for (uint32_t j = 0; j < sub; ++j) {
                pack_tile(j, OUT);
            }
            tile_regs_release();
            cb_push_back(OUT, sub);
        }
    }
    void write_columns(uint32_t from, bool scaled) {
        vector_init();
        reconfig_data_format_srca(from);
        transpose_init(from);
        for (uint32_t i = 0; i < keys * p.width; ++i) {
            tile_regs_acquire();
            transpose_tile(from, i, 0);
            if (scaled) {
                VECTOR(scale_tiles, 1);
            }
            tile_regs_commit();
            cb_reserve_back(OUT, 1);
            tile_regs_wait();
            pack_tile(0, OUT);
            tile_regs_release();
            cb_push_back(OUT, 1);
        }
    }
}  // namespace

void kernel_main() {
    p = Plan::read([](uint32_t i) { return get_common_arg_val<uint32_t>(i); }, [](uint32_t i) { return get_arg_val<uint32_t>(i); });
    keys = p.my_keys(), sub = p.width % 4 == 0 ? 4 : p.width % 2 == 0 ? 2 : 1;
    compute_kernel_hw_startup<SrcOrder::Reverse>(G_HI, V_HI, P);
    if constexpr (LAPS == 2) {
        cb_wait_front(MASK, p.most_keys);
    }
    const uint32_t steps = p.steps();
    for (uint32_t s = 0; s < steps; ++s) {
        const Step now(p, s);
        if (now.head_begins) {
            if constexpr (LAPS == 1) {
                load_keys_once();
            } else {
                load_keys();
            }
        }
        take(ARRIVED);
        if (now.home) {
            if constexpr (LAPS == 1) {
                load_packet_once(now);
            } else {
                load_packet(now);
            }
            push(READY);
        }
        if (now.lap == 1 && now.turn == 0) {
            take(LATE);
            close(now);
            push(READY);
            fence();
        }
#ifdef CHECK_LAPS
        show_scores(now);
#endif
        if (now.collects) {
            collect(now);
            push(SUMMED);
        } else {
            if constexpr (LAPS == 1) {
                weights_once(now);
            } else {
                weights(now);
            }
            fence();
            if (now.turn) {
                take(LATE);
            }
            add_rows(now);
            if (now.last) {
                write_rows(now);
            } else {
                push(SUMMED);
            }
            const bool begins = s % (p.head_steps() * p.share) == p.cores * (LAPS - 1);  // the first step for these keys that makes gradients
            add_columns(now, Q_HI_T, Q_LO_T, D, DK_T, begins);
            add_columns(now, G_HI_T, G_LO_T, P, DV_T, begins, LAPS == 2);
        }
        push(RELEASED);
        if (now.head_ends) {
            fence();
            pack_reconfig_data_format(OUT);
            write_columns(DK_T, true);
            write_columns(DV_T, false);
        }
    }
}
