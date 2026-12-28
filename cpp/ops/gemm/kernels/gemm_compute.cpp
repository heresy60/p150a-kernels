// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Kohaku-TT 0.1.0 (https://github.com/KohakuBlueleaf/Kohaku-TT), aten/matmul/ktt_gemm/compute.cpp, Apache License 2.0, and modified. The original file has no copyright
// line. The changes are this project's, see LICENSE and NOTICE.

// Compute kernel of the GEMM engine. The packer adds the K block products into fp32 partials in CB 24, and the last K block takes them out and packs: same accumulation
// order as Kohaku-TT ktt_gemm/compute.cpp (Apache-2.0), so the same kb gives the same values.
// mix: keeps the product Z in L1 (CB 29), multiplies it from the left by the kron(A, I32) tiles (CB 28, P x Q tiles) and writes the output directly (the small LoKr factor). sh = 1, so Z is row major.
// add (LoKr with a base output): rounds the result to bf16 in L1 (CB 27) and adds it to the base output (CB 26). Same FPU addition and operand order as the stock add(base, adapter).
// With several segments each one accumulates on its own, rounds to the format of the stock operations (CB 20+s), and they are added in order. direct joins all segments in one accumulation.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace {
    constexpr uint32_t cb_out = 16, cb_part = 24, cb_base = 26, cb_delta = 27, cb_k = 28, cb_z = 29, cb_save = 30, kMaxSeg = 4;
    struct Seg {
        uint32_t a, w, kb, nk, kb_last, rounded;
    };
    Seg seg[kMaxSeg];
    uint32_t bm, bn, sh, sw, transpose;

    void use(const Seg& g) {
        reconfig_data_format_srca(g.w);
        reconfig_data_format_srcb(g.a);
        matmul_block_init(g.a, g.w, transpose, sw, sh, g.kb);
    }

    // Accumulates the products of segments [s0, s1) together and packs into `target`.
    void product(uint32_t s0, uint32_t s1, uint32_t target, bool save = false) {
        const uint32_t sub = sh * sw, tiles = bm * bn;
        uint32_t total = 0, done = 0;
        for (uint32_t s = s0; s < s1; ++s) {
            total += seg[s].nk;
        }
        pack_reconfig_data_format(total > 1 ? cb_part : target);
        for (uint32_t s = s0; s < s1; ++s) {
            const Seg& g = seg[s];
            use(g);
            const uint32_t a_block = bm * g.kb, w_block = g.kb * bn;
            for (uint32_t kblk = 0; kblk < g.nk; ++kblk, ++done) {
                const bool last = done == total - 1;
                const uint32_t inner = kblk == g.nk - 1 ? g.kb_last : g.kb;
                cb_wait_front(g.a, a_block);
                cb_wait_front(g.w, w_block);
                for (uint32_t i = 0; i < bm; i += sh) {
                    for (uint32_t j = 0; j < bn; j += sw) {
                        tile_regs_acquire();
                        if (last && total > 1) {
                            reconfig_data_format_srca(g.w, cb_part);
                            copy_init(cb_part);
                            cb_wait_front(cb_part, sub);
                            copy_block(cb_part, 0, 0, sub);
                            cb_pop_front(cb_part, sub);
                            reconfig_data_format_srca(cb_part, g.w);
                            matmul_block_init(g.a, g.w, transpose, sw, sh, g.kb);
                        }
                        uint32_t ai = i * g.kb, wi = j;
                        for (uint32_t k = 0; k < inner; ++k, ++ai, wi += bn) {
                            matmul_block(g.a, g.w, ai, wi, 0, transpose, sw, sh, g.kb);
                        }
                        tile_regs_commit();
                        const uint32_t to = last ? target : cb_part;
                        cb_reserve_back(to, sub);
                        tile_regs_wait();
                        if (last) {
                            if (total > 1) {
                                pack_reconfig_data_format(target);
                                pack_reconfig_l1_acc(0);
                            }
                        } else {
                            pack_reconfig_l1_acc(done > 0 ? 1 : 0);
                        }
                        for (uint32_t t = 0; t < sub; ++t) {
                            pack_tile(t, to);
                        }
                        if (last && save) {  // When Z is kept for training: packs the same register once more
                            cb_reserve_back(cb_save, sub);
                            for (uint32_t t = 0; t < sub; ++t) {
                                pack_tile(t, cb_save);
                            }
                            cb_push_back(cb_save, sub);
                        }
                        tile_regs_release();
                        cb_push_back(to, sub);
                    }
                }
                if (!last && done + 2 < total) {
                    cb_wait_front(cb_part, tiles);
                    cb_pop_front(cb_part, tiles);
                }
                cb_pop_front(g.a, a_block);
                cb_pop_front(g.w, w_block);
            }
        }
        pack_reconfig_l1_acc(0);
    }

    // out[g, p] = sum_q k[p, q] Z[g, q]. Same operand order and accumulation (inside Dst, in q order) as the stock bmm(k, Z).
    void mix(uint32_t p_tiles, uint32_t q_tiles, uint32_t target) {
        const uint32_t tiles = bm * bn;
        cb_wait_front(cb_z, tiles);
        reconfig_data_format_srca(cb_z);
        reconfig_data_format_srcb(cb_k);
        pack_reconfig_data_format(target);
        matmul_block_init(cb_k, cb_z, 0, sw, 1, q_tiles);
        for (uint32_t row = 0; row < bm; row += q_tiles) {
            for (uint32_t p = 0; p < p_tiles; ++p) {
                for (uint32_t j = 0; j < bn; j += sw) {
                    tile_regs_acquire();
                    for (uint32_t q = 0; q < q_tiles; ++q) {
                        matmul_block(cb_k, cb_z, p * q_tiles + q, (row + q) * bn + j, 0, 0, sw, 1, q_tiles);
                    }
                    tile_regs_commit();
                    cb_reserve_back(target, sw);
                    tile_regs_wait();
                    for (uint32_t t = 0; t < sw; ++t) {
                        pack_tile(t, target);
                    }
                    tile_regs_release();
                    cb_push_back(target, sw);
                }
            }
        }
        cb_pop_front(cb_z, tiles);
    }

    // CB 26 + CB 27 -> output. A subblock never exceeds 4 tiles, so it is added at once.
    void add_base(uint32_t tiles) {
        const uint32_t sub = sh * sw;
        pack_reconfig_data_format(cb_out);
        reconfig_data_format(cb_base, cb_delta);
        add_init(cb_base, cb_delta);
        for (uint32_t t = 0; t < tiles; t += sub) {
            cb_wait_front(cb_base, sub);
            cb_wait_front(cb_delta, sub);
            tile_regs_acquire();
            for (uint32_t j = 0; j < sub; ++j) {
                add_tiles(cb_base, cb_delta, j, j, j);
            }
            tile_regs_commit();
            cb_pop_front(cb_base, sub);
            cb_pop_front(cb_delta, sub);
            cb_reserve_back(cb_out, sub);
            tile_regs_wait();
            for (uint32_t j = 0; j < sub; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, sub);
        }
    }
}  // namespace

// Common: bm bn block-count sh sw transpose nseg direct P Q (0 = no mix) save add, per segment (a w kb nk kb_last rounding-CB).
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    bm = next(), bn = next();
    const uint32_t blocks = next();
    sh = next(), sw = next(), transpose = next();
    const uint32_t nseg = next();
    const bool direct = next() != 0;
    const uint32_t mix_p = next(), mix_q = next();
    const bool save = next() != 0, add = next() != 0;
    const uint32_t last_cb = add ? cb_delta : cb_out;
    for (uint32_t s = 0; s < nseg; ++s) {
        seg[s] = {next(), next(), next(), next(), next(), next()};
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(seg[0].a, seg[0].w, cb_out);
    const uint32_t tiles = bm * bn;
    for (uint32_t blk = 0; blk < blocks; ++blk) {
        if (mix_p > 0) {
            if (blk == 0) {
                cb_wait_front(cb_k, mix_p * mix_q);
            }
            product(0, nseg, cb_z, save);
            mix(mix_p, mix_q, last_cb);
            if (add) {
                add_base(bm / mix_q * mix_p * bn);
            }
            continue;
        }
        if (nseg == 1 || direct) {
            product(0, nseg, last_cb);
            if (add) {
                add_base(tiles);
            }
            continue;
        }
        for (uint32_t s = 0; s < nseg; ++s) {
            product(s, s + 1, seg[s].rounded);
        }
        // The addition. The output buffer is reserved and pushed only in the unit of the writer (sh * sw): any other unit goes out of step at the end of the buffer.
        const uint32_t sub = sh * sw;
        pack_reconfig_data_format(cb_out);
#ifdef FPU_ADD
        // bf16 + bf16: the same FPU addition as the stock TT-NN add. Its last digit is less accurate than an SFPU addition, but the value matches the stock one.
        constexpr uint32_t chunk = 4;
        reconfig_data_format(seg[0].rounded, seg[1].rounded);
        add_init(seg[0].rounded, seg[1].rounded);
#else
        constexpr uint32_t chunk = 2;
#endif
        for (uint32_t t = 0; t < tiles; t += sub) {
            cb_reserve_back(cb_out, sub);
            for (uint32_t u = 0; u < sub; u += chunk) {
                const uint32_t n = sub - u < chunk ? sub - u : chunk;
                tile_regs_acquire();
#ifdef FPU_ADD
                cb_wait_front(seg[0].rounded, n);
                cb_wait_front(seg[1].rounded, n);
                for (uint32_t j = 0; j < n; ++j) {
                    add_tiles(seg[0].rounded, seg[1].rounded, j, j, j);
                }
                cb_pop_front(seg[0].rounded, n);
                cb_pop_front(seg[1].rounded, n);
#else
                for (uint32_t s = 0; s < nseg; ++s) {
                    const uint32_t cb = seg[s].rounded;
                    cb_wait_front(cb, n);
                    reconfig_data_format_srca(cb);
                    copy_init(cb);
                    for (uint32_t j = 0; j < n; ++j) {
                        copy_tile(cb, j, (s > 0 ? n : 0) + j);
                    }
                    if (s > 0) {
                        add_binary_tile_init();
                        for (uint32_t j = 0; j < n; ++j) {
                            add_binary_tile(j, n + j, j);
                        }
                    }
                    cb_pop_front(cb, n);
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(j, cb_out);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, sub);
        }
    }
}
