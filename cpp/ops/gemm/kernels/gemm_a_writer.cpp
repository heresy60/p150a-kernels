// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Kohaku-TT 0.1.0 (https://github.com/KohakuBlueleaf/Kohaku-TT), aten/matmul/ktt_gemm/a_writer.cpp, Apache License 2.0, and modified. The original file has no copyright
// line. The changes are this project's, see LICENSE and NOTICE.

// X supply and output writer of the GEMM engine (RISCV_0, NoC 1). Follows the multicast order of Kohaku-TT ktt_gemm/a_writer.cpp (Apache-2.0).
// X is read by computing source tensor and tile number per segment: 0 concatenate, 1 merge heads, 2 K tile table.
// Output columns go to a different tensor per split. An output block is written after the first X of the next block has been passed on.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"

namespace {
    volatile tt_l1_ptr uint32_t* word(uint32_t addr) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    }
    constexpr uint32_t kMaxSeg = 4, kMaxSrc = 8, kMaxSplit = 8;
    struct Seg {
        uint32_t map, kt, kb, nk, cb, nsrc, heads, tt, dt, table;
        uint32_t addr[kMaxSrc], width[kMaxSrc], first[kMaxSrc];
    };
    struct Split {
        uint32_t addr, nt, first;
    };
}  // namespace

// Common: P Q (0 = no mix), Z address (0 = not saved), mt nt bm bn nbh nbw sh sw nseg nsplit, per split (address nt start), per segment (map kt kb nk cb nsrc heads tt dt),
// per source of that segment (address width start), and for map 2 a table of kt entries (source << 24 | K tile inside the source).
// Core: m0 n0 m_end n_end, multicast rectangle 4 + receiver count, sender x y.
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    const uint32_t mix_p = next(), mix_q = next(), z_addr = next();
    const uint32_t mt = next(), nt = next(), bm = next(), bn = next(), nbh = next(), nbw = next();
    const uint32_t sh = next(), sw = next(), nseg = next(), nsplit = next();
    Split split[kMaxSplit];
    for (uint32_t i = 0; i < nsplit; ++i) {
        split[i].addr = next(), split[i].nt = next(), split[i].first = next();
    }
    Seg seg[kMaxSeg];
    for (uint32_t s = 0; s < nseg; ++s) {
        Seg& g = seg[s];
        g.map = next(), g.kt = next(), g.kb = next(), g.nk = next(), g.cb = next(), g.nsrc = next();
        g.heads = next(), g.tt = next(), g.dt = next();
        for (uint32_t i = 0; i < g.nsrc; ++i) {
            g.addr[i] = next(), g.width[i] = next(), g.first[i] = next();
        }
        g.table = at;
        if (g.map == 2) {
            at += g.kt;
        }
    }
    const uint32_t m0 = get_arg_val<uint32_t>(0), n0 = get_arg_val<uint32_t>(1);
    const uint32_t m_end = get_arg_val<uint32_t>(2), n_end = get_arg_val<uint32_t>(3);
    const uint32_t sx = get_arg_val<uint32_t>(4), sy = get_arg_val<uint32_t>(5);
    const uint32_t ex = get_arg_val<uint32_t>(6), ey = get_arg_val<uint32_t>(7);
    const uint32_t receivers = get_arg_val<uint32_t>(8);
    const uint32_t from_x = get_arg_val<uint32_t>(9), from_y = get_arg_val<uint32_t>(10);
    const uint32_t ready = get_semaphore(0), valid = get_semaphore(1);

    constexpr uint32_t cb_out = 16;
    constexpr auto dram = TensorAccessorArgs<0>();
    const uint32_t out_tile = get_tile_size(cb_out), sub = sh * sw;

    const auto write_block = [&](uint32_t r0, uint32_t c0) {
        if (z_addr > 0) {  // Saves Z before the mix as is (row major)
            constexpr uint32_t cb_save = 30;
            const uint32_t tile = get_tile_size(cb_save);
            const auto z = TensorAccessor(dram, z_addr, tile);
            for (uint32_t i = 0; i < bm; ++i) {
                for (uint32_t j = 0; j < bn; j += sw) {
                    cb_wait_front(cb_save, sw);
                    const uint32_t src = get_read_ptr(cb_save);
                    for (uint32_t c = 0; c < sw; ++c) {
                        if (r0 + i < m_end && c0 + j + c < n_end) {
                            noc_async_write_page((r0 + i) * nt + c0 + j + c, z, src + c * tile);
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_save, sw);
                }
            }
        }
        // With a mix every group of Q rows produces P rows
        const uint32_t rows = mix_p ? bm / mix_q * mix_p : bm;
        const uint32_t m_end_out = mix_p ? m_end / mix_q * mix_p : m_end;
        r0 = mix_p ? r0 / mix_q * mix_p : r0;
        for (uint32_t i = 0; i < rows; i += sh) {
            for (uint32_t j = 0; j < bn; j += sw) {
                cb_wait_front(cb_out, sub);
                uint32_t src = get_read_ptr(cb_out);
                for (uint32_t r = 0; r < sh; ++r) {
                    const uint32_t row = r0 + i + r;
                    for (uint32_t c = 0; c < sw; ++c, src += out_tile) {
                        const uint32_t col = c0 + j + c;
                        if (row >= m_end_out || col >= n_end) {
                            continue;
                        }
                        uint32_t p = 0;
                        while (p + 1 < nsplit && col >= split[p + 1].first) {
                            ++p;
                        }
                        const auto out = TensorAccessor(dram, split[p].addr, out_tile);
                        noc_async_write_page(row * split[p].nt + col - split[p].first, out, src);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, sub);
            }
        }
    };

#ifdef SENDER
    *word(valid) = VALID;
#endif
    bool pending = false;
    uint32_t pr = 0, pc = 0;
    for (uint32_t bh = 0; bh < nbh; ++bh) {
        const uint32_t r0 = m0 + bh * bm;
        for (uint32_t bw = 0; bw < nbw; ++bw) {
            for (uint32_t s = 0; s < nseg; ++s) {
                const Seg& g = seg[s];
                const uint32_t block = bm * g.kb, tile = get_tile_size(g.cb);
                for (uint32_t kblk = 0; kblk < g.nk; ++kblk) {
                    cb_reserve_back(g.cb, block);
#ifdef SENDER
                    const uint32_t base = get_write_ptr(g.cb);
                    const uint32_t k0 = kblk * g.kb, k1 = k0 + g.kb < g.kt ? k0 + g.kb : g.kt;
                    for (uint32_t k = k0; k < k1; ++k) {
                        uint32_t src = 0, local = k;
                        if (g.map == 0) {
                            while (src + 1 < g.nsrc && k >= g.first[src + 1]) {
                                ++src;
                            }
                            local = k - g.first[src];
                        } else if (g.map == 2) {
                            const uint32_t e = get_common_arg_val<uint32_t>(g.table + k);
                            src = e >> 24, local = e & 0xffffff;
                        }
                        const auto a = TensorAccessor(dram, g.addr[src], tile);
                        for (uint32_t r = 0; r < bm && r0 + r < mt; ++r) {
                            const uint32_t row = r0 + r;
                            uint32_t page;
                            if (g.map == 1) {  // (b, k / Dt, t, k % Dt) of [B, H, T, D]
                                const uint32_t b = row / g.tt, t = row % g.tt;
                                page = ((b * g.heads + k / g.dt) * g.tt + t) * g.dt + k % g.dt;
                            } else {
                                page = row * g.width[src] + local;
                            }
                            noc_async_read_page(page, a, base + (r * g.kb + k - k0) * tile);
                        }
                    }
                    noc_async_read_barrier();
                    if (receivers > 0) {
                        noc_semaphore_wait(word(ready), receivers);
                        noc_semaphore_set(word(ready), 0);
                        noc_async_write_barrier();  // the multicast before must have arrived everywhere (hardware bug, see lokr_fused.cpp)
                        noc_async_write_multicast(
                            base, get_noc_multicast_addr(sx, sy, ex, ey, base), block * tile, receivers, true
                        );  // linked: data and signal reserve the path once
                        noc_async_writes_flushed();
                        noc_semaphore_set_multicast(
                            valid, get_noc_multicast_addr(sx, sy, ex, ey, valid), receivers
                        );
                    }
#else
                    noc_semaphore_set(word(valid), INVALID);
                    noc_semaphore_inc(get_noc_addr(from_x, from_y, ready), 1);
                    noc_semaphore_wait(word(valid), VALID);
                    (void)tile;
#endif
                    cb_push_back(g.cb, block);
                    if (pending) {
                        write_block(pr, pc);
                        pending = false;
                    }
                }
            }
            pending = true, pr = r0, pc = n0 + bw * bn;
        }
    }
    if (pending) {
        write_block(pr, pc);
    }
    (void)mt, (void)nt, (void)sx, (void)sy, (void)ex, (void)ey, (void)receivers, (void)from_x, (void)from_y;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
