// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Kohaku-TT 0.1.0 (https://github.com/KohakuBlueleaf/Kohaku-TT), aten/matmul/ktt_gemm/w_reader.cpp, Apache License 2.0, and modified. The original file has no copyright
// line. The changes are this project's, see LICENSE and NOTICE.

// W supply of the GEMM engine (RISCV_1, NoC 0). The top core of each column reads and multicasts down the column. Order of Kohaku-TT ktt_gemm/w_reader.cpp (Apache-2.0).
// Picks the weight tensor by the split an output column belongs to; a new segment also switches the set of weights.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "kron.hpp"
#include "hostdevcommon/common_values.hpp"

namespace {
    volatile tt_l1_ptr uint32_t* word(uint32_t addr) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    }
    constexpr uint32_t kMaxSeg = 4, kMaxSplit = 8;
}  // namespace

// Common: P Q, w1 address, transpose (P 0 = none; the top core builds the kron(w1, I32) tiles and hands them out once at the start), nt bn nbh nbw nseg nsplit w_nk, addend address (0 = none) bm sh sw, per split (nt start), per segment (kt kb nk cb, address per split).
// Core: n0, multicast rectangle 4 + receiver count, sender x y, m0 m_end n_end (used only for the addition).
// The addend (the base output of LoKr): each core puts only the tiles at its own output position into CB 26, in the order the output is produced (subblock order).
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    [[maybe_unused]] const uint32_t mix_p = next(), mix_q = next(), mix_addr = next(), mix_flip = next(), mix_tiles = mix_p * mix_q;
    const uint32_t nt = next(), bn = next(), nbh = next(), nbw = next(), nseg = next(), nsplit = next();
    const bool w_nk = next() != 0;
    const uint32_t add_addr = next(), bm = next(), sh = next(), sw = next();
    [[maybe_unused]] uint32_t width[kMaxSplit], first[kMaxSplit];
    for (uint32_t i = 0; i < nsplit; ++i) {
        width[i] = next(), first[i] = next();
    }
    [[maybe_unused]] uint32_t kts[kMaxSeg], kbs[kMaxSeg], nks[kMaxSeg], cbs[kMaxSeg], addr[kMaxSeg][kMaxSplit];
    for (uint32_t s = 0; s < nseg; ++s) {
        kts[s] = next(), kbs[s] = next(), nks[s] = next(), cbs[s] = next();
        for (uint32_t i = 0; i < nsplit; ++i) {
            addr[s][i] = next();
        }
    }
    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const uint32_t sx = get_arg_val<uint32_t>(1), sy = get_arg_val<uint32_t>(2);
    const uint32_t ex = get_arg_val<uint32_t>(3), ey = get_arg_val<uint32_t>(4);
    const uint32_t receivers = get_arg_val<uint32_t>(5);
    const uint32_t from_x = get_arg_val<uint32_t>(6), from_y = get_arg_val<uint32_t>(7);
    const uint32_t m0 = get_arg_val<uint32_t>(8), m_end = get_arg_val<uint32_t>(9), n_end = get_arg_val<uint32_t>(10);
    const uint32_t ready = get_semaphore(2), valid = get_semaphore(3);
    [[maybe_unused]] constexpr auto dram = TensorAccessorArgs<0>();

#ifdef SENDER
    *word(valid) = VALID;
#endif
    // Sends the prepared block to the other cores of this column (sender), or receives it
    const auto share = [&]([[maybe_unused]] uint32_t base, [[maybe_unused]] uint32_t bytes) {
#ifdef SENDER
        noc_async_read_barrier();
        if (receivers > 0) {
            noc_semaphore_wait(word(ready), receivers);
            noc_semaphore_set(word(ready), 0);
            noc_async_write_barrier();  // the multicast before must have arrived everywhere (hardware bug, see lokr_fused.cpp)
            noc_async_write_multicast(base, get_noc_multicast_addr(sx, sy, ex, ey, base), bytes, receivers, true);  // linked: data and signal reserve the path once
            noc_async_writes_flushed();
            noc_semaphore_set_multicast(valid, get_noc_multicast_addr(sx, sy, ex, ey, valid), receivers);
        }
#else
        noc_semaphore_set(word(valid), INVALID);
        noc_semaphore_inc(get_noc_addr(from_x, from_y, ready), 1);
        noc_semaphore_wait(word(valid), VALID);
#endif
    };
    if (mix_tiles > 0) {
        constexpr uint32_t cb_k = 28;
        const uint32_t tile = get_tile_size(cb_k);
        cb_reserve_back(cb_k, mix_tiles);
        const uint32_t base = get_write_ptr(cb_k);
#ifdef SENDER
        p150a::kron_tiles(TensorAccessor(dram, mix_addr, get_tile_size(31)), get_write_ptr(31), base, tile, mix_p, mix_q, mix_flip != 0);
#endif
        share(base, mix_tiles * tile);
        cb_push_back(cb_k, mix_tiles);
    }
    for (uint32_t blk = 0; blk < nbh * nbw; ++blk) {
        const uint32_t c0 = n0 + (blk % nbw) * bn;
        for (uint32_t s = 0; s < nseg; ++s) {
            const uint32_t kb = kbs[s], kt = kts[s], cb = cbs[s], block = kb * bn, tile = get_tile_size(cb);
            for (uint32_t kblk = 0; kblk < nks[s]; ++kblk) {
                cb_reserve_back(cb, block);
#ifdef SENDER
                const uint32_t base = get_write_ptr(cb);
                const uint32_t k0 = kblk * kb, kc = kt - k0 < kb ? kt - k0 : kb;
                uint32_t p = 0;
                for (uint32_t c = 0; c < bn && c0 + c < nt; ++c) {
                    const uint32_t col = c0 + c;
                    while (p + 1 < nsplit && col >= first[p + 1]) {
                        ++p;
                    }
                    const auto w = TensorAccessor(dram, addr[s][p], tile);
                    const uint32_t n = col - first[p];
                    for (uint32_t k = 0; k < kc; ++k) {
                        const uint32_t page = w_nk ? n * kt + k0 + k : (k0 + k) * width[p] + n;
                        noc_async_read_page(page, w, base + (k * bn + c) * tile);
                    }
                }
                share(base, block * tile);
#else
                share(0, 0);
                (void)tile, (void)kt;
#endif
                cb_push_back(cb, block);
            }
        }
        if (add_addr > 0) {
            constexpr uint32_t cb_base = 26;
            const uint32_t tile = get_tile_size(cb_base);
            const auto from = TensorAccessor(dram, add_addr, tile);
            const auto out_row = [&](uint32_t r) { return mix_p ? r / mix_q * mix_p : r; };  // With a mix, P rows per group of Q rows
            const uint32_t rows = out_row(bm), r0 = out_row(m0 + blk / nbw * bm), r_end = out_row(m_end);
            cb_reserve_back(cb_base, rows * bn);
            uint32_t to = get_write_ptr(cb_base);
            for (uint32_t i = 0; i < rows; i += sh) {
                for (uint32_t j = 0; j < bn; j += sw) {
                    for (uint32_t r = r0 + i; r < r0 + i + sh; ++r) {
                        for (uint32_t c = c0 + j; c < c0 + j + sw; ++c, to += tile) {
                            if (r < r_end && c < n_end) {
                                noc_async_read_page(r * nt + c, from, to);
                            }
                        }
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_base, rows * bn);
        }
    }
    (void)nt, (void)sx, (void)sy, (void)ex, (void)ey, (void)receivers, (void)from_x, (void)from_y, (void)w_nk;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
