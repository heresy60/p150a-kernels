// Data movement of the product that reduces the long axis, C[M, N] = sum_k A[k, m]^T B[k, n]. A_SIDE (RISCV_0, NoC 1) supplies A (row multicast), waits for the gather and writes the output.
// The other side (RISCV_1) reads B and, once the partials are done, sends each piece straight to its owner core (without DRAM).
// kind 0: A tile k * M + m, B tile k * N + n.  kind 1: k = (group g, column r), A ((g * M + m) * K2 + r), B ((g * N + n) * K2 + r).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"

namespace {
    volatile tt_l1_ptr uint32_t* word(uint32_t a) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    }
    // Zero tiles of one block. Written word by word, the padding of the last row of cores took longer than its share of the product, so only the first one is written and the NoC copies it.
    // One object per block: the compute kernel frees the tiles afterwards. The caller waits with noc_async_read_barrier before it pushes the block.
    struct Zeros {
        uint32_t from = 0;
        void fill(uint32_t to, uint32_t bytes) {
            if (from) {
                noc_async_read(get_noc_addr(from), to, bytes);
                return;
            }
            for (uint32_t i = 0; i < bytes / 4; ++i) {
                word(to)[i] = 0;
            }
            from = to;
        }
    };
}  // namespace

// The gather runs in rounds (receive buffer = members * cr tiles). When the owner has emptied a round it tells everyone, and only then do the senders send the next round.
// Common: addresses of A, B, output, M N kind K2 kb block-count bn, piece size c, member count, cr per round, round count, (for whole: member coordinates x << 16 | y).
// Core: k0 k_end n0 own-index, multicast rectangle 4 + receiver count, sender x y, (per column: member coordinates).
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    [[maybe_unused]] const uint32_t a_addr = next(), b_addr = next(), out_addr = next();
    const uint32_t m_n = next(), n_n = next(), kind = next(), k2 = next(), kb = next(), blocks = next(), bn = next(), c = next(), members = next(), cr = next(), rounds = next();
    const uint32_t k0 = get_arg_val<uint32_t>(0), k_end = get_arg_val<uint32_t>(1), n0 = get_arg_val<uint32_t>(2), me = get_arg_val<uint32_t>(3);
    constexpr auto dram = TensorAccessorArgs<0>();
    const uint32_t arrived = get_semaphore(2), go = get_semaphore(3), tiles = m_n * bn;
    const auto member = [&](uint32_t o) {
#ifdef WHOLE
        return get_common_arg_val<uint32_t>(at + o);
#else
        return get_arg_val<uint32_t>(11 + o);
#endif
    };
    constexpr uint32_t cb_part = 24, cb_recv = 25, cb_out = 16;
#ifdef A_SIDE
    constexpr uint32_t cb = 0;
    const uint32_t tile = get_tile_size(cb), block = m_n * kb;
    const uint32_t ready = get_semaphore(0), valid = get_semaphore(1);
    const uint32_t receivers = get_arg_val<uint32_t>(8);
#ifdef SENDER
    const auto a = TensorAccessor(dram, a_addr, tile);
    const uint32_t sx = get_arg_val<uint32_t>(4), sy = get_arg_val<uint32_t>(5), ex = get_arg_val<uint32_t>(6), ey = get_arg_val<uint32_t>(7);
    *word(valid) = VALID;
#else
    const uint32_t from_x = get_arg_val<uint32_t>(9), from_y = get_arg_val<uint32_t>(10);
#endif
    for (uint32_t b = 0; b < blocks; ++b) {
        cb_reserve_back(cb, block);
#ifdef SENDER
        const uint32_t base = get_write_ptr(cb);
        uint32_t to = base;
        Zeros zeros;
        for (uint32_t m = 0; m < m_n; ++m) {
            for (uint32_t i = 0; i < kb; ++i, to += tile) {
                const uint32_t k = k0 + b * kb + i;
                if (k >= k_end) {
                    zeros.fill(to, tile);
                } else {
                    noc_async_read_page(kind ? (k / k2 * m_n + m) * k2 + k % k2 : k * m_n + m, a, to);
                }
            }
        }
        noc_async_read_barrier();
        if (receivers > 0) {
            noc_semaphore_wait(word(ready), receivers);
            noc_semaphore_set(word(ready), 0);
            noc_async_write_barrier();  // the multicast before must have arrived everywhere (hardware bug, see lokr_fused.cpp)
            noc_async_write_multicast(base, get_noc_multicast_addr(sx, sy, ex, ey, base), block * tile, receivers, true);  // linked: data and signal reserve the path once
            noc_async_writes_flushed();
            noc_semaphore_set_multicast(valid, get_noc_multicast_addr(sx, sy, ex, ey, valid), receivers);
        }
#else
        noc_semaphore_set(word(valid), INVALID);
        noc_semaphore_inc(get_noc_addr(from_x, from_y, ready), 1);
        noc_semaphore_wait(word(valid), VALID);
#endif
        cb_push_back(cb, block);
    }
    const uint32_t out_tile = get_tile_size(cb_out);
    const auto out = TensorAccessor(dram, out_addr, out_tile);
    for (uint32_t r = 0; r < rounds && me * c + r * cr < tiles; ++r) {
        const uint32_t first = me * c + r * cr;
        noc_semaphore_wait_min(word(arrived), (r + 1) * members);
        cb_push_back(cb_recv, members * cr);
        for (uint32_t i = 0; i < cr; ++i) {
            cb_wait_front(cb_out, 1);
            const uint32_t id = first + i, n = n0 + id % bn;
            if (id < tiles && n < n_n) {
                noc_async_write_page(id / bn * n_n + n, out, get_read_ptr(cb_out));
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_out, 1);
        }
        if (r + 1 < rounds) {
            cb_reserve_back(cb_recv, members * cr);  // the compute kernel has read and popped everything
            for (uint32_t o = 0; o < members; ++o) {
                const uint32_t xy = member(o);
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xffff, go), 1);
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#else
    constexpr uint32_t cb = 1;
    const uint32_t tile = get_tile_size(cb), block = kb * bn;
    const auto b_in = TensorAccessor(dram, b_addr, tile);
    for (uint32_t b = 0; b < blocks; ++b) {
        cb_reserve_back(cb, block);
        uint32_t to = get_write_ptr(cb);
        Zeros zeros;
        for (uint32_t i = 0; i < kb; ++i) {
            const uint32_t k = k0 + b * kb + i;
            for (uint32_t j = 0; j < bn; ++j, to += tile) {
                const uint32_t n = n0 + j;
                if (k >= k_end || n >= n_n) {
                    zeros.fill(to, tile);
                } else {
                    noc_async_read_page(kind ? (k / k2 * n_n + n) * k2 + k % k2 : k * n_n + n, b_in, to);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb, block);
    }
    cb_wait_front(cb_part, tiles);
    const uint32_t part = get_tile_size(cb_part), from = get_read_ptr(cb_part), recv = get_write_ptr(cb_recv);
    for (uint32_t r = 0, freed = 0; r < rounds; ++r) {
        noc_semaphore_wait_min(word(go), freed);
        for (uint32_t s = 0; s < members; ++s) {
            const uint32_t o = (me + s) % members, first = o * c + r * cr;  // staggered so that not everyone sends to the same owner first
            if (first >= tiles) {
                continue;
            }
            const uint32_t n = tiles - first < cr ? tiles - first : cr, xy = member(o);
            noc_async_write(from + first * part, get_noc_addr(xy >> 16, xy & 0xffff, recv + me * cr * part), n * part);
            noc_async_write_barrier();  // signal only after the data has arrived
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xffff, arrived), 1);
            ++freed;
        }
    }
    noc_async_atomic_barrier();
    cb_pop_front(cb_part, tiles);
#endif
}
