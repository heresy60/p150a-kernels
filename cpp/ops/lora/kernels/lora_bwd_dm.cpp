// Data movement of lora_bwd. Core (x, y) reads the dY tiles of token rows [m0, m0+pm) and N columns [n0, n0+pn) exactly once. The compute kernel builds the dH partials (gathered along the row) and
// the dB partials (gathered along the column) together, and a fixed owner core per output tile adds them in index order and writes. No partials in DRAM.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
    volatile tt_l1_ptr uint32_t* word(uint32_t a) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    }
}  // namespace

// Common: addresses of G H B dH dB, M N rt bm pm pn block-count, row members (columns) ch, column members (rows) cb, actual rows of cores, whether B is stored as [N, r].
// Core: m0 n0 x y, row member coordinates, column member coordinates.
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    [[maybe_unused]] const uint32_t g_addr = next(), h_addr = next(), b_addr = next(), dh_addr = next(), db_addr = next();
    const uint32_t m_n = next(), n_n = next(), rt = next();
    [[maybe_unused]] const uint32_t bm = next();
    const uint32_t pm = next(), pn = next();
    [[maybe_unused]] const uint32_t blocks = next();
    const uint32_t cols = next(), ch = next(), rows = next(), cb = next(), share = next(), nr = next();
    const uint32_t m0 = get_arg_val<uint32_t>(0), n0 = get_arg_val<uint32_t>(1), x = get_arg_val<uint32_t>(2), y = get_arg_val<uint32_t>(3);
    constexpr auto dram = TensorAccessorArgs<0>();
    constexpr uint32_t cb_g = 0, cb_h = 1, cb_b = 2, out_h = 16, out_b = 17, recv_h = 24, recv_b = 25, part_h = 26, part_b = 27;
    const uint32_t got_h = get_semaphore(0), got_b = get_semaphore(1);
#ifdef READER
    {
        const uint32_t tile = get_tile_size(cb_b);
        const auto b = TensorAccessor(dram, b_addr, tile);
        cb_reserve_back(cb_b, pn * rt);
        uint32_t to = get_write_ptr(cb_b);
        for (uint32_t n = n0; n < n0 + pn; ++n) {  // order [pn, rt]; the compute kernel transposes the tiles
            for (uint32_t r = 0; r < rt; ++r, to += tile) {
                if (n < n_n) {
                    noc_async_read_page(nr ? n * rt + r : r * n_n + n, b, to);
                } else {
                    for (uint32_t i = 0; i < tile / 4; ++i) {
                        word(to)[i] = 0;
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_b, pn * rt);
    }
    const uint32_t g_tile = get_tile_size(cb_g), h_tile = get_tile_size(cb_h);
    const auto g = TensorAccessor(dram, g_addr, g_tile);
    const auto h = TensorAccessor(dram, h_addr, h_tile);
    const auto fetch = [&](const auto& t, uint32_t page, uint32_t to, uint32_t bytes, bool real) {
        if (real) {
            noc_async_read_page(page, t, to);
        } else {
            for (uint32_t i = 0; i < bytes / 4; ++i) {
                word(to)[i] = 0;
            }
        }
    };
    for (uint32_t k = 0; k < blocks; ++k) {
        cb_reserve_back(cb_h, bm * rt);
        cb_reserve_back(cb_g, bm * pn);
        uint32_t to = get_write_ptr(cb_g), th = get_write_ptr(cb_h);
        for (uint32_t i = 0; i < bm; ++i) {
            const uint32_t m = m0 + k * bm + i;
            const bool real = k * bm + i < share && m < m_n;
            for (uint32_t r = 0; r < rt; ++r, th += h_tile) {
                fetch(h, m * rt + r, th, h_tile, real);
            }
            for (uint32_t n = n0; n < n0 + pn; ++n, to += g_tile) {
                fetch(g, m * n_n + n, to, g_tile, real && n < n_n);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_h, bm * rt);
        cb_push_back(cb_g, bm * pn);
    }
    // Pieces of the partials go to their owners: owner o holds [o * c, (o + 1) * c)
    const auto scatter = [&](uint32_t part, uint32_t recv, uint32_t sem, uint32_t tiles, uint32_t c, uint32_t me, uint32_t members, uint32_t arg) {
        cb_wait_front(part, tiles);
        const uint32_t tile = get_tile_size(part), from = get_read_ptr(part), to = get_write_ptr(recv);
        for (uint32_t s = 0; s < members; ++s) {
            const uint32_t o = (me + s) % members, first = o * c;
            if (first >= tiles) {
                continue;
            }
            const uint32_t n = tiles - first < c ? tiles - first : c, xy = get_arg_val<uint32_t>(arg + o);
            noc_async_write(from + first * tile, get_noc_addr(xy >> 16, xy & 0xffff, to + me * c * tile), n * tile);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xffff, sem), 1);
        }
        noc_async_atomic_barrier();
        cb_pop_front(part, tiles);
    };
    scatter(part_h, recv_h, got_h, pm * rt, ch, x, cols, 4);
    scatter(part_b, recv_b, got_b, pn * rt, cb, y, rows, 4 + cols);
#else
    const auto collect = [&](uint32_t recv, uint32_t out, uint32_t sem, uint32_t addr, uint32_t tiles, uint32_t c, uint32_t me, uint32_t members, bool is_h) {
        const uint32_t first = me * c;
        if (first >= tiles) {
            return;
        }
        noc_semaphore_wait_min(word(sem), members);
        cb_push_back(recv, members * c);
        const auto t = TensorAccessor(dram, addr, get_tile_size(out));
        for (uint32_t i = 0; i < c; ++i) {
            cb_wait_front(out, 1);
            const uint32_t id = first + i;
            const uint32_t m = m0 + id / rt, n = n0 + (nr ? id / rt : id % pn);
            if (id < tiles && (is_h ? id / rt < share && m < m_n : n < n_n)) {
                noc_async_write_page(is_h ? m * rt + id % rt : (nr ? n * rt + id % rt : id / pn * n_n + n), t, get_read_ptr(out));
                noc_async_writes_flushed();
            }
            cb_pop_front(out, 1);
        }
    };
    collect(recv_h, out_h, got_h, dh_addr, pm * rt, ch, x, cols, true);
    collect(recv_b, out_b, got_b, db_addr, pn * rt, cb, y, rows, false);
    noc_async_write_barrier();
#endif
}
