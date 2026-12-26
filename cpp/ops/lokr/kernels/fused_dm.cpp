// Data movement of lokr_fused. An owner inside the group builds each slice of U = kron(A, I)^T G and sends it to everyone over the NoC; each core uses it for both dX and dB and drops it (U never reaches DRAM).
// READER (RISCV_1): reads the B slices, the G of the U slices this core builds, and the X slices in exactly the order of the compute kernel, and at the end sends the dB partials to their owners.
// The other side (RISCV_0): sends and receives the U slices by multicast, writes dX, gathers and writes dB.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"

namespace {
    volatile tt_l1_ptr uint32_t* word(uint32_t a) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    }
}  // namespace

// Common: addresses of G X w1 w2 dX dB, P Q Rt St qh kb w sc, w2 stored transposed, group size n, first supplier, members (group count), c cr rounds, sh sw.
// Core: own index, t0 t-count, n0, active, group index, rectangle count, per rectangle (4 + receiver count), n group coordinates, member coordinates.
void kernel_main() {
    uint32_t at = 0;
    const auto next = [&] { return get_common_arg_val<uint32_t>(at++); };
    [[maybe_unused]] const uint32_t g_addr = next(), x_addr = next(), w1_addr = next(), w2_addr = next(), dx_addr = next(), db_addr = next();
    const uint32_t p_n = next(), q_n = next(), rt = next(), st = next(), qh = next(), kb = next(), w = next();
    [[maybe_unused]] const uint32_t sc = next(), w2_t = next();
    const uint32_t n = next(), first_owner = next(), members = next(), c = next(), cr = next(), rounds = next();
    [[maybe_unused]] const uint32_t sh = next(), sw = next();
    const uint32_t me = get_arg_val<uint32_t>(0), t0 = get_arg_val<uint32_t>(1), tn = get_arg_val<uint32_t>(2), n0 = get_arg_val<uint32_t>(3);
    const bool active = get_arg_val<uint32_t>(4) != 0;
    const uint32_t group = get_arg_val<uint32_t>(5), rects = get_arg_val<uint32_t>(6), coords = 7 + 5 * rects;
    const uint32_t kblks = rt / kb, halves = q_n / qh, chunks = tn * halves * kblks, owners = n - first_owner, chunk = qh * kb, tiles = w * rt;
    const auto member = [&](uint32_t o) { return get_arg_val<uint32_t>(coords + n + o); };
    constexpr auto dram = TensorAccessorArgs<0>();
    constexpr uint32_t cb_g = 0, cb_x = 1, cb_b = 4, cb_own = 6, cb_u = 7, cb_dx = 16, cb_db = 17, cb_recv = 25, cb_part = 26;
    const uint32_t arrived = get_semaphore(2), go = get_semaphore(3), part = get_tile_size(cb_part);
#ifdef READER
    if (active) {
        const uint32_t tile = get_tile_size(cb_b);
        const auto b = TensorAccessor(dram, w2_addr, tile);
        cb_reserve_back(cb_b, tiles);
        uint32_t to = get_write_ptr(cb_b);
        for (uint32_t k = 0; k < rt; ++k) {
            for (uint32_t j = 0; j < w; ++j, to += tile) {
                if (n0 + j < st) {
                    noc_async_read_page(w2_t ? (n0 + j) * rt + k : k * st + n0 + j, b, to);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_b, tiles);
    }
    const uint32_t g_tile = get_tile_size(cb_g), x_tile = get_tile_size(cb_x);
    const auto g = TensorAccessor(dram, g_addr, g_tile);
    const auto x = TensorAccessor(dram, x_addr, x_tile);
    const auto feed = [&](uint32_t b) {  // G [P, kb] for building slice b, sc columns at a time
        const uint32_t t = t0 + b / (halves * kblks), k0 = b % kblks * kb;
        for (uint32_t s = 0; s < kb; s += sc) {
            cb_reserve_back(cb_g, p_n * sc);
            uint32_t to = get_write_ptr(cb_g);
            for (uint32_t p = 0; p < p_n; ++p) {
                for (uint32_t j = 0; j < sc; ++j, to += g_tile) {
                    noc_async_read_page((t * p_n + p) * rt + k0 + s + j, g, to);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_g, p_n * sc);
        }
    };
    uint32_t mine = me >= first_owner ? me - first_owner : chunks;
    if (mine < chunks) {
        feed(mine);
    }
    for (uint32_t b = 0; b < chunks; ++b) {
        if (active && b % kblks == 0) {
            const uint32_t t = t0 + b / (halves * kblks), q0 = b / kblks % halves * qh;
            cb_reserve_back(cb_x, qh * w);
            uint32_t to = get_write_ptr(cb_x);
            for (uint32_t q = 0; q < qh; ++q) {
                for (uint32_t j = 0; j < w; ++j, to += x_tile) {
                    if (n0 + j < st) {
                        noc_async_read_page((t * q_n + q0 + q) * st + n0 + j, x, to);
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, qh * w);
        }
        if (b == mine) {
            mine += owners;
            if (mine < chunks) {
                feed(mine);
            }
        }
    }
    if (active) {
        cb_wait_front(cb_part, tiles);
        const uint32_t from = get_read_ptr(cb_part), recv = get_write_ptr(cb_recv);
        for (uint32_t r = 0, freed = 0; r < rounds; ++r) {
            noc_semaphore_wait_min(word(go), freed);
            for (uint32_t s = 0; s < members; ++s) {
                const uint32_t o = (group + s) % members, first = o * c + r * cr;
                if (first >= tiles) {
                    continue;
                }
                const uint32_t m = tiles - first < cr ? tiles - first : cr, xy = member(o);
                noc_async_write(from + first * part, get_noc_addr(xy >> 16, xy & 0xffff, recv + group * cr * part), m * part);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xffff, arrived), 1);
                ++freed;
            }
        }
        noc_async_atomic_barrier();
        cb_pop_front(cb_part, tiles);
    }
#else
    {
        constexpr uint32_t cb_k = 5, cb_w = 3;  // kron tiles are truncated to bf16: SrcB in HiFi2 only uses the top 7 mantissa bits, so the product is the same (bits checked on the card)
        const uint32_t tile = get_tile_size(cb_k), w_at = get_write_ptr(cb_w), k_at = get_write_ptr(cb_k);
        noc_async_read_page(0, TensorAccessor(dram, w1_addr, get_tile_size(cb_w)), w_at);
        cb_reserve_back(cb_k, p_n * q_n);
        for (uint32_t i = 0; i < tile / 4; ++i) {
            word(k_at)[i] = 0;
        }
        for (uint32_t i = 1; i < p_n * q_n; ++i) {
            noc_async_read(get_noc_addr(k_at), k_at + i * tile, tile);
        }
        noc_async_read_barrier();
        auto k = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(k_at);
        for (uint32_t q = 0; q < q_n; ++q) {
            for (uint32_t p = 0; p < p_n; ++p, k += tile / 2) {
                const uint16_t v = word(w_at)[(p / 16 * 2 + q / 16) * 256 + p % 16 * 16 + q % 16] >> 16;
                for (uint32_t i = 0; i < 16; ++i) {
                    k[i * 17] = v, k[768 + i * 17] = v;
                }
            }
        }
        cb_push_back(cb_k, p_n * q_n);
    }
    const uint32_t ready = get_semaphore(0), valid = get_semaphore(1), u_tile = get_tile_size(cb_u), dx_tile = get_tile_size(cb_dx);
    const auto dx = TensorAccessor(dram, dx_addr, dx_tile);
    const uint32_t sub = sh * sw, all_out = active ? tn * q_n * w : 0;
    uint32_t written = 0;
    // Keep draining dX while waiting: if the compute kernel blocks on its output it cannot pop U, and the whole group stops
    const auto drain = [&] {
        invalidate_l1_cache();
        if (written < all_out && cb_pages_available_at_front(cb_dx, sub)) {
            const uint32_t block = written / (qh * w), in = written % (qh * w) / sub;  // subblock order
            const uint32_t t = t0 + block / halves, q0 = block % halves * qh + in / (w / sw) * sh, j0 = in % (w / sw) * sw;
            uint32_t from = get_read_ptr(cb_dx);
            for (uint32_t r = 0; r < sh; ++r) {
                for (uint32_t s = 0; s < sw; ++s, from += dx_tile) {
                    if (n0 + j0 + s < st) {
                        noc_async_write_page((t * q_n + q0 + r) * st + n0 + j0 + s, dx, from);
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_dx, sub);
            written += sub;
        }
    };
    for (uint32_t b = 0; b < chunks; ++b) {
        const uint32_t owner = first_owner + b % owners;
        while (!cb_pages_reservable_at_back(cb_u, chunk)) {
            drain();
        }
        cb_reserve_back(cb_u, chunk);
        const uint32_t to = get_write_ptr(cb_u), bytes = chunk * u_tile;
        if (owner == me) {
            while (!cb_pages_available_at_front(cb_own, chunk)) {
                drain();
            }
            cb_wait_front(cb_own, chunk);
            const uint32_t from = get_read_ptr(cb_own);
            if (n > 1) {
                while (*word(ready) != n - 1) {
                    drain();
                }
                noc_semaphore_set(word(ready), 0);
                *word(valid) = VALID;
                for (uint32_t r = 0; r < rects; ++r) {
                    const uint32_t a = 7 + 5 * r, count = get_arg_val<uint32_t>(a + 4);
                    if (count == 0) {
                        continue;
                    }
                    const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1), x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
                    noc_async_write_multicast(from, get_noc_multicast_addr(x0, y0, x1, y1, to), bytes, count);
                    noc_async_writes_flushed();  // The data leaves this core before the signal does. The source (CB and valid) stays untouched until the barrier below
                    noc_semaphore_set_multicast(valid, get_noc_multicast_addr(x0, y0, x1, y1, valid), count);
                }
            }
            noc_async_write(from, get_noc_addr(to), bytes);  // multicast leaves out the sender, so this core's share is copied separately
            noc_async_write_barrier();
            cb_pop_front(cb_own, chunk);
        } else {
            noc_semaphore_set(word(valid), INVALID);
            const uint32_t xy = get_arg_val<uint32_t>(coords + owner);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xffff, ready), 1);
            while (*word(valid) != VALID) {
                drain();
            }
        }
        cb_push_back(cb_u, chunk);
    }
    while (written < all_out) {
        drain();
    }
    if (active) {
        const uint32_t tile = get_tile_size(cb_db);
        const auto db = TensorAccessor(dram, db_addr, tile);
        for (uint32_t r = 0; r < rounds && group * c + r * cr < tiles; ++r) {
            const uint32_t first = group * c + r * cr;
            noc_semaphore_wait_min(word(arrived), (r + 1) * members);
            cb_push_back(cb_recv, members * cr);
            for (uint32_t i = 0; i < cr; ++i) {
                cb_wait_front(cb_db, 1);
                const uint32_t id = first + i;
                const uint32_t col = n0 + (w2_t ? id / rt : id % w);
                if (id < tiles && col < st) {
                    noc_async_write_page(w2_t ? col * rt + id % rt : id / w * st + col, db, get_read_ptr(cb_db));
                    noc_async_writes_flushed();
                }
                cb_pop_front(cb_db, 1);
            }
            if (r + 1 < rounds) {
                cb_reserve_back(cb_recv, members * cr);
                for (uint32_t o = 0; o < members; ++o) {
                    const uint32_t xy = member(o);
                    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xffff, go), 1);
                }
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#endif
}
