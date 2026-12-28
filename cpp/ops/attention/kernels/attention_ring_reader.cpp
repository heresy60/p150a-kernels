// Ring attention backward, the packets: reads q and g of the packets that start here, passes every packet on to the next core, and tells the core before when a slot is free.
// Data is always confirmed (write barrier) before the signal that announces it. Each semaphore has one sender and counts events, so both sides only have to count alike.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "attention_ring.hpp"
#include "tile_edges.hpp"

using namespace ring;

namespace {
    Plan p;

    void push(uint32_t token) {
        cb_reserve_back(token, 1);
        cb_push_back(token, 1);
    }
    void take(uint32_t token) {
        cb_wait_front(token, 1);
        cb_pop_front(token, 1);
    }
    uint32_t slot_address(uint32_t cb, uint32_t slot, uint32_t tiles) {
        return get_write_ptr(cb) + slot * tiles * get_tile_size(cb);
    }

    struct Count {
        uint32_t id, seen = 0;
        void wait() { noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)), ++seen); }
    };

    void send(uint32_t cb, const Step& now, uint32_t per_row) {
        const uint32_t tiles = p.most_rows * per_row;
        const uint32_t to = slot_address(cb, 1 - now.slot, tiles);
        noc_async_write(slot_address(cb, now.slot, tiles), get_noc_addr(p.next >> 16, p.next & 0xffff, to), now.rows * per_row * get_tile_size(cb));
    }
    void confirm(uint32_t core, uint32_t semaphore) {
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(core >> 16, core & 0xffff, get_semaphore(semaphore)), 1);
    }

    // Starts the DRAM reads of a packet. Its slot is free: the step before the last one was released.
    template <typename Accessor>
    void load(const Accessor& g, const Accessor& q, const Accessor& forward, const Accessor& lse, const Step& at) {
        const uint32_t head = p.head * p.share + at.q, row = p.rows.start(at.packet), first = p.page(head, row, p.share), down = p.row_step(p.share);
        if constexpr (LAPS == 1) {
            const uint32_t tile = get_tile_size(Q_HI), wide = get_tile_size(LSE), slot = p.most_rows * p.stride();
            for (uint32_t a = 0; a < at.rows; ++a) {
                for (uint32_t d = 0; d < p.width; ++d) {
                    const uint32_t page = first + a * down + d, place = (a * p.stride() + d) * tile;
                    noc_async_read_page(page, q, slot_address(Q_HI, at.slot, slot) + place);
                    noc_async_read_page(page, g, slot_address(G_HI, at.slot, slot) + place);
                    noc_async_read_page(page, forward, get_write_ptr(FORWARD) + (a * p.width + d) * tile);
                }
                noc_async_read_page(head / 32 * p.tiles() + row + a, lse, get_write_ptr(LSE) + a * wide);  // [heads, tokens]
            }
        } else {
            const uint32_t tile = get_tile_size(Q);
            uint32_t to_q = slot_address(Q, at.slot, p.most_rows * p.width), to_g = get_write_ptr(G_IN);
            for (uint32_t a = 0; a < at.rows; ++a) {
                for (uint32_t d = 0; d < p.width; ++d, to_q += tile, to_g += tile) {
                    noc_async_read_page(first + a * down + d, q, to_q);
                    noc_async_read_page(first + a * down + d, g, to_g);
                }
            }
        }
    }
    // The numbers of 32 tokens stand in one row of the tile. Every one goes to the even columns of the left half of its own row, the first vector of the row. A row without a token gets 1e30: P = 0.
    void spread(uint32_t tile, uint32_t head, uint32_t tokens) {
        auto* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
        uint32_t value[32];
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 32; ++i) {
            value[i] = i < tokens ? w[(head % 32 / 16) * 512 + (i / 16) * 256 + (head % 16) * 16 + i % 16] : 0x7149f2ca;
        }
        for (uint32_t i = 0; i < 32; ++i) {
            auto* row = w + (i / 16) * 512 + (i % 16) * 16;
            for (uint32_t c = 0; c < 16; c += 2) {
                row[c] = value[i];
            }
        }
    }
    void finish_load(const Step& at) {
        noc_async_read_barrier();
        const bool shorter = p.length % 32 && at.packet == p.cores * p.rounds - 1;  // the last row of tiles has rows without a token
        if (shorter) {
            const uint32_t q = LAPS == 1 ? Q_HI : Q, g = LAPS == 1 ? G_HI : G_IN, tile = get_tile_size(q), skip = (at.rows - 1) * p.stride(), slot = p.most_rows * p.stride();
            for (uint32_t d = skip; d < skip + p.width; ++d) {
                clear_rows(slot_address(q, at.slot, slot) + d * tile, p.length % 32, tile);
                clear_rows((LAPS == 1 ? slot_address(g, at.slot, slot) : get_write_ptr(g)) + d * tile, p.length % 32, tile);
            }
        }
        if constexpr (LAPS == 1) {
            for (uint32_t a = 0; a < at.rows; ++a) {
                spread(get_write_ptr(LSE) + a * get_tile_size(LSE), p.head * p.share + at.q, shorter && a == at.rows - 1 ? p.length % 32 : 32);
            }
        }
    }
}  // namespace

void kernel_main() {
    p = Plan::read([](uint32_t i) { return get_common_arg_val<uint32_t>(i); }, [](uint32_t i) { return get_arg_val<uint32_t>(i); });
    constexpr auto dram = TensorAccessorArgs<0>();
    const uint32_t tile = get_tile_size(LAPS == 1 ? Q_HI : Q);
    const auto g = TensorAccessor(dram, p.address[0], tile), q = TensorAccessor(dram, p.address[1], tile);
    const auto forward = TensorAccessor(dram, p.address[8], tile), lse = TensorAccessor(dram, p.address[9], get_tile_size(LSE));
    const uint32_t steps = p.steps();
    Count early{EARLY_SEM}, late{LATE_SEM}, credit{CREDIT_SEM};
    if (steps) {
        load(g, q, forward, lse, Step(p, 0));
    }
    for (uint32_t s = 0; s < steps; ++s) {
        const Step now(p, s);
        if (now.home) {
            finish_load(now);
        } else {
            early.wait();
        }
        push(ARRIVED);
        if (s + 1 < steps && Step(p, s + 1).home) {
            load(g, q, forward, lse, Step(p, s + 1));
        }
        const bool closes = LAPS == 2 && now.lap == 1 && now.turn == 0;  // compute turns the collected sums into lse and m, and what is sent early holds them: this wait has to come first
        if (closes) {
            late.wait();
            push(LATE);
        }
        if (now.turn == 0) {
            take(READY);                                    // home: the packet is split and transposed; second lap: its statistics are closed
        }
        if (!now.last) {
            if (s >= 1) {
                credit.wait();
            }
            if constexpr (LAPS == 1) {
                send(Q_HI, now, p.stride());
                send(G_HI, now, p.stride());
                send(Q_HI_T, now, p.width);
                send(G_HI_T, now, p.width);
            } else {
                for (const uint32_t cb : {Q, Q_HI, Q_LO, G_HI, Q_HI_T, G_HI_T}) {
                    send(cb, now, p.width);
                }
                if (p.both) {
                    for (const uint32_t cb : {G_LO, Q_LO_T, G_LO_T}) {
                        send(cb, now, p.width);
                    }
                }
                if (!now.collects) {
                    send(STATS, now, 1);
                }
            }
            confirm(p.next, EARLY_SEM);
        }
        if (!now.home && !closes) {
            late.wait();
            push(LATE);
        }
        if (!now.last) {
            take(SUMMED);
            if (now.collects) {
                send(STATS, now, 1);
            } else {
                send(DQ, now, p.width);
            }
            confirm(p.next, LATE_SEM);
        }
        take(RELEASED);
        if (s + 2 < steps && !Step(p, s + 2).home) {
            noc_semaphore_inc(get_noc_addr(p.back >> 16, p.back & 0xffff, get_semaphore(CREDIT_SEM)), 1);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
