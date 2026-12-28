// Ring attention backward, the keys: streams k and v of one head after the other into the core, and writes dq of the packets that end here and dk, dv of the head.
// It takes everything in the order in which compute makes it, so it never waits for anything but compute and DRAM.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "attention_ring.hpp"
#include "tile_edges.hpp"

using namespace ring;

namespace {
    Plan p;

    // One bf16 tile per key tile: in every row the number that is added to the scores of these keys. A place behind the last token gets the same number as a hidden key.
    template <typename Accessor>
    void make_mask(const Accessor& mask) {
        constexpr uint16_t hidden = 0xf14a;  // -1e30
        const uint32_t tile = get_tile_size(MASK), base = get_write_ptr(MASK), first = p.keys.start(p.me);
        if (p.masked) {
            for (uint32_t b = 0; b < p.my_keys(); ++b) {
                noc_async_read_page(first + b, mask, base + b * tile);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        for (uint32_t b = 0; b < p.my_keys(); ++b) {
            auto* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + b * tile);
            uint16_t row[32];
            for (uint32_t c = 0; c < 32; ++c) {
                const bool absent = b == p.last_key_tile() && c >= p.length % 32;
                row[c] = absent ? hidden : p.masked ? t[(c / 16) * 256 + c % 16] : 0;
            }
            for (uint32_t r = 0; r < 32; ++r) {
                for (uint32_t c = 0; c < 32; ++c) {
                    t[(r / 16) * 512 + (c / 16) * 256 + (r % 16) * 16 + c % 16] = row[c];
                }
            }
        }
        cb_reserve_back(MASK, p.most_keys);
        cb_push_back(MASK, p.most_keys);
    }

    // The extra tiles of k and v, the same for every head. Row j belongs to key j. An open key has a 1 in columns 0 and 16 of the first tile and in column 0 of the second, where the extra tiles of q
    // and g hold the parts of the number to add. A hidden key, or a row behind the last token, has a 1 only in column 16 of the second: there the score gets -1e30.
    template <typename Accessor>
    void make_extra(const Accessor& mask) {
        const uint32_t tile = get_tile_size(K_HI), first = p.keys.start(p.me);
        for (uint32_t b = 0; b < p.my_keys(); ++b) {
            const uint32_t place = (b * p.stride() + p.width) * tile;
            bool open[32];
            if (p.masked) {
                noc_async_read_page(first + b, mask, get_write_ptr(K_HI) + place);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            auto* m = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(K_HI) + place);
            for (uint32_t j = 0; j < 32; ++j) {
                open[j] = !p.masked || (m[(j / 16) * 256 + j % 16] & 0x7fff) == 0;  // -0 is no mask either
            }
            for (const uint32_t cb : {uint32_t(K_HI), uint32_t(V_HI)}) {
                clear_rows(get_write_ptr(cb) + place, 0, tile);
                clear_rows(get_write_ptr(cb) + place + tile, 0, tile);
                auto* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb) + place);
                for (uint32_t j = 0; j < 32; ++j) {
                    auto* row = t + (j / 16) * 512 + (j % 16) * 16;
                    if (open[j] && !(b == p.last_key_tile() && j >= p.length % 32)) {
                        row[0] = row[256] = row[1024] = 0x3f80;
                    } else {
                        row[1024 + 256] = 0x3f80;
                    }
                }
            }
        }
    }

    template <typename Accessor>
    void stream(const Accessor& t, uint32_t page) {
        const uint32_t tile = get_tile_size(KV_IN);
        for (uint32_t b = 0; b < p.my_keys(); ++b, page += p.row_step(1)) {
            cb_reserve_back(KV_IN, p.width);
            const uint32_t to = get_write_ptr(KV_IN);
            for (uint32_t d = 0; d < p.width; ++d) {
                noc_async_read_page(page + d, t, to + d * tile);
            }
            noc_async_read_barrier();
            if (b == p.last_key_tile()) {
                for (uint32_t d = 0; d < p.width; ++d) {
                    clear_rows(to + d * tile, p.length % 32, tile);
                }
            }
            cb_push_back(KV_IN, p.width);
        }
    }

    template <typename Accessor>
    void drain(const Accessor& t, uint32_t page, uint32_t rows, uint32_t down) {
        const uint32_t tile = get_tile_size(OUT);
        for (uint32_t a = 0; a < rows; ++a, page += down) {
            cb_wait_front(OUT, p.width);
            const uint32_t from = get_read_ptr(OUT);
            for (uint32_t d = 0; d < p.width; ++d) {
                noc_async_write_page(page + d, t, from + d * tile);
            }
            noc_async_writes_flushed();
            cb_pop_front(OUT, p.width);
        }
    }

#ifdef CHECK_LAPS
    // The scores of a packet have to come out bit for bit the same in both laps. One sum per lap in which every word has its own odd factor for packet, tile and place; the laps meet the
    // packets in different order.
    bool same = true;
    void check_round(uint32_t round) {
        uint32_t words[LAPS] = {0, 0};
        for (uint32_t lap = 0; lap < LAPS; ++lap) {
            for (uint32_t turn = 0; turn < p.cores; ++turn) {
                const uint32_t packet = p.packet_at(round, turn);
                for (uint32_t i = p.rows.count(packet) * p.my_keys(); i; --i) {
                    cb_wait_front(CHECK, 1);
                    invalidate_l1_cache();
                    const auto* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CHECK));
                    for (uint32_t j = 0; j < 1024; ++j) {
                        words[lap] += (w[j] ^ (w[j] >> 15)) * (2 * ((packet * p.most_rows * p.most_keys + i) * 1024 + j) + 1);
                    }
                    cb_pop_front(CHECK, 1);
                }
            }
        }
        same = same && words[0] == words[1];
    }
#endif
}  // namespace

void kernel_main() {
    p = Plan::read([](uint32_t i) { return get_common_arg_val<uint32_t>(i); }, [](uint32_t i) { return get_arg_val<uint32_t>(i); });
    constexpr auto dram = TensorAccessorArgs<0>();
    const auto k = TensorAccessor(dram, p.address[2], get_tile_size(KV_IN)), v = TensorAccessor(dram, p.address[3], get_tile_size(KV_IN));
    const auto dq = TensorAccessor(dram, p.address[4], get_tile_size(OUT)), dk = TensorAccessor(dram, p.address[5], get_tile_size(OUT)), dv = TensorAccessor(dram, p.address[6], get_tile_size(OUT));
    if constexpr (LAPS == 1) {
        make_extra(TensorAccessor(dram, p.address[7], get_tile_size(K_HI)));
    } else {
        make_mask(TensorAccessor(dram, p.address[7], get_tile_size(MASK)));
    }
    for (uint32_t h = p.head; h < p.head + p.heads; ++h) {
        const uint32_t mine = p.page(h, p.keys.start(p.me), 1);
        stream(k, mine);
        stream(v, mine);
        for (uint32_t q = h * p.share; q < (h + 1) * p.share; ++q) {
            for (uint32_t round = 0; round < p.rounds; ++round) {
#ifdef CHECK_LAPS
                check_round(round);
#endif
                const uint32_t packet = p.packet_at(round, p.cores - 1);
                drain(dq, p.page(q, p.rows.start(packet), p.share), p.rows.count(packet), p.row_step(p.share));
            }
        }
        drain(dk, mine, p.my_keys(), p.row_step(1));
        drain(dv, mine, p.my_keys(), p.row_step(1));
    }
    noc_async_write_barrier();
#ifdef CHECK_LAPS
    if (!same) {  // no other way out for a result of the check: dk of this core's first key becomes NaN
        cb_reserve_back(KV_IN, 1);  // a tile of KV_IN is as large as the largest output tile
        const uint32_t from = get_write_ptr(KV_IN);
        for (uint32_t j = 0; j < 1024; ++j) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from)[j] = 0x7fc07fc0;
        }
        noc_async_write_page(p.page(p.head, p.keys.start(p.me), 1), dk, from);
        noc_async_write_barrier();
    }
#endif
}
