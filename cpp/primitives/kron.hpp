// Builds the tiles of kron(w1, I32) from w1 (one fp32 tile): tile (p, q) = w1[p, q] * I32. flip transposes w1.
// tile = bytes of one produced tile: 4096 writes fp32, 2048 writes bf16 (cut off, not rounded). Up to HiFi2 the product is the same with either, because SrcB only uses the
// top 7 mantissa bits, and with 16 x 16 factors 256 fp32 tiles (1 MiB) would not leave room for anything else in L1.
#pragma once
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace p150a {
    template <typename T>
    inline void diagonal(volatile tt_l1_ptr T* k, T v) {
        for (uint32_t i = 0; i < 16; ++i) {
            k[i * 17] = v, k[768 + i * 17] = v;
        }
    }
    template <typename Accessor>
    void kron_tiles(const Accessor& w1, uint32_t w_at, uint32_t k_at, uint32_t tile, uint32_t p_n, uint32_t q_n, bool flip) {
        noc_async_read_page(0, w1, w_at);
        const uint32_t words = tile / 4;
        const auto zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(k_at);
        for (uint32_t i = 0; i < words; ++i) {
            zero[i] = 0;
        }
        for (uint32_t i = 1; i < p_n * q_n; ++i) {  // Write only one zero tile and copy it over the NoC (writing word by word takes 0.2 ms)
            noc_async_read(get_noc_addr(k_at), k_at + i * tile, tile);
        }
        noc_async_read_barrier();
        const auto w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_at);
        for (uint32_t p = 0; p < p_n; ++p) {
            for (uint32_t q = 0; q < q_n; ++q, k_at += tile) {
                const uint32_t r = flip ? q : p, c = flip ? p : q;
                const uint32_t v = w[(r / 16 * 2 + c / 16) * 256 + r % 16 * 16 + c % 16];
                if (tile == 2048) {
                    diagonal(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(k_at), static_cast<uint16_t>(v >> 16));
                } else {
                    diagonal(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(k_at), v);
                }
            }
        }
    }
}  // namespace p150a
