// Parts of a 32 x 32 tile in L1, written by a data movement kernel. Faces of 16 x 16 in the order left top, right top, left bottom, right bottom.
#pragma once
#include <cstdint>

// Zeros the rows from `first` on of a tile of `bytes` bytes (fp32 or bf16).
inline void clear_rows(uint32_t tile, uint32_t first, uint32_t bytes) {
    auto* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    const uint32_t n = bytes / 256, face = 16 * n;  // words of a face row and of a face
    for (uint32_t r = first; r < 32; ++r) {
        const uint32_t row = (r / 16) * 2 * face + (r % 16) * n;
        for (uint32_t c = 0; c < n; ++c) {
            w[row + c] = 0;
            w[row + face + c] = 0;
        }
    }
}
