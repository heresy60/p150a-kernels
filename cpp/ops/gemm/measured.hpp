// The layouts of matrix products that were measured to be faster than the automatic one. tools/tune_gemm.py and tools/tune_lokr.py write them to python/p150a_kernels/configs/hardware/<chip>/<grid>.json,
// and the build turns those files into measured_layouts.hpp.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace p150a {
    struct Measured {
        std::string_view chip, key;    // key: the grid, and the numbers that name the program with 0 for the layout
        std::array<uint32_t, 6> plan;  // bm bn nbh nbw sh sw
        uint32_t one_d;
    };
    struct Found {
        const Measured* entry;  // null if there is none
        bool exact;             // false: the entry with the nearest M, everything else is the same
    };
    Found measured(const std::string& chip, const std::string& key);
}  // namespace p150a
