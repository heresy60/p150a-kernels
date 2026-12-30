// What the checks of the requests share. Standard types only.
// Counts have 64 bits, and one that does not fit stays at the largest value instead of starting again at 0. So it is refused as too large in the end.
#pragma once
#include <optional>

#include "types.hpp"

namespace p150a {
    [[noreturn]] void unsupported(const std::string& why);
    [[noreturn]] void bad_call(const std::string& why);

    uint64_t times(uint64_t a, uint64_t b);
    uint64_t plus(uint64_t a, uint64_t b);
    uint64_t elements(const Shape& shape);
    uint64_t rows_of(const Shape& shape);  // tile rows of [.., M, K], M rounded up for every leading index. 1 if there is only one dimension
    uint64_t pages_of(const Shape& shape);  // tiles of a tensor of this shape, its last two dimensions rounded up to 32
    void check_pages(const std::vector<TensorInfo>& tensors);  // Unsupported if one has more tiles than the 32 bits of a page number can count
    uint32_t tiles_across(uint64_t n);     // n / 32, rounded up. Unsupported if it does not fit into 32 bits
    uint32_t tile_total(uint64_t tiles);   // the count itself. Unsupported if it is 0 or does not fit into 32 bits
    std::string shape_text(const Shape& shape);  // (1, 64, 256)
    // At least two dimensions, the last two multiples of 32 and of `width`. No dimension is looked at for being 0
    bool whole_tiles(const Shape& shape, uint32_t width = 32);
    inline bool plain(Format f) { return f == Format::bf16 || f == Format::fp32; }
    // In the name of a program: -1 if it was left open
    inline int64_t number(std::optional<bool> v) { return v ? *v : -1; }
    bool is_vector(const Shape& shape, uint32_t width);  // (1, .., 1, width)

    // The kernels that were tested together in the same fidelities.
    enum class Tested : uint8_t { gemm, lora, lokr, attention, precise_attention };
    Tested tested_group(const std::string& name);  // "gemm", "lora", "lokr", "attention" or "precise attention". BadCall for another name
    // Unsupported if they were not tested in it, BadCall if it is missing.
    void check_fidelity(Tested kernels, Fidelity fidelity);
}  // namespace p150a
