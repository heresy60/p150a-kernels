// What each kernel can be asked for. Standard types only.
#pragma once
#include "types.hpp"

namespace p150a {
    // Tile i of the input becomes tile i of a new tensor of shape `sizes` and format `out`, both bf16 or fp32. No arithmetic.
    // Both have the same number of tiles, and their last two dimensions are multiples of 32.
    struct RetileRequest {
        TensorInfo input;
        std::vector<uint32_t> sizes;
        Format out = Format::bf16;
        auto operator<=>(const RetileRequest&) const = default;
    };
}  // namespace p150a
