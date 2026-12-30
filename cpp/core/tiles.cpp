#include "p150a/tiles.hpp"

namespace p150a {
    using namespace tt::tt_metal;

    Split split_units(uint32_t units, uint32_t least, uint32_t grid) {
        if (!units || !least || !grid) fail("nothing to split");
        const uint32_t wanted = units / least;
        uint32_t cores = grid;
        for (const uint32_t n : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96}) {
            if (n >= wanted) {
                cores = std::min(n, grid);
                break;
            }
        }
        return {cores, units / cores, units % cores};
    }

    Placed place(const Split& s, uint32_t gx) {
        Placed p;
        const uint32_t full = s.cores / gx, rest = s.cores % gx;
        if (full) p.cores.emplace_back(CoreCoord(0, 0), CoreCoord(gx - 1, full - 1));
        if (rest) p.cores.emplace_back(CoreCoord(0, full), CoreCoord(rest - 1, full));
        p.all = CoreRangeSet(p.cores);
        p.number.reserve(s.cores);
        for (uint32_t i = 0; i < s.cores; ++i) p.number.push_back({CoreCoord(i % gx, i / gx), std::vector<uint32_t>{i}});
        return p;
    }

    uint32_t tile_total(uint64_t tiles) {
        if (!tiles || tiles > UINT32_MAX) fail("tile count is zero or does not fit into 32 bits");
        return static_cast<uint32_t>(tiles);
    }

    std::string shape_text(const std::vector<uint32_t>& shape) {
        std::string out = "(";
        for (const uint32_t v : shape) out += (out.size() > 1 ? ", " : "") + std::to_string(v);
        return out + ")";
    }

    uint32_t tiles_of(const std::vector<uint32_t>& shape) {
        uint64_t tiles = 1;
        for (size_t i = 0; i < shape.size(); ++i) {
            const uint32_t v = i + 2 < shape.size() ? shape[i] : shape[i] / 32;
            if (__builtin_mul_overflow(tiles, uint64_t(v), &tiles)) tiles = UINT64_MAX;
            if (tiles > UINT32_MAX) throw Unsupported("p150a_kernels: the tile count of " + shape_text(shape) + " does not fit into 32 bits");
        }
        return static_cast<uint32_t>(tiles);
    }

    tt::DataFormat stored_as(uint32_t tile_bytes) {
        for (const auto f : {tt::DataFormat::Float16_b, tt::DataFormat::Float32, tt::DataFormat::Bfp8_b}) if (tt::tile_size(f) == tile_bytes) return f;
        fail("unknown tile size");
    }

    void check_tensors(const std::vector<ttnn::Tensor>& tensors, const std::vector<Expected>& expected) {
        if (tensors.size() != expected.size()) fail("tensor count differs from the configuration");
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const auto& [format, tiles] = expected[i];
            const std::string which = "tensor " + std::to_string(i) + ": ";
            if (t.layout() != Layout::TILE) fail(which + "not stored as tiles");
            if (format_of(t) != format) fail(which + "format differs from the configuration");
            const auto* b = t.buffer();
            if (b->buffer_type() != BufferType::DRAM || b->buffer_layout() != TensorMemoryLayout::INTERLEAVED) fail(which + "not interleaved in DRAM");
            if (b->num_pages() != tile_total(tiles) || b->page_size() != tt::tile_size(format)) fail(which + "tile count differs from the configuration");
        }
    }
}  // namespace p150a
