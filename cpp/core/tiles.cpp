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

    tt::DataFormat stored_as(uint32_t tile_bytes) {
        for (const auto f : {tt::DataFormat::Float16_b, tt::DataFormat::Float32, tt::DataFormat::Bfp8_b}) if (tt::tile_size(f) == tile_bytes) return f;
        fail("unknown tile size");
    }

    std::pair<uint32_t, uint32_t> subblock(uint32_t rows, uint32_t columns) {
        std::pair<uint32_t, uint32_t> best{1, 1};
        for (const auto& [h, w] : {std::pair{2u, 2u}, {1u, 4u}, {4u, 1u}, {1u, 3u}, {3u, 1u}, {1u, 2u}, {2u, 1u}}) {
            if (rows % h == 0 && columns % w == 0 && h * w > best.first * best.second) best = {h, w};
        }
        return best;
    }
    uint32_t tile_bytes(const TensorInfo& t) {
        if (t.format == Format::bfp8) return tt::tile_size(tt::DataFormat::Bfp8_b);
        if (!plain(t.format)) unsupported("only bf16, fp32 and bfp8 tensors");
        return tt::tile_size(t.format == Format::fp32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b);
    }
    uint32_t tile_bytes_out(Format f) {
        if (!plain(f)) unsupported("an output is bf16 or fp32");
        return tile_bytes({{}, f});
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
