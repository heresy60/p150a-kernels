// Shared by the tile kernels, which run one reader, one compute and one writer kernel on the same cores. Each core takes consecutive units of work (a unit is a tile or a group of tiles).
// Arguments of their device kernels. Common: the addresses of the tensors the kernel reads or writes, then base and extra, then its own values. The compute kernel has no addresses. Per core: only the core number.
#pragma once
#include "checks.hpp"
#include "program.hpp"

namespace p150a {
    // The first `extra` cores take base + 1 units, the others base. The device kernels compute their first unit from the core number, base and extra.
    struct Split {
        uint32_t cores, base, extra;
    };
    // Enough cores that none has to take more than about `least` units, rounded up to one of a few core counts (or the whole grid).
    // The core count is part of the compiled program and the unit count is not, so nearby token counts share one program.
    Split split_units(uint32_t units, uint32_t least, uint32_t grid);

    // The cores of a split, row by row from (0, 0), with the core number as the only argument of each core.
    // `cores` holds the full rows and the rest of the last row, not single cores: merging 110 cores into ranges took a third of the time to start a program.
    struct Placed {
        std::vector<tt::tt_metal::CoreRange> cores;
        tt::tt_metal::CoreRangeSet all;
        tt::tt_metal::KernelDescriptor::RuntimeArgs number;
    };
    Placed place(const Split& s, uint32_t gx);

    // Compares the tensors of a call with what the device kernels expect. They take page i for tile i, so every tensor has to be stored as 32x32 tiles, one tile per page, spread over the DRAM banks in order.
    // `tiles` has 64 bits so that a count that does not fit into the 32 bits of a page number is refused. Multiply in 64 bits when you fill it in.
    struct Expected {
        tt::DataFormat format;
        uint64_t tiles;
    };
    tt::DataFormat stored_as(uint32_t tile_bytes);  // configurations name a format by the bytes of a tile: bf16, fp32 or bfp8
    // The largest h x w, at most 4 tiles (what the registers hold in fp32), that divides a block of these rows and columns
    std::pair<uint32_t, uint32_t> subblock(uint32_t rows, uint32_t columns);
    uint32_t tile_bytes(const TensorInfo& t);  // Unsupported if it is none of the three
    uint32_t tile_bytes_out(Format f);         // the same for an output, which cannot be bfp8
    void check_tensors(const std::vector<ttnn::Tensor>& tensors, const std::vector<Expected>& expected);
}  // namespace p150a
