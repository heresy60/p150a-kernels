// Shared host code: grid and panels of the open device, free L1, circular buffers. Grid size (110/120) and panel width are read from the device, never kept as constants.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

namespace p150a {

    using Span = std::pair<uint32_t, uint32_t>;  // both ends included

    [[noreturn]] inline void fail(const std::string& what) {
        throw std::invalid_argument("p150a_kernels: " + what);
    }

    inline uint32_t ceil_div(uint32_t a, uint32_t b) {
        return (a + b - 1) / b;
    }

    // Groups columns whose physical x is consecutive (a multicast rectangle must stay inside one group). A pure function that can be tested without a device.
    inline std::vector<Span> split_panels(const std::vector<uint32_t>& column_x) {
        std::vector<Span> out;
        for (uint32_t i = 0; i < column_x.size(); ++i) {
            if (!out.empty() && column_x[i] == column_x[i - 1] + 1) {
                out.back().second = i;
            } else {
                out.emplace_back(i, i);
            }
        }
        return out;
    }

    struct Topology {
        tt::tt_metal::distributed::MeshDevice* device = nullptr;
        uint32_t gx = 0, gy = 0;
        std::vector<Span> panels;

        explicit Topology(const ttnn::Tensor& t) : device(t.device()) {
            const auto grid = device->compute_with_storage_grid_size();
            gx = static_cast<uint32_t>(grid.x), gy = static_cast<uint32_t>(grid.y);
            std::vector<uint32_t> xs;
            for (uint32_t x = 0; x < gx; ++x) {
                xs.push_back(physical(x, 0).first);
            }
            panels = split_panels(xs);
        }

        std::pair<uint32_t, uint32_t> physical(uint32_t x, uint32_t y) const {
            const auto c = device->worker_core_from_logical_core(tt::tt_metal::CoreCoord(x, y));
            return {static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y)};
        }

        // Bytes per core that circular buffers may use (rounded down to 32 KiB). Only up to the lowest live L1 tensor.
        uint32_t cb_budget() const {
            const auto& alloc = device->allocator();
            const uint64_t base = alloc->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
            const auto lowest = device->lowest_occupied_compute_l1_address();
            const uint64_t top = lowest ? *lowest : base + alloc->get_bank_size(tt::tt_metal::BufferType::L1);
            return top > base ? static_cast<uint32_t>((top - base) / 32768 * 32768) : 0;
        }
    };

    inline tt::DataFormat format_of(const ttnn::Tensor& t) {
        using tt::tt_metal::DataType;
        switch (t.dtype()) {
            case DataType::BFLOAT16: return tt::DataFormat::Float16_b;
            case DataType::FLOAT32: return tt::DataFormat::Float32;
            case DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
            default: fail("only bf16, fp32 and bfp8 tensors are accepted");
        }
    }

    // Format of the expanded kron(w1, I32) tiles, the SrcB operand. HiFi2 and below only use its top 7 mantissa bits, so bf16 gives the same product in half the L1.
    inline tt::DataFormat kron_format(uint32_t fidelity) { return fidelity <= 1 ? tt::DataFormat::Float16_b : tt::DataFormat::Float32; }

    inline void add_cb(
        tt::tt_metal::ProgramDescriptor& desc,
        const tt::tt_metal::CoreRangeSet& cores,
        uint32_t index,
        uint32_t tiles,
        tt::DataFormat format
    ) {
        const uint32_t page = tt::tile_size(format);
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = tiles * page,
            .core_ranges = cores,
            .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index), .data_format = format, .page_size = page
            }}
        });
    }

}  // namespace p150a
