#include "p150a/run.hpp"

#include <tt-metalium/hal.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>

#include "p150a/tiles.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn {
    // Exported by TT-NN, but its header is not among those that tools/fetch_headers.sh gets. The outputs exist already and come last.
    // The program cache keeps the program and only replaces the addresses and arguments (TT-Metal v0.81.1). finished() makes another number of arguments another program.
    Tensor generic_op(const std::vector<Tensor>& io_tensors, const tt::tt_metal::ProgramDescriptor& program_descriptor);
}  // namespace ttnn

namespace p150a {
    using namespace tt::tt_metal;

    namespace {
        DataType type_of(Format f) {
            switch (f) {
                case Format::bf16: return DataType::BFLOAT16;
                case Format::fp32: return DataType::FLOAT32;
                case Format::bfp8: return DataType::BFLOAT8_B;
            }
            fail("unknown format");
        }

        std::vector<uint32_t> shape_of(const ttnn::Tensor& t) {
            const auto& s = t.logical_shape();
            return {s.cbegin(), s.cend()};
        }

        // An empty tensor has no storage to ask. A view still counts as allocated after the tensor it shows was released, so its root is asked too
        bool on_card(const ttnn::Tensor& t) {
            return t.tensor_attributes && t.storage_type() == ttnn::StorageType::DEVICE && t.is_allocated() && t.device_storage().is_root_allocated();
        }

        // Tiles that a tensor of this shape takes, its last two dimensions rounded up to 32
        uint64_t pages_of(const std::vector<uint32_t>& shape) {
            uint64_t pages = 1;
            for (size_t i = 0; i < shape.size(); ++i) pages *= i + 2 < shape.size() ? shape[i] : (uint64_t(shape[i]) + 31) / 32;
            return pages;
        }

        // Why t is not the tensor that the plan was made for. Empty if it is.
        std::string mismatch(const ttnn::Tensor& t, const TensorInfo& want) {
            if (!on_card(t)) return "is not on the card";
            if (shape_of(t) != want.shape) return "has the shape " + shape_text(shape_of(t)) + ", not " + shape_text(want.shape);
            if (t.dtype() != type_of(want.format)) return "has another format";
            if (t.layout() != Layout::TILE) return "is not stored as tiles";
            const auto* b = t.buffer();
            if (b->buffer_type() != BufferType::DRAM || b->buffer_layout() != TensorMemoryLayout::INTERLEAVED) return "is not interleaved in DRAM";
            if (b->page_size() != tt::tile_size(format_of(t)) || b->num_pages() != pages_of(want.shape)) return "is not stored as 32x32 tiles";
            return "";
        }
    }  // namespace

    TensorInfo info_of(const ttnn::Tensor& t) {
        if (!t.tensor_attributes) throw BadCall("p150a_kernels: the tensor is empty");
        for (const Format f : {Format::bf16, Format::fp32, Format::bfp8}) {
            if (t.dtype() == type_of(f)) return {shape_of(t), f};
        }
        throw Unsupported("p150a_kernels: only bf16, fp32 and bfp8 tensors are accepted");
    }

    Card card_of(distributed::MeshDevice& device) {
        const auto grid = device.compute_with_storage_grid_size();
        const std::string chip = hal::get_arch_name();
        return {chip, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y), budget_for(chip)};
    }

    Card card_of(const ttnn::Tensor& t) {
        if (!on_card(t)) throw BadCall("p150a_kernels: the tensor is not on the card");
        return card_of(*t.device());
    }

    std::vector<ttnn::Tensor> run(const Plan& plan, const std::vector<ttnn::Tensor>& inputs) {
        const auto refuse = [&](const std::string& why) { throw BadCall("p150a_kernels: " + plan.name + ": " + why); };
        if (inputs.size() != plan.inputs.size()) refuse(std::to_string(inputs.size()) + " inputs, not " + std::to_string(plan.inputs.size()));
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto why = mismatch(inputs[i], plan.inputs[i]);
            if (!why.empty()) refuse("input " + std::to_string(i) + " " + why);
            if (inputs[i].device() != inputs[0].device()) refuse("input " + std::to_string(i) + " is on another card than input 0");
        }
        auto* device = inputs.at(0).device();
        const auto grid = device->compute_with_storage_grid_size();
        // The budget is not compared: the caller may have chosen it
        if (device->num_devices() != 1) refuse("the tensors are spread over several cards");
        if (hal::get_arch_name() != plan.card.chip || grid.x != plan.card.columns || grid.y != plan.card.rows) {
            refuse("made for " + plan.card.chip + " with " + std::to_string(plan.card.columns) + "x" + std::to_string(plan.card.rows) + " cores, not for " + hal::get_arch_name() + " with " + std::to_string(grid.x) + "x" + std::to_string(grid.y));
        }
        std::vector<ttnn::Tensor> all = inputs;
        for (const auto& out : plan.outputs) {
            const TensorLayout layout(type_of(out.format), PageConfig(Layout::TILE), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));
            all.push_back(ttnn::create_device_tensor(TensorSpec(ttnn::Shape(ttsl::SmallVector<uint32_t>(out.shape.begin(), out.shape.end())), layout), device));
        }
        ttnn::generic_op(all, plan.build(all));
        return {all.begin() + inputs.size(), all.end()};
    }
}  // namespace p150a
