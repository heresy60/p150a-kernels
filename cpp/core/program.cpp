#include "p150a/program.hpp"

#include <dlfcn.h>

#include <filesystem>
#include <map>
#include <mutex>
#include <sstream>

#include <tt-metalium/circular_buffer_constants.h>

#include "p150a/checks.hpp"
#include "p150a/stats.hpp"

namespace p150a {
    namespace {
        struct Run {
            uint64_t calls = 0;
            std::string plan;
        };
        std::mutex runs_mutex;
        std::map<std::string, Run> runs;

        // Circular buffers lie one after the other from the start of the free L1. They may reach up to the lowest live L1 tensor. TT-Metal checks this too, but its message does not say which kernel it was.
        // Throws instead of planning again: another plan can have another K block and then other last digits.
        void check_room(const std::string& op, const tt::tt_metal::ProgramDescriptor& desc, const ttnn::Tensor& on, const std::string& plan) {
            const auto* device = on.device();
            const auto& alloc = device->allocator();
            const uint64_t base = alloc->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
            const auto lowest = device->lowest_occupied_compute_l1_address();
            const uint64_t top = lowest ? *lowest : base + alloc->get_bank_size(tt::tt_metal::BufferType::L1);
            const uint64_t room = top > base ? top - base : 0;
            uint64_t need = 0;
            for (const auto& cb : desc.cbs) {
                need += cb.total_size;
            }
            if (need > room) {  // the sum over all cores is only an upper limit, so look at every core
                std::map<std::pair<size_t, size_t>, uint64_t> cores;
                for (const auto& cb : desc.cbs) {
                    for (const auto& range : cb.core_ranges.ranges()) {
                        for (const auto& core : range) {
                            cores[{core.x, core.y}] += cb.total_size;
                        }
                    }
                }
                need = 0;
                for (const auto& [core, bytes] : cores) {
                    need = std::max(need, bytes);
                }
            }
            if (need > room) {
                fail(op + ": the checked plan needs " + std::to_string(need) + " bytes of L1 per core, " + std::to_string(room) + " are free. It is not replaced by another plan, which could give other last digits. Plan: " + plan);
            }
        }
    }  // namespace

    // The device kernels lie in kernels/ next to this library, wherever the two were copied to.
    std::string kernel_path(const std::string& file) {
        static const std::string dir = [] {
            Dl_info info{};
            dladdr(reinterpret_cast<void*>(&kernel_path), &info);
            const auto found = std::filesystem::absolute(info.dli_fname ? info.dli_fname : "").parent_path() / "kernels";
            if (!std::filesystem::is_directory(found)) {
                fail("device kernels are missing: " + found.string());
            }
            return found.string();
        }();
        return dir + "/" + file;
    }

    Plan planned(
        const Card& card, const std::string& op, const Spec& spec, const std::string& text, std::vector<TensorInfo> inputs, std::vector<TensorInfo> outputs,
        std::function<tt::tt_metal::ProgramDescriptor(const std::vector<ttnn::Tensor>&)> build
    ) {
        check_pages(inputs), check_pages(outputs);
        std::string name = "p150a::" + op;
        for (const auto v : spec) name += "," + std::to_string(v);
        return {card, name, text, std::move(inputs), std::move(outputs), [=](const std::vector<ttnn::Tensor>& tensors) {
            auto desc = build(tensors);
            check_room(op, desc, tensors.at(0), text);
            // The program caches of TT-NN and Kohaku-TT do not look at the number of arguments and just swap them in. This makes a different count a different program.
            for (auto& k : desc.kernels) {
                size_t most = 0;
                for (const auto& [core, list] : k.runtime_args) most = std::max(most, list.size());
                k.defines.emplace_back("P150A_ARGS", std::to_string(k.common_runtime_args.size()) + "_" + std::to_string(most));
            }
            std::lock_guard lock(runs_mutex);
            auto& run = runs[name];
            ++run.calls;
            run.plan = text;
            return desc;
        }};
    }

    std::string device_text(const Card& card) { return " device " + std::to_string(card.columns) + "x" + std::to_string(card.rows) + " cores "; }

    std::string literal(float v) {
        std::ostringstream o;
        o << std::hexfloat << v << "f";
        return o.str();
    }

    std::string stats() {
        std::lock_guard lock(runs_mutex);
        std::ostringstream out;
        out << "[";
        bool first = true;
        for (const auto& [name, run] : runs) {
            out << (first ? "" : ",") << "{\"program\":\"" << name << "\",\"calls\":" << run.calls << ",\"plan\":\"" << run.plan << "\"}";
            first = false;
        }
        out << "]";
        return out.str();
    }
    void reset_stats() {
        std::lock_guard lock(runs_mutex);
        runs.clear();
    }

    using namespace tt::tt_metal;

    KernelDescriptor data_kernel(
        const std::string& file, int rv, const std::vector<CoreRange>& cores, const KernelDescriptor::RuntimeArgs& args,
        const std::vector<uint32_t>& common, const std::vector<ttnn::Tensor>& tensors,
        const std::vector<std::pair<std::string, std::string>>& defines
    ) {
        if (common.size() > 255) {
            fail("too many common arguments");
        }
        KernelDescriptor k;
        k.kernel_source = kernel_path(file);
        k.core_ranges = CoreRangeSet(cores).merge_ranges();
        for (const auto& t : tensors) {
            TensorAccessorArgs(*t.buffer()).append_to(k.compile_time_args);
        }
        k.defines = defines;
        k.runtime_args = args;
        k.common_runtime_args = common;
        k.config = DataMovementConfigDescriptor{
            .processor = rv == 0 ? DataMovementProcessor::RISCV_0 : DataMovementProcessor::RISCV_1,
            .noc = rv == 0 ? NOC::NOC_1 : NOC::NOC_0,
            .noc_mode = NOC_MODE::DM_DEDICATED_NOC
        };
        return k;
    }

    KernelDescriptor compute_kernel(
        const std::string& file, const CoreRangeSet& cores, uint32_t fidelity, const std::vector<uint32_t>& common,
        const std::vector<uint32_t>& unpack_fp32, const std::vector<std::pair<std::string, std::string>>& defines, bool fp32_dest
    ) {
        ComputeConfigDescriptor c;
        c.math_fidelity = fidelity_of(fidelity);
        c.fp32_dest_acc_en = fp32_dest;
        c.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        for (const auto i : unpack_fp32) {
            c.unpack_to_dest_mode[i] = UnpackToDestMode::UnpackToDestFp32;
        }
        KernelDescriptor k;
        k.kernel_source = kernel_path(file);
        k.core_ranges = cores;
        k.common_runtime_args = common;
        k.defines = defines;
        k.config = c;
        return k;
    }
}  // namespace p150a
