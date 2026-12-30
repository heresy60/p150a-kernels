// What the plans of the kernels are built from: names, texts and kernel descriptors.
#pragma once
#include <functional>

#include "common.hpp"
#include "plan.hpp"

namespace p150a {
    using Spec = std::vector<int64_t>;
    std::string kernel_path(const std::string& file);
    // The plan of a request that was accepted. spec: the numbers that tell its program from the others of this op, they become its name. build gets the tensors of the call, inputs then outputs.
    // Around the build, the program refuses if less L1 is free than the plan needs, adds the argument counts to the kernels and counts the call for stats().
    Plan planned(
        const Card& card, const std::string& op, const Spec& spec, const std::string& text, std::vector<TensorInfo> inputs, std::vector<TensorInfo> outputs,
        std::function<tt::tt_metal::ProgramDescriptor(const std::vector<ttnn::Tensor>&)> build
    );
    std::string device_text(const Card& card);  // " device 11x10 cores ", in the text of a plan
    std::string literal(float v);  // an fp32 value for the source of a device kernel, exact

    inline tt::tt_metal::MathFidelity fidelity_of(uint32_t f) {
        using tt::tt_metal::MathFidelity;
        static const MathFidelity all[] = {MathFidelity::LoFi, MathFidelity::HiFi2, MathFidelity::HiFi3, MathFidelity::HiFi4};
        if (f > 3) {
            fail("fidelity must be 0 to 3");
        }
        return all[f];
    }

    // One data movement kernel. rv 0 = RISCV_0 (NoC 1), 1 = RISCV_1 (NoC 0).
    // The compile-time arguments describe where the pages of `tensors` are, one after the other. The kernel reads them with TensorAccessorArgs, the next one from next_compile_time_args_offset().
    tt::tt_metal::KernelDescriptor data_kernel(
        const std::string& file, int rv, const std::vector<tt::tt_metal::CoreRange>& cores,
        const tt::tt_metal::KernelDescriptor::RuntimeArgs& args, const std::vector<uint32_t>& common,
        const std::vector<ttnn::Tensor>& tensors, const std::vector<std::pair<std::string, std::string>>& defines = {}
    );
    // For kernels whose tensors are all laid out like this one (interleaved in DRAM).
    inline tt::tt_metal::KernelDescriptor data_kernel(
        const std::string& file, int rv, const std::vector<tt::tt_metal::CoreRange>& cores,
        const tt::tt_metal::KernelDescriptor::RuntimeArgs& args, const std::vector<uint32_t>& common,
        const ttnn::Tensor& dram_like, const std::vector<std::pair<std::string, std::string>>& defines = {}
    ) {
        return data_kernel(file, rv, cores, args, common, std::vector<ttnn::Tensor>{dram_like}, defines);
    }
    tt::tt_metal::KernelDescriptor compute_kernel(
        const std::string& file, const tt::tt_metal::CoreRangeSet& cores, uint32_t fidelity,
        const std::vector<uint32_t>& common, const std::vector<uint32_t>& unpack_fp32,
        const std::vector<std::pair<std::string, std::string>>& defines = {}, bool fp32_dest = true
    );
}  // namespace p150a
