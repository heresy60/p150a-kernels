// Shared device-side code: registry, statistics, and kernel descriptors.
#pragma once
#include <functional>

#include "common.hpp"
#include "plan.hpp"
#include "registry.hpp"

namespace p150a {
    using Spec = std::vector<int64_t>;
    using BuildFn = tt::tt_metal::ProgramDescriptor (*)(
        const Spec&, const std::vector<ttnn::Tensor>&, std::string& plan_text
    );
    using ExplainFn = std::string (*)(const Spec&, uint32_t gx, uint32_t gy, uint32_t budget);
    bool add_op(const std::string& op, BuildFn build, ExplainFn explain);
    std::string kernel_path(const std::string& file);
    // What set_budget was given. Programs are planned with this and not with what is free in L1 at that moment: the plan is then the one that was checked before the program was queued, and with it the K block and
    // the values. If less than the plan needs is free when the program is built, it is refused.
    uint32_t budget();

    // Registers a finished program with the backend. bindings/<backend> sets it when the library is loaded.
    using Registrar = void (*)(const std::string& name, Program program);
    void set_registrar(Registrar r);

    // The program of one configuration. Registers nothing: that is for a backend that keeps programs by name (define).
    std::string name_of(const std::string& op, const Spec& spec);
    Program program(const std::string& op, const Spec& spec);
    // What every program does around its own build, which returns the descriptor and writes the plan: it refuses if less L1 is free than the plan needs, adds the argument counts to the kernels and counts the call.
    Program finished(const std::string& name, const std::string& op, std::function<tt::tt_metal::ProgramDescriptor(const std::vector<ttnn::Tensor>&, std::string& plan_text)> build);

    // Reads the configuration. Throws when it runs past the end, and end() when numbers are left: then the caller and the program do not mean the same fields.
    struct Reader {
        const Spec& v;
        size_t at = 0;
        int64_t next() {
            if (at >= v.size()) {
                fail("configuration too short");
            }
            return v[at++];
        }
        uint32_t u() {
            const int64_t x = next();
            if (x < 0 || x > UINT32_MAX) {
                fail("configuration value out of range");
            }
            return static_cast<uint32_t>(x);
        }
        void end() const {
            if (at != v.size()) {
                fail("configuration too long: " + std::to_string(v.size()) + " numbers, " + std::to_string(at) + " read");
            }
        }
    };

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
