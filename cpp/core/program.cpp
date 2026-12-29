#include "p150a/program.hpp"

#include <map>
#include <memory>
#include <mutex>
#include <sstream>

#include <tt-metalium/circular_buffer_constants.h>

namespace p150a {
    namespace {
        struct Op {
            BuildFn build;
            ExplainFn explain;
        };
        struct Run {
            uint64_t calls = 0;
            std::string plan;
        };
        std::map<std::string, Op>& ops() {
            static std::map<std::string, Op> m;
            return m;
        }
        // Two locks, because a backend may build the program while it registers it: define() then holds the first one, and the program takes the second.
        std::mutex names_mutex, runs_mutex;
        std::map<std::string, std::string> names;  // configuration text -> registered name
        std::map<std::string, Run> runs;
        std::string dir;
        Registrar registrar = nullptr;
        const Op& find(const std::string& op) {
            const auto it = ops().find(op);
            if (it == ops().end()) {
                fail("unknown operation " + op);
            }
            return it->second;
        }
    }  // namespace

    bool add_op(const std::string& op, BuildFn build, ExplainFn explain) {
        ops()[op] = {build, explain};
        return true;
    }
    void set_registrar(Registrar r) {
        registrar = r;
    }
    void set_kernel_dir(const std::string& d) {
        dir = d;
    }
    std::string kernel_path(const std::string& file) {
        return dir + "/" + file;
    }

    std::string define(const std::string& op, const Spec& spec) {
        std::ostringstream key;
        key << "p150a::" << op;
        for (const auto v : spec) {
            key << "," << v;
        }
        const std::string name = key.str();
        std::lock_guard lock(names_mutex);
        if (names.count(name)) {
            return name;
        }
        const BuildFn build = find(op).build;
        if (!registrar) {
            fail("no backend to register the program with");
        }
        registrar(name, [=](const std::vector<ttnn::Tensor>& tensors) {
            std::string plan;
            auto desc = build(spec, tensors, plan);
            std::lock_guard inner(runs_mutex);
            auto& run = runs[name];
            ++run.calls;
            run.plan = plan;
            return desc;
        });
        names[name] = name;
        return name;
    }

    std::string explain(const std::string& op, const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
        return find(op).explain(spec, gx, gy, budget);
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
        // The program cache of Kohaku-TT does not look at the number of arguments and just swaps them in. This makes a different count a different program.
        size_t most = 0;
        for (const auto& [core, list] : args) {
            most = std::max(most, list.size());
        }
        k.defines.emplace_back("P150A_ARGS", std::to_string(common.size()) + "_" + std::to_string(most));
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
        k.defines.emplace_back("P150A_ARGS", std::to_string(common.size()));
        k.config = c;
        return k;
    }
}  // namespace p150a
