// Torch registration: torch.ops.p150a.{launch, explain, set_budget, stats, reset_stats}. It only passes tensors; the device programs do the computing.
#include <dlfcn.h>

#include <ktt/extension/torch.hpp>
#include <torch/library.h>

#include "p150a/registry.hpp"
#include "stored_inputs.hpp"

namespace {
    std::string here() {
        Dl_info info;
        dladdr(reinterpret_cast<void*>(&here), &info);
        const std::string so = info.dli_fname;
        return so.substr(0, so.rfind('/'));
    }

    // sizes: [number of axes, sizes...] for each output. dtypes: the at::ScalarType number of each output.
    std::vector<at::Tensor> launch(c10::string_view op, at::TensorList inputs, at::IntArrayRef spec, at::IntArrayRef sizes, at::IntArrayRef dtypes) {
        std::vector<ktt::extension::Output> outs;
        size_t at = 0;
        for (const auto d : dtypes) {
            const int64_t rank = sizes.at(at++);
            std::vector<int64_t> dims;
            for (int64_t i = 0; i < rank; ++i) dims.push_back(sizes.at(at++));
            outs.push_back({dims, static_cast<at::ScalarType>(d)});
        }
        for (const auto& t : inputs) {
            TORCH_CHECK(t.device() == inputs[0].device(), "p150a_kernels: inputs are on different devices");
        }
        const p150a::KeepStored keep(inputs);
        return ktt::extension::run(p150a::define(std::string(op), spec.vec()), inputs, outs);
    }
    std::string explain(c10::string_view op, at::IntArrayRef spec, int64_t gx, int64_t gy, int64_t budget) {
        return p150a::explain(std::string(op), spec.vec(), gx, gy, budget);
    }
}  // namespace

TORCH_LIBRARY(p150a, m) {
    p150a::set_kernel_dir(here() + "/kernels");
    m.def("launch(str op, Tensor[] inputs, int[] spec, int[] sizes, int[] dtypes) -> Tensor[]", &launch);
    m.def("explain(str op, int[] spec, int gx, int gy, int budget) -> str", &explain);
    m.def("set_budget(int bytes) -> ()", [](int64_t bytes) { p150a::set_budget(bytes); });
    m.def("stats() -> str", [] { return p150a::stats(); });
    m.def("reset_stats() -> ()", [] { p150a::reset_stats(); });
}
