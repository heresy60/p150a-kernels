// Torch registration: torch.ops.p150a.{launch, explain, set_budget, stats, reset_stats}, and one operation per kernel that has a named request, with plan_* to plan without a card.
// It only passes tensors; the device programs do the computing.
#include <ktt/extension/torch.hpp>
#include <torch/library.h>

#include "p150a/registry.hpp"
#include "programs.hpp"
#include "stored_inputs.hpp"

namespace {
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

    using p150a::Format;

    std::vector<uint32_t> shape(at::IntArrayRef sizes) {
        std::vector<uint32_t> out;
        for (const auto v : sizes) {
            if (v < 0 || v > UINT32_MAX) throw p150a::Unsupported("p150a_kernels: a size of " + std::to_string(v));
            out.push_back(static_cast<uint32_t>(v));
        }
        return out;
    }
    Format format(at::ScalarType t) {
        if (t == at::kBFloat16) return Format::bf16;
        if (t == at::kFloat) return Format::fp32;
        throw p150a::Unsupported(std::string("p150a_kernels: only bf16 and fp32 tensors, not ") + at::toString(t));
    }
    Format format(c10::string_view name) {
        for (const auto& [known, f] : {std::pair{"bf16", Format::bf16}, {"fp32", Format::fp32}, {"bfp8", Format::bfp8}}) if (name == known) return f;
        throw p150a::BadCall("p150a_kernels: unknown format " + std::string(name));
    }
    // A bfp8 tensor shows up as bf16 in its torch dtype
    p150a::TensorInfo info(const at::Tensor& t) { return {shape(t.sizes()), p150a::block_float(t) ? Format::bfp8 : format(t.scalar_type())}; }

    // Torch turns every C++ exception into a RuntimeError. So Unsupported goes back as a value, the second one, and BadCall becomes a ValueError. No caller has to read the words.
    template <class T, class F>
    std::tuple<T, std::string> answer(const F& f) {
        try {
            return {f(), ""};
        } catch (const p150a::Unsupported& e) {
            return {T{}, e.what()};
        } catch (const p150a::BadCall& e) {
            C10_THROW_ERROR(ValueError, e.what());
        }
    }

    std::tuple<std::vector<at::Tensor>, std::string> retile(const at::Tensor& a, at::IntArrayRef sizes, at::ScalarType dtype) {
        return answer<std::vector<at::Tensor>>([&] {
            const auto name = p150a::prepare(p150a::RetileRequest{info(a), shape(sizes), format(dtype)}, p150a::open_card());
            return ktt::extension::run(name, {a}, {{sizes.vec(), dtype}});
        });
    }
    std::tuple<std::string, std::string> plan_retile(at::IntArrayRef from, c10::string_view in, at::IntArrayRef sizes, c10::string_view out, c10::string_view chip, int64_t columns, int64_t rows, int64_t budget) {
        return answer<std::string>([&] {
            const p150a::Card card{std::string(chip), static_cast<uint32_t>(columns), static_cast<uint32_t>(rows), static_cast<uint32_t>(budget)};
            return p150a::describe(p150a::RetileRequest{{shape(from), format(in)}, shape(sizes), format(out)}, card);
        });
    }
}  // namespace

TORCH_LIBRARY(p150a, m) {
    m.def("launch(str op, Tensor[] inputs, int[] spec, int[] sizes, int[] dtypes) -> Tensor[]", &launch);
    m.def("explain(str op, int[] spec, int gx, int gy, int budget) -> str", &explain);
    m.def("retile(Tensor a, int[] sizes, ScalarType dtype) -> (Tensor[] out, str refused)", &retile);
    m.def("plan_retile(int[] shape, str format, int[] sizes, str out, str chip, int columns, int rows, int budget) -> (str text, str refused)", &plan_retile);
    m.def("set_budget(int bytes) -> ()", [](int64_t bytes) { p150a::set_budget(bytes); });
    m.def("stats() -> str", [] { return p150a::stats(); });
    m.def("reset_stats() -> ()", [] { p150a::reset_stats(); });
}
