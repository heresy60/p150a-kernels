// Registers a finished program with Kohaku-TT. The shared code (cpp/core, cpp/ops) knows no ktt headers and only receives this function.
// Split from torch_ops.cpp so that torch headers and device headers never meet in one file.
#include <ktt/extension/device.hpp>

#include "p150a/program.hpp"

namespace {
    void add(const std::string& name, p150a::Program program) {
        ktt::extension::register_program(
            name, [program = std::move(program)](const std::vector<ttnn::Tensor>& tensors, const ktt::extension::Numerics&) { return program(tensors); }
        );
    }
    const bool ready = [] {
        p150a::set_registrar(&add);
        return true;
    }();
}  // namespace
