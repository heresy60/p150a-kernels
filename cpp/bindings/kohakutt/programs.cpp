// Registers finished programs with Kohaku-TT. The shared code (cpp/core, cpp/ops) knows no ktt headers and only receives this function.
// Split from torch_ops.cpp so that torch headers and device headers never meet in one file.
#include "programs.hpp"

#include <map>
#include <mutex>

#include <ktt/extension/device.hpp>
#include <tt-metalium/hal.hpp>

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

    template <class Request>
    std::string prepared(const Request& request, const p150a::Card& card) {
        const auto plan = p150a::plan(request, card);
        // Kohaku-TT finds a program by its name alone, and the name does not say which card it was planned for
        static std::mutex mutex;
        static std::map<std::string, p150a::Card> known;
        std::lock_guard lock(mutex);
        const auto [at, fresh] = known.emplace(plan->name, card);
        if (at->second != card) throw std::logic_error("p150a_kernels: " + plan->name + " was planned for another card in this process");
        if (fresh) add(plan->name, plan->build);
        return plan->name;
    }
}  // namespace

p150a::Card p150a::open_card() {
    static const std::string chip = tt::tt_metal::hal::get_arch_name();
    const auto grid = ktt::extension::grid();
    return {chip, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y), budget_for(chip)};
}

std::string p150a::prepare(const RetileRequest& request, const Card& card) { return prepared(request, card); }

std::string p150a::describe(const RetileRequest& request, const Card& card) {
    const auto p = plan(request, card);
    return p->name + ": " + p->text;
}
