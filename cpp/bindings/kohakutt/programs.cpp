// Registers the programs of finished plans with Kohaku-TT. The shared code (cpp/core, cpp/ops) knows no ktt headers.
// Split from torch_ops.cpp so that torch headers and device headers never meet in one file.
#include "programs.hpp"

#include <map>
#include <mutex>

#include <ktt/extension/device.hpp>
#include <tt-metalium/hal.hpp>

#include "p150a/plan.hpp"

namespace {
    std::shared_ptr<const p150a::Plan> plan_of(const p150a::Request& request, const p150a::Card& card) {
        return std::visit([&](const auto& r) { return p150a::plan(r, card); }, request);
    }

    p150a::Planned without_program(const p150a::Plan& plan) { return {plan.name, plan.text, plan.tuning, plan.inputs, plan.outputs}; }
}  // namespace

p150a::Card p150a::open_card() {
    static const std::string chip = tt::tt_metal::hal::get_arch_name();
    const auto grid = ktt::extension::grid();
    return {chip, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y), budget_for(chip)};
}

p150a::Planned p150a::describe(const Request& request, const Card& card) { return without_program(*plan_of(request, card)); }

p150a::Planned p150a::prepare(const Request& request) {
    const auto card = open_card();
    const auto plan = plan_of(request, card);
    // Kohaku-TT finds a program by its name alone, and the name does not say which card it was planned for
    static std::mutex mutex;
    static std::map<std::string, Card> known;
    std::lock_guard lock(mutex);
    const auto at = known.find(plan->name);
    if (at == known.end()) {
        ktt::extension::register_program(plan->name, [plan](const std::vector<ttnn::Tensor>& tensors, const ktt::extension::Numerics&) { return plan->build(tensors); });
        known.emplace(plan->name, card);
    } else if (at->second != card) {
        throw std::runtime_error("p150a_kernels: " + plan->name + " was planned for another card in this process");
    }
    return without_program(*plan);
}
