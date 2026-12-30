// Plans from named requests, without a device: what is accepted, what is refused and how, and what is remembered.   tests/cpp/run.sh host plan
#include <thread>

#include "check.hpp"
#include "p150a/plan.hpp"
#include "p150a/registry.hpp"

using namespace p150a;
using test::check, test::refused;

namespace {
    const Card card{"blackhole", 11, 10, budget_for("blackhole")};
    using Shape = std::vector<uint32_t>;
    RetileRequest request(Shape from, Shape to, Format in = Format::bf16, Format out = Format::fp32) { return {{std::move(from), in}, std::move(to), out}; }
}  // namespace

int main() {
    check("budget of the known chip", budget_for("blackhole") == 1343488);
    refused<Unsupported>("a chip without a measured budget is not guessed", [] { budget_for("wormhole_b0"); }, "wormhole_b0");
    check("with a budget given, another card is planned for", plan(request({1, 64, 256}, {2, 64, 128}), {"next", 14, 10, 1343488})->text.find("device 14x10") != std::string::npos);

    const auto p = plan(request({1, 64, 256}, {2, 64, 128}), card);
    check("inputs and outputs are those of the request", p->inputs == std::vector<TensorInfo>{{{1, 64, 256}, Format::bf16}} && p->outputs == std::vector<TensorInfo>{{{2, 64, 128}, Format::fp32}} && p->card == card);
    check("the name is the one that stats() and the records use", p->name == "p150a::retile,16,0,1", p->name);
    check("the plan is the one of the configuration", p->text == explain("retile", {16, 0, 1}, 11, 10, 1343488), p->text);
    check("all four pairs of formats", plan(request({32, 64}, {64, 32}, Format::fp32, Format::bf16), card)->name == "p150a::retile,2,1,0" && plan(request({32, 64}, {64, 32}, Format::fp32, Format::fp32), card)->name == "p150a::retile,2,1,1" &&
          plan(request({32, 64}, {64, 32}, Format::bf16, Format::bf16), card)->name == "p150a::retile,2,0,0");

    const auto turned = plan(request({32, 64}, {64, 32}), card), kept = plan(request({32, 64}, {32, 64}), card);
    check("the same program with outputs of another shape is another plan", turned->name == kept->name && turned->outputs[0].shape == Shape{64, 32} && kept->outputs[0].shape == Shape{32, 64});
    check("the same request is planned once", plan(request({32, 64}, {64, 32}), card) == turned);
    check("another grid is another plan", plan(request({32, 64}, {64, 32}), {"blackhole", 12, 10, 1343488}) != turned);

    const std::pair<std::string, RetileRequest> wrong[] = {
        {"bfp8 input", request({64, 64}, {64, 64}, Format::bfp8)}, {"bfp8 output", request({64, 64}, {64, 64}, Format::bf16, Format::bfp8)}, {"one dimension in", request({1024}, {32, 32})},
        {"one dimension out", request({32, 32}, {1024})}, {"nothing in it", request({0, 32}, {0, 32})}, {"another tile count", request({64, 64}, {64, 96})}, {"not a multiple of 32", request({63, 64}, {64, 63})},
        {"last dimension not a multiple of 32", request({64, 64}, {256, 16})}, {"a tile count above 32 bits", request({1u << 25, 1u << 25}, {1u << 25, 1u << 25})},
        {"a tile count that is 0 in 32 bits", request({1u << 21, 1u << 21}, {1u << 21, 1u << 21})}, {"a tile count that is 0 in 64 bits", request({1u << 31, 1u << 31, 1u << 12}, {1u << 31, 1u << 31, 1u << 12})}
    };
    for (const auto& [name, r] : wrong) {
        const auto once = refused<Unsupported>(name, [&] { plan(r, card); }), again = refused<Unsupported>(name + ", asked again", [&] { plan(r, card); });
        check(name + ", the same reason", once == again && !once.empty());
    }
    // A card that was not filled in completely is a mistake of the caller. As Unsupported it would send every call the slow way without a word
    for (const auto& [name, c] : {std::pair<std::string, Card>{"no budget", {"next", 14, 10}}, {"no columns", {"blackhole", 0, 10, 1343488}}, {"no rows", {"blackhole", 11, 0, 1343488}}, {"an empty card", {}}}) {
        refused<BadCall>(name, [&] { plan(request({32, 64}, {64, 32}), c); }, "Card");
    }
    refused<Unsupported>("no room", [] { plan(request({32, 64}, {64, 32}), {"blackhole", 11, 10, 1000}); }, "L1");

    std::vector<std::vector<std::shared_ptr<const Plan>>> seen(8);
    std::vector<std::thread> threads;
    for (auto& mine : seen) {
        threads.emplace_back([&mine] {
            for (uint32_t i = 0; i < 200; ++i) mine.push_back(plan(request({32, 32 * (i % 50 + 100)}, {32 * (i % 50 + 100), 32}), card));
        });
    }
    for (auto& t : threads) t.join();
    bool same = true;
    for (const auto& mine : seen) same &= mine == seen[0] && mine[0] == mine[50] && mine[3]->outputs[0].shape == Shape{32 * 103, 32};
    check("eight threads get the same plans", same);
    return test::finish();
}
