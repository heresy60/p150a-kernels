// Plans from named requests, without a device: what is accepted, what is refused and how, and what is remembered.   tests/cpp/run.sh host plan
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

#include "check.hpp"
#include "p150a/checks.hpp"
#include "p150a/plan.hpp"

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
    check("the text says how the work is laid out", p->text.find("device 11x10") != std::string::npos && p->text.find("tiles") != std::string::npos, p->text);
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
    for (const auto& [name, c] : {std::pair<std::string, Card>{"no budget", {"next", 14, 10}}, {"no columns", {"blackhole", 0, 10, 1343488}}, {"no rows", {"blackhole", 11, 0, 1343488}}, {"an empty card", {}}, {"2^32 cores", {"next", 1u << 16, 1u << 16, 1343488}}}) {
        refused<BadCall>(name, [&] { plan(request({32, 64}, {64, 32}), c); }, "Card");
    }
    refused<Unsupported>("no room", [] { plan(request({32, 64}, {64, 32}), {"blackhole", 11, 10, 1000}); }, "L1");

    // One right call for every kernel, and next to it what differs from it in one thing
    constexpr auto bf = Format::bf16, fp = Format::fp32, blocks = Format::bfp8;
    constexpr auto level = Fidelity::HiFi2;
    const TensorInfo x{{1, 64, 128}, bf}, w{{128, 64}, bf}, g{{1, 64, 64}, bf}, w1{{2, 2}, fp}, w2{{64, 32}, fp};
    const Request right[] = {
        AddCastRequest{x, {{1, 64, 128}, fp}}, RotateRequest{x, {{64, 128}, fp}, {{64, 128}, fp}, {1, 64, 128}}, ElementwiseRequest{Elementwise::swiglu, {x, x}, {}}, ScaleBwdRequest{x, x, {{1, 1, 128}, bf}, true},
        SituRequest{x, {}}, NormRotateRequest{x, {{128}, bf}, {{64, 64}, fp}, {{64, 64}, fp}, {}}, TileMapGemmRequest{{x}, {w}, TileMap::concat, {}, {level}}, SumGemmRequest{{{x, {w}}, {x, {w}}}, false, {level}},
        MultiGemmRequest{x, {{w}, {{{128, 32}, bf}}}, {level}}, MmMixRequest{x, {w2}, w1, 2, {1, 64, 64}, false, true, {}, {level}}, LoraUpBwdRequest{g, {{1, 64, 17}, fp}, {{{17, 64}, fp}}, level}, MixRequest{x, w1, false, SliceLayout::flat, {}, fp, level},
        TokenGramRequest{x, g, 64, 32, fp, {level}}, SliceGramRequest{g, g, 2, 2, 32, {level}}, DiagonalsRequest{{{64, 64}, fp}}, LokrFusedRequest{g, x, w1, {w2}, {}, level}, PreciseAttentionRequest{{{4, 96, 32}, fp}, {{4, 96, 32}, fp}, {{2, 96, 32}, fp}, {{2, 96, 32}, fp}},
        OrdinaryAttentionRequest{{{4, 96, 32}, bf}, {{4, 96, 32}, bf}, {{2, 96, 32}, bf}, {{2, 96, 32}, bf}, {{4, 96, 32}, bf}, {{4, 96}, fp}, {}, {}, level}
    };
    const auto ask = [&](const Request& r) { return std::visit([&](const auto& v) { return plan(v, card); }, r); };
    std::vector<std::string> names;
    for (const auto& r : right) {
        const auto q = ask(r);
        names.push_back(q->name);
        check("accepted: " + q->name.substr(0, 60), !q->inputs.empty() && !q->outputs.empty() && q->build && ask(r) == q);
    }
    std::sort(names.begin(), names.end());
    check("they are different programs", std::adjacent_find(names.begin(), names.end()) == names.end());

    // What changes the program has to change its name too, or a cache that goes by the name runs the wrong one
    {
        const auto gram = [&](Format out) { return Request{TokenGramRequest{x, g, 64, 32, out, {level}}}; };
        const auto swiglu_bwd = [&](bool first, bool second) { return Request{ElementwiseRequest{Elementwise::swiglu_bwd, {x, x, x}, {}, first, second}}; };
        const auto one = [&](Weight b, GemmOptions o) { return Request{TileMapGemmRequest{{{{128, 128}, bf}}, std::move(b), TileMap::concat, {}, o}}; };
        const auto attention = [&](std::optional<Real> scale, RingLayout rings) {
            const TensorInfo t{{2, 96, 32}, fp};
            return Request{PreciseAttentionRequest{t, t, t, t, {}, scale, true, true, false, Fidelity::HiFi4, std::move(rings)}};
        };
        const TensorInfo square{{128, 128}, bf};
        const std::tuple<std::string, Request, Request> pairs[] = {
            {"the format of the output of token_gram", gram(bf), gram(fp)}, {"which gradient is wanted", swiglu_bwd(true, false), swiglu_bwd(false, true)}, {"the direction of a square weight", one({square}, {level}), one({square, true}, {level})},
            {"the K block", one({square}, {level, {}, 4}), one({square}, {level, {}, 2})}, {"the format of the output of a product", one({square}, {level, bf}), one({square}, {level, fp})},
            {"the direction of a square w1", MixRequest{x, w1, false, SliceLayout::flat, {}, fp, level}, MixRequest{x, w1, true, SliceLayout::flat, {}, fp, level}}, {"a scale that differs in its last bit", attention(0.5f, {}), attention(std::nextafter(0.5f, 1.0f), {})},
            {"the order of a ring", attention({}, {{{{0, 0}, {1, 0}, {1, 1}}}}), attention({}, {{{{0, 0}, {1, 1}, {1, 0}}}})}, {"the constants of SiTU", SituRequest{x, {}, 25, 4}, SituRequest{x, {}, 25, 5}}
        };
        for (const auto& [name, a, b] : pairs) check("in the name: " + name, ask(a)->name != ask(b)->name, ask(a)->name.substr(0, 80));
    }

    const auto product = [&](TensorInfo a, Weight b, GemmOptions o) { return Request{TileMapGemmRequest{{std::move(a)}, std::move(b), TileMap::concat, {}, o}}; };
    struct Wrong { std::string name; Request r; bool mistake; std::string says; };  // mistake: BadCall
    const uint32_t many = 1u << 21;                                                // 65536 tiles
    const std::vector<Wrong> list{
        {"63 rows for a table of 64", RotateRequest{{{1, 63, 128}, bf}, {{64, 128}, fp}, {{64, 128}, fp}, {1, 64, 128}}, false, "32 rows"},
        {"rows of modulate that do not fill their tiles", ElementwiseRequest{Elementwise::modulate, {{{63, 128}, bf}}, {{{1, 128}, bf}, {{1, 128}, bf}}}, false, "32"},
        {"one input too few", ElementwiseRequest{Elementwise::swiglu, {x}, {}}, true, "2 inputs"},
        {"no fidelity was given", product(x, {w}, {}), true, "no fidelity"},
        {"LoFi", product(x, {w}, {Fidelity::LoFi}), false, "LoFi"},
        {"a fidelity that was not tested", LokrFusedRequest{g, x, w1, {w2}, {}, Fidelity::HiFi3}, false, "not tested in HiFi3"},
        {"a fidelity that does not exist", product(x, {w}, {Fidelity(7)}), true, "unknown fidelity"},
        {"K of X and W differ", product(x, {{{96, 64}, bf}}, {level}), true, "K 128"},
        {"W the wrong way round", product(x, {w, true}, {level}), true, "K 128"},
        {"K is not a multiple of 32", product({{64, 33}, bf}, {{{33, 64}, bf}}, {level}), false, "multiple of 32"},
        {"an empty X", product({{0, 128}, bf}, {w}, {level}), true, "empty"},
        {"X of whole numbers", product({{64, 128}, Format::other}, {w}, {level}), false, "bf16"},
        {"a map that does not exist", TileMapGemmRequest{{x}, {w}, TileMap(7), {}, {level}}, true, "unknown map"},
        {"a layout with some places left at 0", product(x, {w}, {level, {}, 4, {.bm = 2, .nbh = 1, .sh = 1, .sw = 1}}), true, "layout"},
        {"a layout with only the number of blocks", product(x, {w}, {level, {}, 4, {.nbh = 2}}), true, "layout"},
        {"more blocks than there is work", product(x, {w}, {level, {}, 4, {1, 1, 2, 2, 1, 1}}), false, "layout"},
        {"one product that is rounded to bf16 and comes out in fp32", SumGemmRequest{{{{{1, 64, 128}, fp}, {w}, bf}}, false, {level, fp}}, false, "rounded"},
        {"a layout with more rows of cores than there are", product({{1, 6400, 128}, bf}, {w}, {level, {}, 4, {1, 1, 1, 1, 1, 1, 0, 0, false}}), false, "layout"},
        {"a sum whose N differ", SumGemmRequest{{{x, {w}}, {x, {{{128, 32}, bf}}}}, false, {level}}, true, "same N"},
        {"w1 in bf16", MmMixRequest{x, {w2}, TensorInfo{{2, 2}, bf}, 2, {1, 64, 64}, false, false, {}, {level}}, false, "w1"},
        {"LoKr with an output of another size", MmMixRequest{x, {w2}, w1, 2, {1, 64, 96}, false, false, {}, {level}}, true, "tiles"},
        {"rank 257", LoraUpBwdRequest{g, {{1, 64, 257}, fp}, {{{257, 64}, fp}}, level}, false, "256"},
        {"B of another rank", LoraUpBwdRequest{g, {{1, 64, 17}, fp}, {{{16, 64}, fp}}, level}, true, "do not match"},
        {"diagonals of bf16", DiagonalsRequest{{{64, 64}, bf}}, false, "fp32"},
        {"diagonals of half a tile", DiagonalsRequest{{{64, 48}, fp}}, false, "diagonals"},
        {"diagonals of two matrices", DiagonalsRequest{{{2, 64, 64}, fp}}, false, "one fp32 matrix"},
        {"diagonals of 33 columns of tiles", DiagonalsRequest{{{64, 33 * 32}, fp}}, false, "1 to 32"},
        {"diagonals of nothing", DiagonalsRequest{{{0, 64}, fp}}, false, "1 to 32"},
        {"64 tokens for a ring", PreciseAttentionRequest{{{4, 64, 32}, fp}, {{4, 64, 32}, fp}, {{4, 64, 32}, fp}, {{4, 64, 32}, fp}}, false, "65 tokens"},
        {"rings of different lengths", PreciseAttentionRequest{{{4, 96, 32}, fp}, {{4, 96, 32}, fp}, {{4, 96, 32}, fp}, {{4, 96, 32}, fp}, {}, {}, true, true, false, Fidelity::HiFi4, {{{{0, 0}, {1, 0}, {1, 1}}, {{2, 0}, {3, 0}}}}}, true, "equally long"},
        {"a core in two rings", PreciseAttentionRequest{{{4, 96, 32}, fp}, {{4, 96, 32}, fp}, {{4, 96, 32}, fp}, {{4, 96, 32}, fp}, {}, {}, true, true, false, Fidelity::HiFi4, {{{{0, 0}, {1, 0}}, {{0, 0}, {3, 0}}}}}, true, "two places"},
        {"a bfp8 tensor in an fp32 kernel", AddCastRequest{x, {{1, 64, 128}, blocks}}, false, "fp32"},
        // Numbers that overflow. The library is built with -O0 too for these (tests/run.sh), where nothing hides a division by 0
        {"a block whose bytes need more than 32 bits", ElementwiseRequest{Elementwise::swiglu, {x, x}, {}, true, true, {}, 1u << 20}, false, "L1"},
        {"65536 x 65536 tiles of output", TokenGramRequest{{{32, many}, bf}, {{32, many}, bf}, many, many, fp, {level}}, false, ""},
        {"a layout whose blocks need more than 32 bits", product(x, {w}, {level, {}, 4, {1u << 31, 1u << 31, 2, 2, 1, 1}}), false, "layout"},
        {"a weight with 2^32 rows of tiles in all", product({{1u << 31, 1u << 31, 32, 128}, bf}, {w}, {level}), false, ""},
        {"a layout with 2^32 blocks", product({{32, 32}, bf}, {{{32, 32}, bf}}, {level, {}, 1, {1, 1, 1u << 16, 1u << 16, 1, 1}}), false, "layout"},
        {"a layout whose bytes are 4096 in 64 bits", product({{32, 64}, bf}, {{{64, 32}, bf}}, {level, fp, 1, {(1u << 26) - 1, (1u << 26) - 1, 1, 1, 1, 1}}), false, "L1"},
        {"slices whose elements are 0 in 64 bits", SliceGramRequest{{{32, 1u << 29}, bf}, {{32, 1u << 29}, bf}, 1, 1u << 30, 1u << 29, {level}}, false, "too large"},
        {"d and z with 2^32 tiles", ScaleBwdRequest{{{many, many}, bf}, {{many, many}, bf}, {{many}, bf}}, false, "tiles"},
        {"a left product with 2^32 tiles of output", MixRequest{{{1u << 28, 32, 32}, bf}, {{16, 1}, fp}, false, SliceLayout::stacked, {}, fp, level}, false, "tiles"},
        {"a weight with 2^32 tiles", product({{32, many}, bf}, {{{many, many}, bf}}, {level}), false, "tiles"}
    };
    for (const auto& c : list) {
        if (c.mistake) refused<BadCall>(c.name, [&] { ask(c.r); }, c.says);
        else refused<Unsupported>(c.name, [&] { ask(c.r); }, c.says);
    }

    refused<BadCall>("a group of kernels that does not exist", [] { check_fidelity(Tested(9), level); }, "unknown group");
    refused<Unsupported>("4 GiB of L1 are not enough for a block that needs more", [&] { plan(std::get<TileMapGemmRequest>(product({{32, 64}, bf}, {{{64, 32}, bf}}, {level, fp, 1, {1u << 12, 1u << 12, 1, 1, 1, 1}})), {"next", 11, 10, UINT32_MAX}); }, "L1");
    // The number of blocks to choose from grows with the tensor
    const auto start = std::chrono::steady_clock::now();
    const auto longest = ask(product({{UINT32_MAX, 32, 32}, bf}, {{{32, 32}, bf}}, {level, {}, 0, {.columns = 1, .rows = 1}}));
    check("the longest product is planned in a second", std::chrono::steady_clock::now() - start < std::chrono::seconds(1), longest->text);

    check("LoKr with x in fp32 gives fp32, like every product", ask(MmMixRequest{{{1, 64, 128}, fp}, {w2}, w1, 2, {1, 64, 64}, false, false, {}, {level}})->outputs[0].format == fp);
    const auto sum = [&](uint32_t all, uint32_t own) { return ask(SumGemmRequest{{{x, {w}, {}, own}, {x, {w}}}, false, {level, {}, all}})->text; };
    check("the K block of the options holds for the products without one", sum(2, 1).find(" kb 1/4 2/4 ") != std::string::npos && sum(0, 1).find(" kb 1/4 4/4 ") != std::string::npos, sum(2, 1));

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
