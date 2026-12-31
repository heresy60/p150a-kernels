// silu_bwd, gated_add, gate, swiglu and modulate, with the backward of gate and swiglu: several element-wise steps on bf16 tensors of one shape in one program. Each step rounds as in the stock operations; only the trips of intermediates to DRAM are gone.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <bit>
#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        struct Pattern {
            uint32_t inputs, vectors, outputs;  // vectors: [1, C] inputs used for every row. Tiles that hold only the first row are broadcast on the card
            uint32_t way;  // the faster one (tests/card/card_elementwise.py). gated_add: the one that rounds like the stock sum
        };
        // In the order of enum Elementwise and of the PATTERN numbers of the compute kernel.
        constexpr Pattern patterns[] = {{2, 0, 1, 1}, {2, 0, 1, 0}, {3, 0, 2, 1}, {2, 0, 1, 0}, {3, 0, 2, 0}, {2, 1, 1, 0}, {1, 2, 1, 1}};
        static_assert(std::size(patterns) == elementwise_names.size());
        constexpr uint32_t depth = 4, cb_one = 3, cb_vector = 4, cb_out = 16, modulate = uint32_t(Elementwise::modulate);
        // The reader adds a block to an input CB only when all of it fits, and elementwise_row_compute.cpp asks for up to row_group tiles at once. So the CB has to hold that many
        // even when it lacks one tile of room for the next block. With depth * block alone a block of 1 gave 4 tiles, and both sides waited forever
        constexpr uint32_t row_group = 7;
        uint64_t input_tiles(bool row, uint32_t block) { return uint64_t{block} * std::max(depth, row ? 1 + ceil_div(row_group - 1, block) : depth); }
        // Way 0 calls the device functions of the stock operations one after another. Way 1 computes the same values in one SFPU function. Only gated_add differs there: way 1 rounds the sum once, to nearest even (elementwise_row_compute.cpp)
        struct Each {
            uint32_t id, tiles, block, way, need, width, cores, base, extra, rows, columns, l1, held;  // need: one bit for each wanted output. width in tiles, 0 without vectors. held: tiles of an input CB
        };
        std::string text(const Each& e, const Card& card) {
            std::ostringstream o;
            o << elementwise_names[e.id] << device_text(card) << e.cores << " tiles " << e.base << "+" << (e.extra ? 1 : 0) << " block " << e.block << " way " << e.way << " need "
              << e.need << (e.width ? " width " + std::to_string(e.width) + " columns/core " + std::to_string(e.columns) : "") << " cb " << e.l1;
            return o.str();
        }

        ProgramDescriptor build(const Each& e, uint32_t gx, const std::vector<ttnn::Tensor>& t) {
            const Pattern& p = patterns[e.id];
            const auto bf16 = tt::DataFormat::Float16_b;
            const uint32_t given = p.inputs + p.vectors;
            std::vector<Expected> expected(given + std::popcount(e.need), {bf16, e.tiles});
            for (uint32_t i = p.inputs; i < given; ++i) expected[i].tiles = e.width;
            check_tensors(t, expected);
            std::vector<CoreRange> cores;
            KernelDescriptor::RuntimeArgs dm, cp;
            for (uint32_t i = 0, at = 0; i < e.cores; ++i) {
                const uint32_t n = e.base + (i < e.extra ? 1 : 0);
                const CoreCoord c(i % gx, i / gx);
                cores.emplace_back(c, c), dm.push_back({c, Args{at, n}}), cp.push_back({c, Args{n, e.rows ? at % e.rows : 0}});
                at += n;
            }
            const auto all = CoreRangeSet(cores).merge_ranges();
            ProgramDescriptor desc;
            Args common = {p.inputs, static_cast<uint32_t>(t.size()) - given, e.block, p.vectors, e.width, e.rows};
            for (const auto& x : t) common.push_back(x.buffer()->address());
            for (uint32_t i = 0; i < p.inputs; ++i) add_cb(desc, all, i, e.held, bf16);
            add_cb(desc, all, cb_one, 1, bf16);
            for (uint32_t i = 0; i < p.vectors; ++i) add_cb(desc, all, cb_vector + i, e.columns, bf16);
            for (uint32_t i = 0; i < p.outputs; ++i) {
                if (e.need >> i & 1) add_cb(desc, all, cb_out + i, depth * e.block, bf16), common.push_back(cb_out + i);
            }
            if (common.size() != 6 + t.size() + t.size() - given) fail("output count differs from the configuration");
            desc.kernels.push_back(data_kernel("elementwise_dm.cpp", 1, cores, dm, common, t[0], {{"READER", "1"}}));
            desc.kernels.push_back(data_kernel("elementwise_dm.cpp", 0, cores, dm, common, t[0]));
            // Same-shape stock operations (bf16 in TT-NN and Kohaku-TT) use a 16-bit DST, so every step rounds there. Only the addition of modulate (the broadcast of Kohaku-TT) runs in a 32-bit DST and rounds in the packer
            const std::vector<std::pair<std::string, std::string>> defines = {{"PATTERN", std::to_string(e.id)}, {"WAY", std::to_string(e.way)}, {"NEED", std::to_string(e.need)}};
            auto k = compute_kernel(p.vectors ? "elementwise_row_compute.cpp" : "elementwise_compute.cpp", all, 3, p.vectors ? Args{e.rows} : Args{}, {}, defines, e.id == modulate && !e.way);
            k.runtime_args = cp;
            desc.kernels.push_back(k);
            return desc;
        }

        Plan make(const ElementwiseRequest& r, const Card& card) {
            if (size_t(r.formula) >= std::size(patterns)) bad_call("elementwise: unknown formula");
            const Pattern& p = patterns[size_t(r.formula)];
            const std::string name = elementwise_names[size_t(r.formula)];
            if (r.inputs.size() != p.inputs || r.vectors.size() != p.vectors) bad_call(name + ": " + std::to_string(p.inputs) + " inputs and " + std::to_string(p.vectors) + " vectors");
            const Shape& a = r.inputs[0].shape;
            std::vector<TensorInfo> inputs = r.inputs;
            inputs.insert(inputs.end(), r.vectors.begin(), r.vectors.end());
            for (const auto& t : inputs) if (t.format != Format::bf16) unsupported(name + ": only bf16");
            for (const auto& t : r.inputs) if (a.size() < 2 || !elements(a) || t.shape != a) unsupported(name + ": only tensors of the same shape with at least 2 dimensions");
            for (const auto& v : r.vectors) if (!is_vector(v.shape, a.back())) unsupported(name + ": a vector may only have its last dimension");
            if (r.formula == Elementwise::modulate && a.end()[-2] % 32) unsupported("modulate: rows are not a multiple of 32");  // adding b makes the unused rows of a tile non-zero
            Each e{};
            e.id = uint32_t(r.formula), e.way = r.way.value_or(p.way), e.need = uint32_t{r.first} | uint32_t{r.second && p.outputs > 1} << 1;
            if (e.way > 1) unsupported(name + ": way 0 or 1");
            if (!e.need) unsupported(name + ": no output is wanted");
            const uint32_t width = tiles_across(a.back());
            e.tiles = tile_total(times(rows_of(a), width)), e.block = r.block ? r.block : 8;
            e.cores = std::min(card.columns * card.rows, ceil_div(e.tiles, 4u)), e.base = e.tiles / e.cores, e.extra = e.tiles % e.cores;
            if (p.vectors) {  // Split down the columns like the stock operations, so each core reads only a few vector tiles
                e.width = width, e.rows = e.tiles / width;
                for (uint32_t i = 0, at = 0; i < e.cores; ++i) {
                    const uint32_t n = e.base + (i < e.extra ? 1 : 0);
                    e.columns = std::max(e.columns, (at + n - 1) / e.rows - at / e.rows + 1), at += n;
                }
            }
            const uint64_t held = input_tiles(p.vectors, e.block);
            const uint64_t l1 = (p.inputs * held + p.outputs * depth * uint64_t{e.block} + 1 + uint64_t{p.vectors} * e.columns) * 2048;
            if (l1 > card.budget) unsupported(name + ": no plan fits in L1");
            e.l1 = static_cast<uint32_t>(l1), e.held = static_cast<uint32_t>(held);
            return planned(card, "elementwise", {e.id, e.tiles, r.block, e.way, e.need, e.width}, text(e, card), inputs, std::vector<TensorInfo>(std::popcount(e.need), r.inputs[0]),
                [e, gx = card.columns](const std::vector<ttnn::Tensor>& t) { return build(e, gx, t); });
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const ElementwiseRequest& request, const Card& card) { return remembered(request, card, make); }

    std::vector<ttnn::Tensor> elementwise(Elementwise formula, const std::vector<ttnn::Tensor>& inputs, const std::vector<ttnn::Tensor>& vectors, bool first, bool second) {
        ElementwiseRequest r{formula, {}, {}, first, second};
        for (const auto& t : inputs) r.inputs.push_back(info_of(t));
        for (const auto& t : vectors) r.vectors.push_back(info_of(t));
        std::vector<ttnn::Tensor> all = inputs;
        all.insert(all.end(), vectors.begin(), vectors.end());
        const Card card = card_of(all.empty() ? ttnn::Tensor() : all[0]);
        return run(*plan(r, card), all);
    }
}  // namespace p150a
