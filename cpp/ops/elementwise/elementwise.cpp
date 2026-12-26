// silu_bwd, gated_add, gate, swiglu and modulate, with the backward of gate and swiglu: several element-wise steps on bf16 tensors of one shape in one program. Each step rounds as in the stock operations; only the trips of intermediates to DRAM are gone.
#include "p150a/program.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        struct Pattern {
            const char* name;
            uint32_t inputs, vectors, outputs;  // vectors: [1, C] inputs used for every row. Tiles that hold only the first row are broadcast on the card
        };
        // Same order as the PATTERN numbers of the compute kernel.
        //   silu_bwd(G, x)  swiglu(u, v)  swiglu_bwd(G, u, v) -> du, dv  gate(y, z) = y * sigmoid(z)  gate_bwd(G, y, z) -> dy, dz
        //   gated_add(h, z; g) = h + g * z  modulate(n; a, b) = a * n + b
        constexpr Pattern patterns[] = {{"silu_bwd", 2, 0, 1}, {"swiglu", 2, 0, 1}, {"swiglu_bwd", 3, 0, 2}, {"gate", 2, 0, 1}, {"gate_bwd", 3, 0, 2}, {"gated_add", 2, 1, 1}, {"modulate", 1, 2, 1}};
        constexpr uint32_t depth = 4, cb_one = 3, cb_vector = 4, cb_out = 16, modulate = 6;
        // Configuration: formula, tile count, block (0 = automatic), way, wanted outputs (bits), width in tiles (with vector inputs)
        //   Way 0 calls the device functions of the stock operations one after another. Way 1 computes the same values in one SFPU function. Only gated_add differs there: way 1 rounds the sum once, to nearest even (elementwise_row_compute.cpp)
        struct Each {
            uint32_t id, tiles, block, way, need, width, cores, base, extra, rows, columns, l1;
        };
        Each plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Each e{};
            e.id = r.u(), e.tiles = r.u(), e.block = r.u(), e.way = r.u(), e.need = r.u(), e.width = r.u();
            if (e.id >= std::size(patterns) || !e.tiles || e.way > 1) fail("unknown configuration");
            const Pattern& p = patterns[e.id];
            if (!e.need || e.need >> p.outputs) fail("wanted outputs do not match");
            if (p.vectors ? !e.width || e.tiles % e.width : e.width != 0) fail("width does not match");
            if (!e.block) e.block = 8;
            e.cores = std::min(gx * gy, ceil_div(e.tiles, 4u)), e.base = e.tiles / e.cores, e.extra = e.tiles % e.cores;
            if (p.vectors) {  // Split down the columns like the stock operations, so each core reads only a few vector tiles
                e.rows = e.tiles / e.width;
                for (uint32_t i = 0, at = 0; i < e.cores; ++i) {
                    const uint32_t n = e.base + (i < e.extra ? 1 : 0);
                    e.columns = std::max(e.columns, (at + n - 1) / e.rows - at / e.rows + 1), at += n;
                }
            }
            e.l1 = ((p.inputs + p.outputs) * depth * e.block + 1 + p.vectors * e.columns) * 2048;
            if (e.l1 > budget) fail("no plan fits in L1");
            return e;
        }
        std::string text(const Each& e, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << patterns[e.id].name << " device " << gx << "x" << gy << " cores " << e.cores << " tiles " << e.base << "+" << (e.extra ? 1 : 0) << " block " << e.block << " way " << e.way << " need "
              << e.need << (e.width ? " width " + std::to_string(e.width) + " columns/core " + std::to_string(e.columns) : "") << " cb " << e.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Each e = plan(spec, topo.gx, topo.gy, topo.cb_budget());
            plan_text = text(e, topo.gx, topo.gy);
            const Pattern& p = patterns[e.id];
            const auto bf16 = tt::DataFormat::Float16_b;
            const uint32_t given = p.inputs + p.vectors;
            for (uint32_t i = 0; i < t.size(); ++i) {
                if (format_of(t[i]) != bf16) fail("only bf16 is accepted");
                if (t[i].buffer()->num_pages() != (i >= p.inputs && i < given ? e.width : e.tiles)) fail("tile count differs from the configuration");
            }
            std::vector<CoreRange> cores;
            KernelDescriptor::RuntimeArgs dm, cp;
            for (uint32_t i = 0, at = 0; i < e.cores; ++i) {
                const uint32_t n = e.base + (i < e.extra ? 1 : 0);
                const CoreCoord c(i % topo.gx, i / topo.gx);
                cores.emplace_back(c, c), dm.push_back({c, Args{at, n}}), cp.push_back({c, Args{n, e.rows ? at % e.rows : 0}});
                at += n;
            }
            const auto all = CoreRangeSet(cores).merge_ranges();
            ProgramDescriptor desc;
            Args common = {p.inputs, static_cast<uint32_t>(t.size()) - given, e.block, p.vectors, e.width, e.rows};
            for (const auto& x : t) common.push_back(x.buffer()->address());
            for (uint32_t i = 0; i < p.inputs; ++i) add_cb(desc, all, i, depth * e.block, bf16);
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
        const bool registered = add_op("elementwise", build, explain);
    }  // namespace
}  // namespace p150a
