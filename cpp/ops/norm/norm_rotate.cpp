// norm_rotate: RMS norm of a query or key over each head of 128 values, times a weight, rounded to bf16, and its rotary embedding; and the derivative for x.
// out = R(bf16(x * r * w)) with r = 1 / sqrt(mean(x^2) + eps) and R(y) = y*cos + S(y)*sin, S swaps the two halves. The tables come as halves, (L, 64) each: cos = [c, c], sin = [-s, s].
// A head is 4 tiles wide and a tile row of a head needs nothing from any other one. Such a group of 4 tiles is the unit of work, and tile i of x goes to tile i of the output.
// The tables are the same for every head, so each core keeps the few table rows that its groups need. How many is a run-time value, so sizes that need another number share the compiled kernels.
#include "p150a/tiles.hpp"

#include <bit>
#include <cmath>
#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t cb_x = 0, cb_d = 1, cb_cos = 2, cb_sin = 3, cb_weight = 4, cb_root = 5, cb_weight2 = 6, cb_grad = 7, cb_sum = 8, cb_out = 16, group = 4, depth = 3;
        constexpr auto small = tt::DataFormat::Float16_b, wide = tt::DataFormat::Float32;
        // Configuration: backward, number of groups, heads, format of the weight (0 = bf16, 1 = fp32), eps (bits of the fp32 value)
        struct NormRotate {
            bool backward;
            uint32_t groups, heads, tiles, table_rows;
            tt::DataFormat weight;
            float eps;
            Split split;
            uint32_t rows;  // table rows per core
            uint32_t l1;
        };
        // The buffers of a plan: number, tiles, format
        struct Buffer {
            uint32_t cb, tiles;
            tt::DataFormat format;
        };
        std::vector<Buffer> buffers(const NormRotate& p) {
            std::vector<Buffer> all{{cb_x, group * depth, small}, {cb_cos, 2 * p.rows, wide}, {cb_sin, 2 * p.rows, wide}, {cb_weight, 4, p.weight}, {cb_root, 1, wide}, {cb_weight2, 2, wide}, {cb_out, group * depth, small}};
            if (p.backward) all.insert(all.end(), {{cb_d, group * depth, small}, {cb_grad, group, wide}, {cb_sum, 1, wide}});
            return all;
        }
        NormRotate plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            NormRotate p{};
            const uint32_t backward = r.u();
            p.backward = backward, p.groups = r.u(), p.heads = r.u();
            const uint32_t weight = r.u();
            p.weight = weight ? wide : small, p.eps = std::bit_cast<float>(r.u());
            r.end();
            if (backward > 1 || weight > 1 || !p.heads || p.groups % p.heads || !std::isfinite(p.eps)) fail("unknown configuration");
            p.tiles = tile_total(uint64_t{p.groups} * group), p.table_rows = p.groups / p.heads;
            p.split = split_units(p.groups, 1, gx * gy);
            // The largest share of a core, starting anywhere within a row of heads
            const uint64_t share = uint64_t{p.split.base} + (p.split.extra ? 1 : 0);
            p.rows = static_cast<uint32_t>(std::min<uint64_t>((share + p.heads - 2) / p.heads + 1, p.table_rows));
            uint64_t l1 = 0;
            for (const auto& b : buffers(p)) l1 += uint64_t{b.tiles} * tt::tile_size(b.format);
            if (l1 > budget) fail("no plan fits in L1");
            p.l1 = static_cast<uint32_t>(l1);
            return p;
        }
        std::string text(const NormRotate& p, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << (p.backward ? "norm_rotate_bwd" : "norm_rotate") << " device " << gx << "x" << gy << " cores " << p.split.cores << " groups " << p.split.base << "+" << p.split.extra << " heads " << p.heads << " table rows " << p.rows
              << " weight " << (p.weight == wide ? "fp32" : "bf16") << " eps " << p.eps << " cb " << p.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        std::string literal(float v) {  // exact
            std::ostringstream o;
            o << std::hexfloat << v << "f";
            return o.str();
        }

        // Tensors: x, weight, cos, sin, output or x, weight, cos, sin, d, output
        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const NormRotate p = plan(spec, topo.gx, topo.gy, budget());
            plan_text = text(p, topo.gx, topo.gy);
            const Expected whole{small, p.tiles}, table{wide, uint64_t{p.table_rows} * 2};
            std::vector<Expected> expected{whole, {p.weight, 4}, table, table, whole};
            if (p.backward) expected.push_back(whole);
            check_tensors(t, expected);
            const auto width = [&](size_t i) { return static_cast<uint64_t>(t[i].logical_shape()[-1]); };
            if (width(0) != uint64_t{p.heads} * 128 || width(1) != 128 || width(2) != 64 || width(3) != 64 || width(4) != width(0) || width(t.size() - 1) != width(0)) fail("width differs from the configuration");
            const Placed on = place(p.split, topo.gx);
            ProgramDescriptor desc;
            for (const auto& b : buffers(p)) add_cb(desc, on.all, b.cb, b.tiles, b.format);
            const auto address = [&](size_t i) { return static_cast<uint32_t>(t[i].buffer()->address()); };
            const auto size = [](tt::DataFormat f) { return std::to_string(tt::tile_size(f)); };
            const auto [base, extra] = std::pair{p.split.base, p.split.extra};
            const std::vector<ttnn::Tensor> inputs(t.begin(), t.end() - 1);
            std::vector<uint32_t> reads;
            for (size_t i = 0; i < inputs.size(); ++i) reads.push_back(address(i));
            reads.insert(reads.end(), {base, extra, p.heads, p.table_rows, p.rows});
            std::vector<std::pair<std::string, std::string>> defines{{"PAGE_X", size(small)}, {"PAGE_WEIGHT", size(p.weight)}, {"PAGE_TABLE", size(wide)}};
            if (p.backward) defines.emplace_back("BACKWARD", "1");
            desc.kernels.push_back(data_kernel("norm_rotate_reader.cpp", 1, on.cores, on.number, reads, inputs, defines));
            desc.kernels.push_back(data_kernel("tiles_writer.cpp", 0, on.cores, on.number, {address(t.size() - 1), base, extra}, t.back(), {{"PAGE", size(small)}, {"BATCH", std::to_string(group)}, {"GROUP", std::to_string(group)}}));
            // The fp32 buffers go straight to the registers, otherwise they would lose digits on the way. The products are made in the registers too, so the fidelity has no effect
            std::vector<uint32_t> unpack_fp32{cb_cos, cb_sin, cb_root, cb_weight2};
            if (p.backward) unpack_fp32.insert(unpack_fp32.end(), {cb_grad, cb_sum});
            if (p.weight == wide) unpack_fp32.push_back(cb_weight);
            auto k = compute_kernel(p.backward ? "norm_rotate_bwd_compute.cpp" : "norm_rotate_compute.cpp", on.all, 1, {base, extra, p.heads, p.rows}, unpack_fp32, {{"NORM_EPS", literal(p.eps)}});
            k.runtime_args = on.number;
            desc.kernels.push_back(k);
            return desc;
        }
        const bool registered = add_op("norm_rotate", build, explain);
    }  // namespace
}  // namespace p150a
