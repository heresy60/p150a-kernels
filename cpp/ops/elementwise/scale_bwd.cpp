// 23e scale_bwd: backward of h + a * z and a * z + b, where a and b are [1, C] vectors used for every row. In one program: d * a, sum over the rows of d * z, and (for b) sum over the rows of d.
// The stock sum adds a whole column of tiles on one core from top to bottom, so here one core also takes whole columns and the sums have the same bits.
#include "p150a/program.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        constexpr uint32_t cb_d = 0, cb_z = 1, cb_one = 3, cb_vector = 4, cb_row = 5, cb_product = 6, cb_partial = 7, cb_out = 16, cb_sum = 17, depth = 2;
        // Configuration: rows and columns in tiles, shift (0 / 1: also the sum of d), tiles per step (0 = automatic)
        struct Bwd {
            uint32_t rows, columns, shift, step, cores, base, extra, l1;
        };
        Bwd plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Bwd b{};
            b.rows = r.u(), b.columns = r.u(), b.shift = r.u(), b.step = r.u();
            if (!b.rows || !b.columns || b.shift > 1) fail("unknown configuration");
            // With so few columns the stock sum cuts each column into pieces for several cores and adds in another order (seen on the card: 48 columns are cut in two, 112 are not)
            if (2 * b.columns <= gx * gy) fail("too few columns: the stock sum adds in another order");
            if (!b.step) b.step = 8;
            b.step = std::min(b.step, b.rows);
            b.cores = std::min(gx * gy, b.columns), b.base = b.columns / b.cores, b.extra = b.columns % b.cores;
            const uint32_t sums = 1 + b.shift;
            b.l1 = 4 * depth * b.step * 2048 + (1 + 2 + 1 + depth * sums) * 2048 + sums * 4096;
            if (b.l1 > budget) fail("no plan fits in L1");
            return b;
        }
        std::string text(const Bwd& b, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << "scale_bwd device " << gx << "x" << gy << " cores " << b.cores << " columns " << b.base << "+" << (b.extra ? 1 : 0) << " rows " << b.rows << " shift " << b.shift << " step " << b.step << " cb " << b.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        // Tensors: d, z, a, then the outputs d * a, sum of d * z, (sum of d)
        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Bwd b = plan(spec, topo.gx, topo.gy, topo.cb_budget());
            plan_text = text(b, topo.gx, topo.gy);
            const auto bf16 = tt::DataFormat::Float16_b;
            const uint32_t sums = 1 + b.shift;
            if (t.size() != 4 + sums) fail("output count differs from the configuration");
            for (uint32_t i = 0; i < t.size(); ++i) {
                if (format_of(t[i]) != bf16) fail("only bf16 is accepted");
                if (t[i].buffer()->num_pages() != (i == 0 || i == 1 || i == 3 ? b.rows * b.columns : b.columns)) fail("tile count differs from the configuration");
            }
            std::vector<CoreRange> cores;
            KernelDescriptor::RuntimeArgs dm, cp;
            for (uint32_t i = 0, at = 0; i < b.cores; ++i) {
                const uint32_t n = b.base + (i < b.extra ? 1 : 0);
                const CoreCoord c(i % topo.gx, i / topo.gx);
                cores.emplace_back(c, c), dm.push_back({c, Args{at, n}}), cp.push_back({c, Args{n}}), at += n;
            }
            const auto all = CoreRangeSet(cores).merge_ranges();
            ProgramDescriptor desc;
            for (const uint32_t cb : {cb_d, cb_z, cb_product, cb_out}) add_cb(desc, all, cb, depth * b.step, bf16);
            add_cb(desc, all, cb_one, 1, bf16), add_cb(desc, all, cb_vector, 2, bf16), add_cb(desc, all, cb_row, 1, bf16);
            add_cb(desc, all, cb_partial, sums, tt::DataFormat::Float32), add_cb(desc, all, cb_sum, depth * sums, bf16);
            Args common = {b.rows, b.columns, b.step, sums};
            for (const auto& x : t) common.push_back(x.buffer()->address());
            desc.kernels.push_back(data_kernel("scale_bwd_dm.cpp", 1, cores, dm, common, t[0], {{"READER", "1"}}));
            desc.kernels.push_back(data_kernel("scale_bwd_dm.cpp", 0, cores, dm, common, t[0]));
            auto k = compute_kernel("scale_bwd_compute.cpp", all, 3, {b.rows, b.step}, {cb_partial}, {{"SUMS", std::to_string(sums)}});
            k.runtime_args = cp;
            desc.kernels.push_back(k);
            return desc;
        }
        const bool registered = add_op("scale_bwd", build, explain);
    }  // namespace
}  // namespace p150a
