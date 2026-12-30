// scale_bwd: backward of h + a * z and a * z + b, where a and b are [1, C] vectors used for every row. In one program: d * a, sum over the rows of d * z, and (for b) sum over the rows of d.
// One core takes whole columns of tiles and adds them from top to bottom. The stock sum does the same if there are enough columns, and then the bits are the same.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        constexpr uint32_t cb_d = 0, cb_z = 1, cb_one = 3, cb_vector = 4, cb_row = 5, cb_product = 6, cb_partial = 7, cb_out = 16, cb_sum = 17, depth = 2;
        struct Bwd {
            uint32_t rows, columns, shift, step, cores, base, extra, l1;  // rows and columns in tiles. shift 0 or 1: also the sum of d
        };
        std::string text(const Bwd& b, const Card& card) {
            std::ostringstream o;
            o << "scale_bwd" << device_text(card) << b.cores << " columns " << b.base << "+" << (b.extra ? 1 : 0) << " rows " << b.rows << " shift " << b.shift << " step " << b.step << " cb " << b.l1;
            return o.str();
        }

        // Tensors: d, z, a, then the outputs d * a, sum of d * z, (sum of d)
        ProgramDescriptor build(const Bwd& b, uint32_t gx, const std::vector<ttnn::Tensor>& t) {
            const auto bf16 = tt::DataFormat::Float16_b;
            const uint32_t sums = 1 + b.shift;
            const Expected all_rows{bf16, uint64_t(b.rows) * b.columns}, row{bf16, b.columns};
            std::vector<Expected> expected{all_rows, all_rows, row, all_rows};
            expected.resize(4 + sums, row);
            check_tensors(t, expected);
            std::vector<CoreRange> cores;
            KernelDescriptor::RuntimeArgs dm, cp;
            for (uint32_t i = 0, at = 0; i < b.cores; ++i) {
                const uint32_t n = b.base + (i < b.extra ? 1 : 0);
                const CoreCoord c(i % gx, i / gx);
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

        Plan make(const ScaleBwdRequest& r, const Card& card) {
            const Shape& d = r.d.shape;
            for (const auto& t : {r.d, r.z, r.a}) if (t.format != Format::bf16) unsupported("scale_bwd: only bf16");
            if (d.size() < 2 || !elements(d) || r.z.shape != d || !is_vector(r.a.shape, d.back())) unsupported("scale_bwd: d and z of one shape and a vector with only its last dimension");
            if (d.end()[-2] % 32 || elements(d) != times(d.end()[-2], d.back())) unsupported("scale_bwd: one matrix whose rows are a multiple of 32, not " + shape_text(d));
            Bwd b{};
            b.rows = d.end()[-2] / 32, b.columns = tiles_across(d.back()), b.shift = r.shift;
            b.step = std::min(r.step ? r.step : 8, b.rows);
            b.cores = std::min(card.columns * card.rows, b.columns), b.base = b.columns / b.cores, b.extra = b.columns % b.cores;
            const uint32_t sums = 1 + b.shift;
            const uint64_t l1 = uint64_t{4 * depth * 2048} * b.step + (1 + 2 + 1 + depth * sums) * 2048 + sums * 4096;
            if (l1 > card.budget) unsupported("scale_bwd: no plan fits in L1");
            b.l1 = static_cast<uint32_t>(l1);
            std::vector<TensorInfo> outputs{r.d, r.a};
            if (r.shift) outputs.push_back(r.a);
            return planned(card, "scale_bwd", {b.rows, b.columns, b.shift, r.step}, text(b, card), {r.d, r.z, r.a}, outputs, [b, gx = card.columns](const std::vector<ttnn::Tensor>& t) { return build(b, gx, t); });
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const ScaleBwdRequest& request, const Card& card) { return remembered(request, card, make); }

    std::vector<ttnn::Tensor> scale_bwd(const ttnn::Tensor& d, const ttnn::Tensor& z, const ttnn::Tensor& a, bool shift) {
        const Card card = card_of(d);
        return run(*plan(ScaleBwdRequest{info_of(d), info_of(z), info_of(a), shift}, card), {d, z, a});
    }
}  // namespace p150a
