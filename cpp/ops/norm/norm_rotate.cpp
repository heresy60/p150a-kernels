// norm_rotate: RMS norm of a query or key over each head of 128 values, times a weight, rounded to bf16, and its rotary embedding; and the derivative for x.
// out = R(bf16(x * r * w)) with r = 1 / sqrt(mean(x^2) + eps) and R(y) = y*cos + S(y)*sin, S swaps the two halves. The tables come as halves, (L, 64) each: cos = [c, c], sin = [-s, s].
// A head is 4 tiles wide and a tile row of a head needs nothing from any other one. Such a group of 4 tiles is the unit of work, and tile i of x goes to tile i of the output.
// The tables are the same for every head, so each core keeps the few table rows that its groups need. How many is a run-time value, so sizes that need another number share the compiled kernels.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <bit>
#include <cmath>
#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t cb_x = 0, cb_d = 1, cb_cos = 2, cb_sin = 3, cb_weight = 4, cb_root = 5, cb_weight2 = 6, cb_grad = 7, cb_sum = 8, cb_out = 16, group = 4, depth = 3;
        constexpr auto small = tt::DataFormat::Float16_b, wide = tt::DataFormat::Float32;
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
        std::string text(const NormRotate& p, const Card& card) {
            std::ostringstream o;
            o << (p.backward ? "norm_rotate_bwd" : "norm_rotate") << device_text(card) << p.split.cores << " groups " << p.split.base << "+" << p.split.extra << " heads " << p.heads << " table rows " << p.rows
              << " weight " << (p.weight == wide ? "fp32" : "bf16") << " eps " << p.eps << " cb " << p.l1;
            return o.str();
        }

        // Tensors: x, weight, cos, sin, output or x, weight, cos, sin, d, output
        ProgramDescriptor build(const NormRotate& p, uint32_t gx, const std::vector<ttnn::Tensor>& t) {
            const Expected whole{small, p.tiles}, table{wide, uint64_t{p.table_rows} * 2};
            std::vector<Expected> expected{whole, {p.weight, 4}, table, table, whole};
            if (p.backward) expected.push_back(whole);
            check_tensors(t, expected);
            const Placed on = place(p.split, gx);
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

        Plan make(const NormRotateRequest& r, const Card& card) {
            constexpr uint32_t head = group * 32;
            const Shape& x = r.x.shape;
            if (r.x.format != Format::bf16 || (r.d && r.d->format != Format::bf16)) unsupported("norm_rotate: x and its gradient in bf16");
            if (!elements(x) || !whole_tiles(x, head) || elements(x) != times(x.end()[-2], x.back())) unsupported("norm_rotate: one sequence [1, .., L, heads * 128] with L a multiple of 32, not " + shape_text(x));
            if (r.d && r.d->shape != x) unsupported("norm_rotate: the gradient has to have the shape of the input");
            if (r.weight.shape != Shape{head} || !plain(r.weight.format)) unsupported("norm_rotate: a weight of 128 values in bf16 or fp32");
            const TensorInfo table{{x.end()[-2], head / 2}, Format::fp32};
            if (r.cos != table || r.sin != table) unsupported("norm_rotate: tables in fp32 of " + shape_text(table.shape));
            if (!std::isfinite(r.eps)) unsupported("norm_rotate: eps has to be finite");
            NormRotate p{};
            p.backward = r.d.has_value(), p.weight = r.weight.format == Format::fp32 ? wide : small, p.eps = r.eps;
            p.tiles = tile_total(elements(x) / 1024), p.groups = p.tiles / group, p.heads = x.back() / head, p.table_rows = p.groups / p.heads;
            p.split = split_units(p.groups, 1, card.columns * card.rows);
            // The largest share of a core, starting anywhere within a row of heads
            const uint64_t share = uint64_t{p.split.base} + (p.split.extra ? 1 : 0);
            p.rows = static_cast<uint32_t>(std::min<uint64_t>((share + p.heads - 2) / p.heads + 1, p.table_rows));
            uint64_t l1 = 0;
            for (const auto& b : buffers(p)) l1 += uint64_t{b.tiles} * tt::tile_size(b.format);
            if (l1 > card.budget) unsupported("norm_rotate: no plan fits in L1");
            p.l1 = static_cast<uint32_t>(l1);
            std::vector<TensorInfo> inputs{r.x, r.weight, r.cos, r.sin};
            if (r.d) inputs.push_back(*r.d);
            const Spec spec{p.backward, p.groups, p.heads, p.weight == wide, std::bit_cast<uint32_t>(p.eps)};
            return planned(card, "norm_rotate", spec, text(p, card), inputs, {r.x}, [p, gx = card.columns](const std::vector<ttnn::Tensor>& t) { return build(p, gx, t); });
        }

        ttnn::Tensor call(std::optional<TensorInfo> d, std::vector<ttnn::Tensor> t, float eps) {
            const Card card = card_of(t[0]);
            return run(*plan(NormRotateRequest{info_of(t[0]), info_of(t[1]), info_of(t[2]), info_of(t[3]), std::move(d), eps}, card), t).at(0);
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const NormRotateRequest& request, const Card& card) { return remembered(request, card, make); }

    ttnn::Tensor norm_rotate(const ttnn::Tensor& x, const ttnn::Tensor& weight, const ttnn::Tensor& cos, const ttnn::Tensor& sin, float eps) { return call({}, {x, weight, cos, sin}, eps); }
    ttnn::Tensor norm_rotate_bwd(const ttnn::Tensor& d, const ttnn::Tensor& x, const ttnn::Tensor& weight, const ttnn::Tensor& cos, const ttnn::Tensor& sin, float eps) { return call(info_of(d), {x, weight, cos, sin, d}, eps); }
}  // namespace p150a
