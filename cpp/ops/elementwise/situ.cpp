// situ: SiTU, y = (gate tanh(g/gate) sigmoid(g)) * (up tanh(h/up)), and its derivative. bf16 in and out, fp32 inside.
// h and g are the two halves of the last axis of one tensor. The kernels read both halves from it and the backward writes both gradients into one tensor of the same shape, so nothing is copied to split or join them.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <bit>
#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t batch = 4, depth = 4;
        constexpr auto small = tt::DataFormat::Float16_b;
        struct Situ {
            bool backward;
            uint32_t tiles, width;  // of one half, in all and in a row
            float up, gate;
            Split split;
            uint32_t l1;
        };
        std::string text(const Situ& p, const Card& card) {
            std::ostringstream o;
            o << (p.backward ? "situ_bwd" : "situ") << device_text(card) << p.split.cores << " tiles " << p.split.base << "+" << p.split.extra << " width " << p.width << " up " << p.up << " gate " << p.gate << " cb " << p.l1;
            return o.str();
        }

        // Tensors: x, output or x, d, output
        ProgramDescriptor build(const Situ& p, uint32_t gx, const std::vector<ttnn::Tensor>& t) {
            const Expected half{small, p.tiles}, both{small, uint64_t{p.tiles} * 2};  // x and its gradient hold both halves
            check_tensors(t, p.backward ? std::vector<Expected>{both, half, both} : std::vector<Expected>{both, half});
            const Placed on = place(p.split, gx);
            ProgramDescriptor desc;
            for (const uint32_t cb : p.backward ? std::vector<uint32_t>{0, 1, 2, 16, 17} : std::vector<uint32_t>{0, 1, 16}) add_cb(desc, on.all, cb, batch * depth, small);
            const auto address = [&](size_t i) { return static_cast<uint32_t>(t[i].buffer()->address()); };
            const auto [base, extra] = std::pair{p.split.base, p.split.extra};
            std::vector<std::pair<std::string, std::string>> defines{{"PAGE", std::to_string(tt::tile_size(small))}, {"BATCH", std::to_string(batch)}};
            if (p.backward) {
                auto reads = defines;
                reads.emplace_back("BACKWARD", "1");
                desc.kernels.push_back(data_kernel("situ_reader.cpp", 1, on.cores, on.number, {address(0), address(1), base, extra, p.width}, {t[0], t[1]}, reads));
                desc.kernels.push_back(data_kernel("situ_bwd_writer.cpp", 0, on.cores, on.number, {address(2), base, extra, p.width}, t[2], defines));
            } else {
                desc.kernels.push_back(data_kernel("situ_reader.cpp", 1, on.cores, on.number, {address(0), base, extra, p.width}, t[0], defines));
                desc.kernels.push_back(data_kernel("tiles_writer.cpp", 0, on.cores, on.number, {address(1), base, extra}, t[1], defines));
            }
            std::vector<std::pair<std::string, std::string>> values{{"UP", literal(p.up)}, {"GATE", literal(p.gate)}, {"BATCH", std::to_string(batch)}};
            if (p.backward) values.emplace_back("BACKWARD", "1");
            auto k = compute_kernel("situ_compute.cpp", on.all, 1, {base, extra}, {}, values);  // everything is computed in the registers, so the fidelity has no effect
            k.runtime_args = on.number;
            desc.kernels.push_back(k);
            return desc;
        }

        Plan make(const SituRequest& r, const Card& card) {
            const Shape& x = r.x.shape;
            if (r.x.format != Format::bf16 || (r.d && r.d->format != Format::bf16)) unsupported("situ: only bf16");
            if (x.size() < 2 || !elements(x) || x.back() % 64) unsupported("situ: at least 2 dimensions and a width that is a multiple of 64, not " + shape_text(x));  // each half has to start at a tile
            const auto half = [&] { auto s = x; s.back() /= 2; return s; }();
            if (r.d && r.d->shape != half) unsupported("situ: the gradient has to be half as wide as the input");
            for (const float v : {r.up, r.gate}) {
                if (!(v >= 0x1p-60f && v <= 0x1p60f)) unsupported("situ: up and gate have to be between 2^-60 and 2^60");  // their reciprocals have to be normal fp32 numbers
            }
            Situ p{r.d.has_value(), 0, x.back() / 64, r.up, r.gate, {}, 0};
            p.tiles = tile_total(times(times(rows_of(x), p.width), 2)) / 2;  // x holds both halves
            p.split = split_units(p.tiles, 1, card.columns * card.rows);
            p.l1 = (p.backward ? 5 : 3) * batch * depth * tt::tile_size(small);
            if (p.l1 > card.budget) unsupported("situ: no plan fits in L1");
            const Spec spec{p.backward, p.tiles, p.width, std::bit_cast<uint32_t>(p.up), std::bit_cast<uint32_t>(p.gate)};
            return planned(card, "situ", spec, text(p, card), r.d ? std::vector<TensorInfo>{r.x, *r.d} : std::vector<TensorInfo>{r.x}, {{r.d ? x : half, Format::bf16}},
                [p, gx = card.columns](const std::vector<ttnn::Tensor>& t) { return build(p, gx, t); });
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const SituRequest& request, const Card& card) { return remembered(request, card, make); }

    ttnn::Tensor situ(const ttnn::Tensor& x, float up, float gate) {
        const Card card = card_of(x);
        return run(*plan(SituRequest{info_of(x), {}, up, gate}, card), {x}).at(0);
    }
    ttnn::Tensor situ_bwd(const ttnn::Tensor& d, const ttnn::Tensor& x, float up, float gate) {
        const Card card = card_of(x);
        return run(*plan(SituRequest{info_of(x), info_of(d), up, gate}, card), {x, d}).at(0);
    }
}  // namespace p150a
