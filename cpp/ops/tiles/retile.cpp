// retile: writes tile i of the input to tile i of the output, which may have another shape and another format (bf16, fp32). The unpacker and the packer convert, no arithmetic.
// (S, 32, m*n) and (S, m*32, n) number their tiles in the same order when n is a multiple of 32, so this stacks the m slices of the last axis, or puts them back, without moving a tile to another number.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t cb_in = 0, cb_out = 16, batch = 4, depth = 4;  // The registers hold 4 fp32 tiles
        struct Retile {
            uint32_t tiles;
            tt::DataFormat in, out;
            Split split;
            uint32_t l1;
        };
        std::string text(const Retile& p, const Card& card) {
            const auto name = [](tt::DataFormat f) { return f == tt::DataFormat::Float32 ? "fp32" : "bf16"; };
            std::ostringstream o;
            o << "retile " << name(p.in) << "->" << name(p.out) << device_text(card) << p.split.cores << " tiles " << p.split.base << "+" << p.split.extra << " cb " << p.l1;
            return o.str();
        }

        // Tensors: input, output
        ProgramDescriptor build(const Retile& p, uint32_t gx, const std::vector<ttnn::Tensor>& t) {
            check_tensors(t, {{p.in, p.tiles}, {p.out, p.tiles}});
            const Placed on = place(p.split, gx);
            ProgramDescriptor desc;
            add_cb(desc, on.all, cb_in, batch * depth, p.in), add_cb(desc, on.all, cb_out, batch * depth, p.out);
            const auto side = [&](const char* file, int rv, const ttnn::Tensor& x, tt::DataFormat f) {
                desc.kernels.push_back(data_kernel(
                    file, rv, on.cores, on.number, {x.buffer()->address(), p.split.base, p.split.extra}, x, {{"PAGE", std::to_string(tt::tile_size(f))}, {"BATCH", std::to_string(batch)}}
                ));
            };
            side("tiles_reader.cpp", 1, t[0], p.in), side("tiles_writer.cpp", 0, t[1], p.out);
            // An fp32 input goes straight to the registers, otherwise it would lose digits on the way. Nothing is multiplied, so the fidelity has no effect
            auto k = compute_kernel("retile_compute.cpp", on.all, 1, {p.split.base, p.split.extra}, p.in == tt::DataFormat::Float32 ? std::vector<uint32_t>{cb_in} : std::vector<uint32_t>{}, {{"BATCH", std::to_string(batch)}});
            k.runtime_args = on.number;
            desc.kernels.push_back(k);
            return desc;
        }
        Plan make(const RetileRequest& r, const Card& card) {
            if (!plain(r.input.format) || !plain(r.out)) unsupported("retile: only bf16 and fp32");
            if (!whole_tiles(r.input.shape) || !whole_tiles(r.sizes) || !elements(r.sizes) || elements(r.input.shape) != elements(r.sizes)) {
                unsupported("retile: shapes with the same tiles and last dimensions that are multiples of 32, not " + shape_text(r.input.shape) + " -> " + shape_text(r.sizes));
            }
            const auto format = [](Format f) { return f == Format::fp32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b; };
            Retile p{tile_total(elements(r.sizes) / 1024), format(r.input.format), format(r.out), {}, 0};
            p.split = split_units(p.tiles, batch, card.columns * card.rows);
            p.l1 = batch * depth * (tt::tile_size(p.in) + tt::tile_size(p.out));
            if (p.l1 > card.budget) unsupported("retile: no plan fits in L1");
            const Spec spec{p.tiles, r.input.format == Format::fp32, r.out == Format::fp32};
            return planned(card, "retile", spec, text(p, card), {r.input}, {{r.sizes, r.out}}, [p, gx = card.columns](const std::vector<ttnn::Tensor>& t) { return build(p, gx, t); });
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const RetileRequest& request, const Card& card) { return remembered(request, card, make); }

    ttnn::Tensor retile(const ttnn::Tensor& x, const Shape& sizes, Format out) {
        const Card card = card_of(x);
        return run(*plan(RetileRequest{info_of(x), sizes, out}, card), {x}).at(0);
    }
}  // namespace p150a
