// rotate: half-split rotary embedding, out = x*cos + S(x)*sin, where S swaps the two halves of a head of width 128. x and out are bf16, the tables fp32.
// A head is a group of 4 tiles, so the partner of tile j is tile (j + 2) % 4 of the group: swapping only means using another tile. Tile i of x goes to tile i of the output, which may have another shape.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_out = 16, group = 4, depth = 2;
        constexpr auto small = tt::DataFormat::Float16_b, wide = tt::DataFormat::Float32;
        struct Rotate {
            uint32_t groups, tiles;
            Split split;
            uint32_t l1;
        };
        std::string text(const Rotate& p, const Card& card) {
            std::ostringstream o;
            o << "rotate" << device_text(card) << p.split.cores << " groups " << p.split.base << "+" << p.split.extra << " cb " << p.l1;
            return o.str();
        }

        // Tensors: x, cos, sin, output
        ProgramDescriptor build(const Rotate& p, uint32_t gx, const std::vector<ttnn::Tensor>& t) {
            check_tensors(t, {{small, p.tiles}, {wide, p.tiles}, {wide, p.tiles}, {small, p.tiles}});
            const Placed on = place(p.split, gx);
            ProgramDescriptor desc;
            add_cb(desc, on.all, cb_x, group * depth, small), add_cb(desc, on.all, cb_cos, group * depth, wide), add_cb(desc, on.all, cb_sin, group * depth, wide), add_cb(desc, on.all, cb_out, group * depth, small);
            const auto address = [&](size_t i) { return static_cast<uint32_t>(t[i].buffer()->address()); };
            const auto size = [](tt::DataFormat f) { return std::to_string(tt::tile_size(f)); };
            desc.kernels.push_back(data_kernel("rotate_reader.cpp", 1, on.cores, on.number, {address(0), address(1), address(2), p.split.base, p.split.extra}, {t[0], t[1], t[2]}, {{"PAGE_X", size(small)}, {"PAGE_TABLE", size(wide)}}));
            desc.kernels.push_back(data_kernel("tiles_writer.cpp", 0, on.cores, on.number, {address(3), p.split.base, p.split.extra}, t[3], {{"PAGE", size(small)}, {"BATCH", "1"}, {"GROUP", std::to_string(group)}}));
            // The tables go straight to the registers, otherwise they would lose digits on the way. The products are made in the registers too, so the fidelity has no effect
            auto k = compute_kernel("rotate_compute.cpp", on.all, 1, {p.split.base, p.split.extra}, {cb_cos, cb_sin});
            k.runtime_args = on.number;
            desc.kernels.push_back(k);
            return desc;
        }

        Plan make(const RotateRequest& r, const Card& card) {
            constexpr uint32_t head = group * 32;
            const uint64_t n = elements(r.x.shape);
            if (r.x.format != Format::bf16 || r.cos.format != Format::fp32 || !n || !elements(r.sizes) || !whole_tiles(r.x.shape, head) || !whole_tiles(r.sizes, head)) {
                unsupported("rotate: x in bf16, tables in fp32, heads of 128 values and a multiple of 32 rows, not " + shape_text(r.x.shape) + " -> " + shape_text(r.sizes));
            }
            const Shape& table = r.cos.shape;
            if (r.sin != r.cos || !whole_tiles(table) || table.back() != head || elements(table) != n || elements(r.sizes) != n) {
                bad_call("rotate: shapes or formats do not match: x " + shape_text(r.x.shape) + ", tables " + shape_text(table) + " and " + shape_text(r.sin.shape) + " -> " + shape_text(r.sizes));
            }
            Rotate p{tile_total(n / (32 * head)), tile_total(n / 1024), {}, group * depth * 2 * (tt::tile_size(small) + tt::tile_size(wide))};
            p.split = split_units(p.groups, 1, card.columns * card.rows);
            if (p.l1 > card.budget) unsupported("rotate: no plan fits in L1");
            return planned(card, "rotate", {p.groups}, text(p, card), {r.x, r.cos, r.sin}, {{r.sizes, Format::bf16}}, [p, gx = card.columns](const std::vector<ttnn::Tensor>& t) { return build(p, gx, t); });
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const RotateRequest& request, const Card& card) { return remembered(request, card, make); }

    ttnn::Tensor rotate(const ttnn::Tensor& x, const ttnn::Tensor& cos, const ttnn::Tensor& sin, const Shape& sizes) {
        const Card card = card_of(x);
        return run(*plan(RotateRequest{info_of(x), info_of(cos), info_of(sin), sizes}, card), {x, cos, sin}).at(0);
    }
}  // namespace p150a
