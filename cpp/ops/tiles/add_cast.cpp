// add_cast: y (bf16) + d (fp32) -> bf16, tile by tile. Adds a small fp32 output (of an adapter) to a large bf16 one.
// Both are unpacked into fp32 registers, added and rounded to bf16 once. The stock path converts d to bf16 first and so rounds twice.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t cb_y = 0, cb_d = 1, cb_out = 16, batch = 2, depth = 4, least = 4;  // The registers hold 4 fp32 tiles: 2 of y and 2 of d
        constexpr auto small = tt::DataFormat::Float16_b, wide = tt::DataFormat::Float32;
        struct AddCast {
            uint32_t tiles;
            Split split;
            uint32_t l1;
        };
        std::string text(const AddCast& p, const Card& card) {
            std::ostringstream o;
            o << "add_cast" << device_text(card) << p.split.cores << " tiles " << p.split.base << "+" << p.split.extra << " cb " << p.l1;
            return o.str();
        }

        // Tensors: y, d, output
        ProgramDescriptor build(const AddCast& p, uint32_t gx, const std::vector<ttnn::Tensor>& t) {
            check_tensors(t, {{small, p.tiles}, {wide, p.tiles}, {small, p.tiles}});
            const Placed on = place(p.split, gx);
            ProgramDescriptor desc;
            add_cb(desc, on.all, cb_y, batch * depth, small), add_cb(desc, on.all, cb_d, batch * depth, wide), add_cb(desc, on.all, cb_out, batch * depth, small);
            const auto address = [&](size_t i) { return static_cast<uint32_t>(t[i].buffer()->address()); };
            const auto size = [](tt::DataFormat f) { return std::to_string(tt::tile_size(f)); };
            const std::pair<std::string, std::string> each{"BATCH", std::to_string(batch)};
            desc.kernels.push_back(data_kernel("add_cast_reader.cpp", 1, on.cores, on.number, {address(0), address(1), p.split.base, p.split.extra}, {t[0], t[1]}, {{"PAGE_Y", size(small)}, {"PAGE_D", size(wide)}, each}));
            desc.kernels.push_back(data_kernel("tiles_writer.cpp", 0, on.cores, on.number, {address(2), p.split.base, p.split.extra}, t[2], {{"PAGE", size(small)}, each}));
            // d goes straight to the registers, otherwise it would lose digits on the way. Nothing is multiplied, so the fidelity has no effect
            auto k = compute_kernel("add_cast_compute.cpp", on.all, 1, {p.split.base, p.split.extra}, {cb_d}, {each});
            k.runtime_args = on.number;
            desc.kernels.push_back(k);
            return desc;
        }

        Plan make(const AddCastRequest& r, const Card& card) {
            if (r.y.format != Format::bf16 || r.d.format != Format::fp32 || r.y.shape != r.d.shape || !elements(r.y.shape) || !whole_tiles(r.y.shape)) {
                unsupported("add_cast: y in bf16 and d in fp32 of one shape, with last two dimensions that are multiples of 32, not " + shape_text(r.y.shape) + " and " + shape_text(r.d.shape));
            }
            AddCast p{tile_total(elements(r.y.shape) / 1024), {}, batch * depth * (2 * tt::tile_size(small) + tt::tile_size(wide))};
            p.split = split_units(p.tiles, least, card.columns * card.rows);
            if (p.l1 > card.budget) unsupported("add_cast: no plan fits in L1");
            return planned(card, "add_cast", {p.tiles}, text(p, card), {r.y, r.d}, {r.y}, [p, gx = card.columns](const std::vector<ttnn::Tensor>& t) { return build(p, gx, t); });
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const AddCastRequest& request, const Card& card) { return remembered(request, card, make); }

    ttnn::Tensor add_cast(const ttnn::Tensor& y, const ttnn::Tensor& d) {
        const Card card = card_of(y);
        return run(*plan(AddCastRequest{info_of(y), info_of(d)}, card), {y, d}).at(0);
    }
}  // namespace p150a
