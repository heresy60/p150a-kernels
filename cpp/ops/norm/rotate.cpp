// rotate: half-split rotary embedding, out = x*cos + S(x)*sin, where S swaps the two halves of a head of width 128. x and out are bf16, the tables fp32.
// A head is a group of 4 tiles, so the partner of tile j is tile (j + 2) % 4 of the group: swapping only means using another tile. Tile i of x goes to tile i of the output, which may have another shape.
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_out = 16, group = 4, depth = 2;
        constexpr auto small = tt::DataFormat::Float16_b, wide = tt::DataFormat::Float32;
        // Configuration: number of groups
        struct Rotate {
            uint32_t groups, tiles;
            Split split;
            uint32_t l1;
        };
        Rotate plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Rotate p{};
            p.groups = r.u(), p.tiles = tile_total(uint64_t{p.groups} * group);
            r.end();
            p.split = split_units(p.groups, 1, gx * gy);
            p.l1 = group * depth * 2 * (tt::tile_size(small) + tt::tile_size(wide));
            if (p.l1 > budget) fail("no plan fits in L1");
            return p;
        }
        std::string text(const Rotate& p, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << "rotate device " << gx << "x" << gy << " cores " << p.split.cores << " groups " << p.split.base << "+" << p.split.extra << " cb " << p.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        // Tensors: x, cos, sin, output
        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Rotate p = plan(spec, topo.gx, topo.gy, budget());
            plan_text = text(p, topo.gx, topo.gy);
            check_tensors(t, {{small, p.tiles}, {wide, p.tiles}, {wide, p.tiles}, {small, p.tiles}});
            const Placed on = place(p.split, topo.gx);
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
        const bool registered = add_op("rotate", build, explain);
    }  // namespace
}  // namespace p150a
