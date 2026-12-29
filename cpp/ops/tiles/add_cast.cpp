// add_cast: y (bf16) + d (fp32) -> bf16, tile by tile. Adds a small fp32 output (of an adapter) to a large bf16 one.
// Both are unpacked into fp32 registers, added and rounded to bf16 once. The stock path converts d to bf16 first and so rounds twice.
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t cb_y = 0, cb_d = 1, cb_out = 16, batch = 2, depth = 4, least = 4;  // The registers hold 4 fp32 tiles: 2 of y and 2 of d
        constexpr auto small = tt::DataFormat::Float16_b, wide = tt::DataFormat::Float32;
        // Configuration: tile count
        struct AddCast {
            uint32_t tiles;
            Split split;
            uint32_t l1;
        };
        AddCast plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            AddCast p{};
            p.tiles = r.u();
            r.end();
            p.split = split_units(p.tiles, least, gx * gy);
            p.l1 = batch * depth * (2 * tt::tile_size(small) + tt::tile_size(wide));
            if (p.l1 > budget) fail("no plan fits in L1");
            return p;
        }
        std::string text(const AddCast& p, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << "add_cast device " << gx << "x" << gy << " cores " << p.split.cores << " tiles " << p.split.base << "+" << p.split.extra << " cb " << p.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        // Tensors: y, d, output
        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const AddCast p = plan(spec, topo.gx, topo.gy, budget());
            plan_text = text(p, topo.gx, topo.gy);
            check_tensors(t, {{small, p.tiles}, {wide, p.tiles}, {small, p.tiles}});
            const Placed on = place(p.split, topo.gx);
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
        const bool registered = add_op("add_cast", build, explain);
    }  // namespace
}  // namespace p150a
