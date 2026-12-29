// situ: SiTU, y = (gate tanh(g/gate) sigmoid(g)) * (up tanh(h/up)), and its derivative. bf16 in and out, fp32 inside.
// h and g are the two halves of the last axis of one tensor. The kernels read both halves from it and the backward writes both gradients into one tensor of the same shape, so nothing is copied to split or join them.
#include "p150a/tiles.hpp"

#include <bit>
#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr uint32_t batch = 4, depth = 4;
        constexpr auto small = tt::DataFormat::Float16_b;
        // Configuration: backward, tiles of one half, tiles of one half in a row, up, gate (bits of the fp32 values)
        struct Situ {
            bool backward;
            uint32_t tiles, width;
            float up, gate;
            Split split;
            uint32_t l1;
        };
        Situ plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Situ p{};
            const uint32_t backward = r.u();
            p.backward = backward, p.tiles = r.u(), p.width = r.u(), p.up = std::bit_cast<float>(r.u()), p.gate = std::bit_cast<float>(r.u());
            r.end();
            for (const float v : {p.up, p.gate}) {
                if (!(v >= 0x1p-60f && v <= 0x1p60f)) fail("up and gate have to be between 2^-60 and 2^60");  // their reciprocals have to be normal fp32 numbers
            }
            if (backward > 1 || !p.width || p.tiles % p.width) fail("unknown configuration");
            tile_total(uint64_t{p.tiles} * 2);  // x holds both halves
            p.split = split_units(p.tiles, 1, gx * gy);
            p.l1 = (p.backward ? 5 : 3) * batch * depth * tt::tile_size(small);
            if (p.l1 > budget) fail("no plan fits in L1");
            return p;
        }
        std::string text(const Situ& p, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << (p.backward ? "situ_bwd" : "situ") << " device " << gx << "x" << gy << " cores " << p.split.cores << " tiles " << p.split.base << "+" << p.split.extra << " width " << p.width << " up " << p.up << " gate " << p.gate << " cb " << p.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        std::string literal(float v) {  // exact
            std::ostringstream o;
            o << std::hexfloat << v << "f";
            return o.str();
        }

        // Tensors: x, output or x, d, output
        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Situ p = plan(spec, topo.gx, topo.gy, budget());
            plan_text = text(p, topo.gx, topo.gy);
            const Expected half{small, p.tiles}, both{small, uint64_t{p.tiles} * 2};  // x and its gradient hold both halves
            check_tensors(t, p.backward ? std::vector<Expected>{both, half, both} : std::vector<Expected>{both, half});
            if (t[0].padded_shape()[-1] != uint64_t{p.width} * 64) fail("width differs from the configuration");
            const Placed on = place(p.split, topo.gx);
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
        const bool registered = add_op("situ", build, explain);
    }  // namespace
}  // namespace p150a
