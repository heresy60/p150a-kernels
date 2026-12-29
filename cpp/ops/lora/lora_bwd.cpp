// lora_bwd: backward of the LoRA up projection. Reads dY once and computes dH = dY B^T and dB = H^T dY in one program.
#include "p150a/program.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        // Configuration: fidelity M N rt G-bytes H-bytes B-bytes bm (0 = automatic), whether B is stored as [N, r]
        struct Up {
            uint32_t fidelity, m, n, rt, gb, hb, bb, nr, bm, rows, cols, share, pm, pn, blocks, ch, cb, hh, hw, bh, bw, depth, l1;
        };
        void sub(uint32_t a, uint32_t b, uint32_t& h, uint32_t& w) {
            h = w = 1;
            for (const auto& [x, y] : {std::pair{2u, 2u}, {1u, 4u}, {4u, 1u}, {1u, 3u}, {3u, 1u}, {1u, 2u}, {2u, 1u}}) {
                if (a % x == 0 && b % y == 0 && x * y > h * w) h = x, w = y;
            }
        }
        Up plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Up u{};
            u.fidelity = r.u(), u.m = r.u(), u.n = r.u(), u.rt = r.u(), u.gb = r.u(), u.hb = r.u(), u.bb = r.u();
            const uint32_t want = r.u();
            u.nr = r.u();
            r.end();
            if (!u.m || !u.n || !u.rt || u.rt > 8) fail("shapes do not match (r up to 256)");
            u.share = ceil_div(u.m, gy), u.rows = ceil_div(u.m, u.share), u.pn = ceil_div(u.n, gx), u.cols = ceil_div(u.n, u.pn);
            for (u.depth = 2; u.depth; --u.depth) {
                for (u.bm = want ? want : 4; u.bm; u.bm = want ? 0 : u.bm / 2) {
                    if (!want && u.bm > 1 && u.bm > u.share) continue;
                    u.blocks = ceil_div(u.share, u.bm), u.pm = u.blocks * u.bm;
                    u.ch = ceil_div(u.pm * u.rt, u.cols), u.cb = ceil_div(u.pn * u.rt, u.rows);
                    const uint64_t bytes = uint64_t(u.depth) * u.bm * (u.pn * u.gb + u.rt * u.hb) + uint64_t(u.pn) * u.rt * u.bb + uint64_t(u.bm) * (u.nr ? uint64_t(u.pn) * u.gb : uint64_t(u.rt) * u.hb)
                        + 4096ull * (u.pm * u.rt + u.pn * u.rt + u.cols * u.ch + u.rows * u.cb + 4);
                    if (bytes > budget) continue;
                    u.l1 = bytes;
                    sub(u.bm, u.rt, u.hh, u.hw), sub(u.rt, u.pn, u.bh, u.bw);
                    return u;
                }
            }
            fail("no plan fits in L1");
        }
        std::string text(const Up& u, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << "lora_up_bwd device " << gx << "x" << gy << " cores " << u.cols << "x" << u.rows << " block " << u.bm << "x" << u.pn << " x " << u.blocks << " r " << u.rt << " reduce dH "
              << u.cols << "x" << u.ch << " dB " << u.rows << "x" << u.cb << " G tiles " << u.m * u.n << " (each read once) cb " << u.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        // Tensors: G, H, B, dH, dB
        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Up u = plan(spec, topo.gx, topo.gy, budget());
            plan_text = text(u, topo.gx, topo.gy);
            const uint64_t h_tiles = uint64_t(u.m) * u.rt, b_tiles = uint64_t(u.n) * u.rt;
            check_tensors(t, {{stored_as(u.gb), uint64_t(u.m) * u.n}, {stored_as(u.hb), h_tiles}, {stored_as(u.bb), b_tiles}, {tt::DataFormat::Float32, h_tiles}, {tt::DataFormat::Float32, b_tiles}});
            ProgramDescriptor desc;
            const auto xy = [&](uint32_t x, uint32_t y) {
                const auto p = topo.physical(x, y);
                return p.first << 16 | p.second;
            };
            std::vector<CoreRange> cores;
            KernelDescriptor::RuntimeArgs dm, cp;
            for (uint32_t x = 0; x < u.cols; ++x) {
                for (uint32_t y = 0; y < u.rows; ++y) {
                    Args a = {y * u.share, x * u.pn, x, y};
                    for (uint32_t i = 0; i < u.cols; ++i) a.push_back(xy(i, y));
                    for (uint32_t i = 0; i < u.rows; ++i) a.push_back(xy(x, i));
                    const CoreCoord c(x, y);
                    cores.emplace_back(c, c), dm.push_back({c, a});
                    cp.push_back({c, Args{x * u.ch < u.pm * u.rt, y * u.cb < u.pn * u.rt}});
                }
            }
            const auto all = CoreRangeSet(cores).merge_ranges();
            const auto fp = tt::DataFormat::Float32;
            add_cb(desc, all, 0, u.depth * u.bm * u.pn, format_of(t[0]));
            add_cb(desc, all, 1, u.depth * u.bm * u.rt, format_of(t[1]));
            add_cb(desc, all, 2, u.pn * u.rt, format_of(t[2]));
            add_cb(desc, all, 3, u.bm * (u.nr ? u.pn : u.rt), format_of(t[u.nr ? 0 : 1]));
            add_cb(desc, all, 16, 2, format_of(t[3]));
            add_cb(desc, all, 17, 2, format_of(t[4]));
            add_cb(desc, all, 24, u.cols * u.ch, fp);
            add_cb(desc, all, 25, u.rows * u.cb, fp);
            add_cb(desc, all, 26, u.pm * u.rt, fp);
            add_cb(desc, all, 27, u.pn * u.rt, fp);
            for (uint32_t id = 0; id < 2; ++id) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all, .initial_value = 0});
            }
            Args common;
            for (const auto& x : t) common.push_back(x.buffer()->address());
            common.insert(common.end(), {u.m, u.n, u.rt, u.bm, u.pm, u.pn, u.blocks, u.cols, u.ch, u.rows, u.cb, u.share, u.nr});
            desc.kernels.push_back(data_kernel("lora_bwd_dm.cpp", 1, cores, dm, common, t[0], {{"READER", "1"}}));
            desc.kernels.push_back(data_kernel("lora_bwd_dm.cpp", 0, cores, dm, common, t[0]));
            auto k = compute_kernel("lora_bwd_compute.cpp", all, u.fidelity, {u.rt, u.bm, u.pm, u.pn, u.blocks, u.cols, u.ch, u.rows, u.cb, u.hh, u.hw, u.bh, u.bw, u.nr}, {24, 25});
            k.runtime_args = cp;
            desc.kernels.push_back(k);
            return desc;
        }
        const bool registered = add_op("lora_up_bwd", build, explain);
    }  // namespace
}  // namespace p150a
