// lokr_fused: in the LoKr backward, U = A^T G travels through L1 and the NoC and serves both dX = U B and dB = U^T X. A group = gr consecutive rows of the grid.
#include "p150a/program.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        // Configuration: fidelity T (groups of 32 tokens) P Q Rt St w2-transposed G-bytes X-bytes dX-bytes, fixed layout values gr qh supply (-1 automatic, 0 everyone, 1 idle cores only)
        struct Fused {
            uint32_t fidelity, t, p, q, rt, st, w2t, gb, xb, db;
            uint32_t gr, groups, n, w, qh, kb, sc, first_owner, owners, each, depth, gdepth, share, cr, rounds, c, sh, sw, dh, dw, l1;
        };
        void sub(uint32_t a, uint32_t b, uint32_t& h, uint32_t& w) {
            h = w = 1;
            for (const auto& [x, y] : {std::pair{2u, 2u}, {1u, 4u}, {4u, 1u}, {1u, 3u}, {3u, 1u}, {1u, 2u}, {2u, 1u}}) {
                if (a % x == 0 && b % y == 0 && x * y > h * w) h = x, w = y;
            }
        }
        Fused plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Fused f{};
            f.fidelity = r.u(), f.t = r.u(), f.p = r.u(), f.q = r.u(), f.rt = r.u(), f.st = r.u(), f.w2t = r.u(), f.gb = r.u(), f.xb = r.u(), f.db = r.u();
            const uint32_t want_gr = r.u(), want_qh = r.u();
            const int64_t supply = r.next();
            r.end();
            if (!f.t || !f.p || !f.q || !f.rt || !f.st || f.p > 16 || f.q > 16) fail("shapes do not match");
            // The block of R tiles does not change the bits of dX: it is one running sum in R order, carried over from block to block. The separate programs give the same bits if they have at most two blocks
            for (f.kb = std::min(f.rt, 12u); f.rt % f.kb; --f.kb) {}
            for (f.sc = 4; f.kb % f.sc; --f.sc) {}
            Fused best{};
            double cost = 1e30;
            for (uint32_t gr = 1; gr <= gy; ++gr) {
                if (want_gr && gr != want_gr) continue;
                for (const uint32_t qh : {8u, 4u, 2u, 1u}) {
                    if (f.q % qh || (want_qh && qh != want_qh)) continue;
                    Fused v = f;
                    v.gr = gr, v.qh = qh, v.groups = std::min(gy / gr, f.t), v.n = gx * gr, v.w = ceil_div(f.st, v.n), v.each = ceil_div(f.t, v.groups);
                    const uint32_t used = ceil_div(f.st, v.w);
                    if (supply == 1 && used == v.n) continue;
                    // Only cores in the lowest row of a group send. NoC 1 runs upwards, so a sender in a higher row would reach the rows below it by going around the whole column, through the rows of all other groups.
                    // Broadcasts that reserve their path must not meet another broadcast in a router (hardware bug, NOC_CMD_PATH_RESERVE in the maker's NoC documentation)
                    v.first_owner = (supply == 1 ? used : 0) / gr * gr + gr - 1, v.owners = ceil_div(v.n - v.first_owner, gr);
                    sub(qh, v.w, v.sh, v.sw), sub(v.w, v.kb, v.dh, v.dw);
                    v.share = ceil_div(v.w * f.rt, v.groups);
                    bool ok = false;
                    for (const auto& [depth, gdepth] : {std::pair{2u, 2u}, {2u, 1u}, {1u, 1u}}) {
                        if (ok) break;
                        for (const uint32_t split : {1u, 2u, 4u, 8u}) {
                            v.depth = depth, v.gdepth = gdepth, v.cr = ceil_div(v.share, split), v.rounds = ceil_div(v.share, v.cr), v.c = v.cr * v.rounds;
                            const uint64_t bytes = 4096ull * (2 * v.w * f.rt + (1 + depth + (f.w2t ? 0 : 1)) * qh * v.kb + v.groups * v.cr + qh * v.w + 3)
                                + uint64_t(tt::tile_size(kron_format(f.fidelity))) * f.p * f.q + uint64_t(f.gb) * gdepth * f.p * v.sc + uint64_t(3 * f.xb + 2 * f.db) * qh * v.w;
                            if (bytes <= budget) {
                                v.l1 = bytes, ok = true;
                                break;
                            }
                        }
                    }
                    if (!ok) continue;
                    // Cycles of this layout. The constants are fitted to 522 measured layouts of factor 4, 8 and 16 (benchmarks/sweep_fused.py). They only rank layouts and are not times of single steps.
                    // Whether idle cores should supply (supply 1) is hard to predict from this, so autograd/lokr_sizes.py times both
                    const double slices = f.q / qh, chunks = double(v.each) * slices * (f.rt / v.kb), made = 19.0 * qh * v.kb * f.p;
                    const double eat = 8.0 * (2 * qh + 1) * v.kb * v.w + 2.2 * qh * (f.w2t ? v.w : v.kb) + 330, send = 510.0 * qh * v.kb + 1100;
                    const double work = supply == 1 ? std::max(eat, made / v.owners) : eat + made / v.owners;
                    const double cores = chunks * (v.depth > 1 ? std::max(send, work) : send + work) + made;
                    // G is read from DRAM again for every slice of Q rows, X and dX once
                    const double dram = double(f.t) * (double(f.gb) * f.p * f.rt * slices + double(f.xb + f.db) * f.q * f.st) / 360;
                    const double total = std::max(cores, dram) + 0.33 * std::min(cores, dram) + 1000.0 * v.w * f.rt;
                    if (total < cost) cost = total, best = v;
                }
            }
            if (cost >= 1e30) fail("no plan fits in L1");
            return best;
        }
        std::string text(const Fused& f, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << "fused device " << gx << "x" << gy << " groups " << f.groups << " x (" << gx << "x" << f.gr << ") t/group " << f.each << " s/core " << f.w << " consumers " << ceil_div(f.st, f.w)
              << " suppliers " << f.owners << " chunk " << f.qh << "x" << f.kb << " reduce " << f.groups << "x" << f.cr << "x" << f.rounds << " cb " << f.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        // Tensors: G, X, w1, w2, dX, dB
        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Fused f = plan(spec, topo.gx, topo.gy, budget());
            plan_text = text(f, topo.gx, topo.gy);
            const uint64_t g_tiles = uint64_t(f.t) * f.p * f.rt, x_tiles = uint64_t(f.t) * f.q * f.st, w2_tiles = uint64_t(f.rt) * f.st;
            check_tensors(t, {{stored_as(f.gb), g_tiles}, {stored_as(f.xb), x_tiles}, {tt::DataFormat::Float32, 1}, {tt::DataFormat::Float32, w2_tiles}, {stored_as(f.db), x_tiles}, {tt::DataFormat::Float32, w2_tiles}});
            ProgramDescriptor desc;
            const auto xy = [&](uint32_t x, uint32_t y) {
                const auto p = topo.physical(x, y);
                return p.first << 16 | p.second;
            };
            std::vector<CoreRange> cores;
            KernelDescriptor::RuntimeArgs dm, cp;
            for (uint32_t g = 0, t0 = 0; g < f.groups; ++g) {
                const uint32_t y0 = g * f.gr, tn = f.t / f.groups + (g < f.t % f.groups ? 1 : 0);
                for (uint32_t i = 0; i < f.n; ++i) {  // Numbered column first, so cores without an S column gather in the last column
                    const uint32_t x = i / f.gr, y = y0 + i % f.gr, n0 = i * f.w;
                    const bool active = n0 < f.st;
                    Args a = {i, t0, tn, n0, active, g, static_cast<uint32_t>(topo.panels.size())};
                    for (const auto& [x0, x1] : topo.panels) {  // NoC 1: from the large coordinate to the small one
                        const auto hi = topo.physical(x1, y0 + f.gr - 1), lo = topo.physical(x0, y0);
                        a.insert(a.end(), {hi.first, hi.second, lo.first, lo.second, (x1 - x0 + 1) * f.gr - (x >= x0 && x <= x1 ? 1 : 0)});
                    }
                    for (uint32_t k = 0; k < f.n; ++k) a.push_back(xy(k / f.gr, y0 + k % f.gr));
                    for (uint32_t m = 0; m < f.groups; ++m) a.push_back(xy(x, m * f.gr + i % f.gr));
                    const CoreCoord at(x, y);
                    cores.emplace_back(at, at), dm.push_back({at, a});
                    const uint32_t tiles = f.w * f.rt;
                    cp.push_back({at, Args{i, tn, active, g * f.c < tiles ? std::min(f.rounds, ceil_div(tiles - g * f.c, f.cr)) : 0u}});
                }
                t0 += tn;
            }
            const auto all = CoreRangeSet(cores).merge_ranges();
            const auto fp = tt::DataFormat::Float32;
            const auto gf = format_of(t.at(0)), xf = format_of(t.at(1));
            add_cb(desc, all, 0, f.gdepth * f.p * f.sc, gf);
            add_cb(desc, all, 1, 2 * f.qh * f.w, xf);
            add_cb(desc, all, 2, f.qh * f.w, xf);
            add_cb(desc, all, 3, 1, fp);
            add_cb(desc, all, 4, f.w * f.rt, fp);
            add_cb(desc, all, 5, f.p * f.q, kron_format(f.fidelity));
            add_cb(desc, all, 6, f.qh * f.kb, fp);
            add_cb(desc, all, 7, f.depth * f.qh * f.kb, fp);
            if (!f.w2t) add_cb(desc, all, 8, f.qh * f.kb, fp);
            add_cb(desc, all, 16, 2 * f.qh * f.w, format_of(t.at(4)));
            add_cb(desc, all, 17, 2, format_of(t.at(5)));
            add_cb(desc, all, 24, f.qh * f.w, fp);
            add_cb(desc, all, 25, f.groups * f.cr, fp);
            add_cb(desc, all, 26, f.w * f.rt, fp);
            for (uint32_t id = 0; id < 4; ++id) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all, .initial_value = 0});
            }
            Args common;
            for (const auto& x : t) common.push_back(x.buffer()->address());
            common.insert(common.end(), {f.p, f.q, f.rt, f.st, f.qh, f.kb, f.w, f.sc, f.w2t, f.n, f.first_owner, f.gr, f.owners, f.groups, f.c, f.cr, f.rounds, f.sh, f.sw});
            desc.kernels.push_back(data_kernel("fused_dm.cpp", 1, cores, dm, common, t[0], {{"READER", "1"}}));
            desc.kernels.push_back(data_kernel("fused_dm.cpp", 0, cores, dm, common, t[0]));
            auto k = compute_kernel("fused_compute.cpp", all, f.fidelity, {f.p, f.q, f.rt, f.qh, f.kb, f.w, f.sc, f.w2t, f.first_owner, f.gr, f.owners, f.groups, f.cr, f.sh, f.sw, f.dh, f.dw}, {24, 25});
            k.runtime_args = cp;
            desc.kernels.push_back(k);
            return desc;
        }
        const bool registered = add_op("lokr_fused", build, explain);
    }  // namespace
}  // namespace p150a
