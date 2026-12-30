// lokr_fused: in the LoKr backward, U = A^T G travels through L1 and the NoC and serves both dX = U B and dB = U^T X. A group = gr consecutive rows of the grid.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        struct Fused {
            uint32_t fidelity, t, p, q, rt, st, w2t, gb, xb, db;  // t: groups of 32 tokens. w2t: w2 is stored as [S, R]
            uint32_t gr, groups, n, w, qh, kb, sc, first_owner, owners, each, depth, gdepth, share, cr, rounds, c, sh, sw, dh, dw, l1;  // gr: rows of cores in a group, qh: slices worked on at once
        };
        // f has the sizes and the formats
        Fused lay_out(Fused f, const Card& card, const LokrFusedLayout& want) {
            const uint32_t gx = card.columns, gy = card.rows;
            const bool idle = want.idle.value_or(false);
            // The block of R tiles does not change the bits of dX: it is one running sum in R order, carried over from block to block. The separate programs give the same bits if they have at most two blocks
            for (f.kb = std::min(f.rt, 12u); f.rt % f.kb; --f.kb) {}
            for (f.sc = 4; f.kb % f.sc; --f.sc) {}
            Fused best{};
            double cost = 1e30;
            for (uint32_t gr = 1; gr <= gy; ++gr) {
                if (want.rows && gr != want.rows) continue;
                for (const uint32_t qh : {8u, 4u, 2u, 1u}) {
                    if (f.q % qh || (want.half && qh != want.half)) continue;
                    Fused v = f;
                    v.gr = gr, v.qh = qh, v.groups = std::min(gy / gr, f.t), v.n = gx * gr, v.w = ceil_div(f.st, v.n), v.each = ceil_div(f.t, v.groups);
                    if (uint64_t{v.w} * f.rt > card.budget / 4096) continue;
                    const uint32_t used = ceil_div(f.st, v.w);
                    if (idle && used == v.n) continue;
                    // Only cores in the lowest row of a group send. NoC 1 runs upwards, so a sender in a higher row would reach the rows below it by going around the whole column, through the rows of all other groups.
                    // Broadcasts that reserve their path must not meet another broadcast in a router (hardware bug, NOC_CMD_PATH_RESERVE in the maker's NoC documentation)
                    v.first_owner = (idle ? used : 0) / gr * gr + gr - 1, v.owners = ceil_div(v.n - v.first_owner, gr);
                    std::tie(v.sh, v.sw) = subblock(qh, v.w), std::tie(v.dh, v.dw) = subblock(v.w, v.kb);
                    v.share = ceil_div(v.w * f.rt, v.groups);
                    bool ok = false;
                    for (const auto& [depth, gdepth] : {std::pair{2u, 2u}, {2u, 1u}, {1u, 1u}}) {
                        if (ok) break;
                        for (const uint32_t split : {1u, 2u, 4u, 8u}) {
                            v.depth = depth, v.gdepth = gdepth, v.cr = ceil_div(v.share, split), v.rounds = ceil_div(v.share, v.cr), v.c = v.cr * v.rounds;
                            const uint64_t bytes = 4096ull * (2 * v.w * f.rt + (1 + depth + (f.w2t ? 0 : 1)) * qh * v.kb + v.groups * v.cr + qh * v.w + 3)
                                + uint64_t(tt::tile_size(kron_format(f.fidelity))) * f.p * f.q + uint64_t(f.gb) * gdepth * f.p * v.sc + uint64_t(3 * f.xb + 2 * f.db) * qh * v.w;
                            if (bytes <= card.budget) {
                                v.l1 = bytes, ok = true;
                                break;
                            }
                        }
                    }
                    if (!ok) continue;
                    // Cycles of this layout. The constants are fitted to 522 measured layouts of factor 4, 8 and 16 (benchmarks/sweep_fused.py). They only rank layouts and are not times of single steps.
                    // Whether idle cores should supply (idle) is hard to predict from this, so autograd/lokr_sizes.py times both
                    const double slices = f.q / qh, chunks = double(v.each) * slices * (f.rt / v.kb), made = 19.0 * qh * v.kb * f.p;
                    const double eat = 8.0 * (2 * qh + 1) * v.kb * v.w + 2.2 * qh * (f.w2t ? v.w : v.kb) + 330, send = 510.0 * qh * v.kb + 1100;
                    const double work = idle ? std::max(eat, made / v.owners) : eat + made / v.owners;
                    const double cores = chunks * (v.depth > 1 ? std::max(send, work) : send + work) + made;
                    // G is read from DRAM again for every slice of Q rows, X and dX once
                    const double dram = double(f.t) * (double(f.gb) * f.p * f.rt * slices + double(f.xb + f.db) * f.q * f.st) / 360;
                    const double total = std::max(cores, dram) + 0.33 * std::min(cores, dram) + 1000.0 * v.w * f.rt;
                    if (total < cost) cost = total, best = v;
                }
            }
            if (cost >= 1e30) unsupported("lokr_fused: no layout fits in L1");
            return best;
        }
        std::string text(const Fused& f, const Card& card) {
            std::ostringstream o;
            o << "fused device " << card.columns << "x" << card.rows << " groups " << f.groups << " x (" << card.columns << "x" << f.gr << ") t/group " << f.each << " s/core " << f.w << " consumers " << ceil_div(f.st, f.w)
              << " suppliers " << f.owners << " chunk " << f.qh << "x" << f.kb << " reduce " << f.groups << "x" << f.cr << "x" << f.rounds << " cb " << f.l1;
            return o.str();
        }

        // Tensors: G, X, w1, w2, dX, dw2
        ProgramDescriptor build(const Fused& f, const std::vector<ttnn::Tensor>& t) {
            const Topology topo(t.at(0));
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

        Plan make(const LokrFusedRequest& r, const Card& card) {
            const Shape &g = r.g.shape, &x = r.x.shape, &w1 = r.w1.shape, &w = r.w.stored.shape;
            if (w1.size() != 2 || w.size() != 2) bad_call("lokr_fused: w1 and w have to be matrices, not " + shape_text(w1) + " and " + shape_text(w));
            const uint64_t p = w1[0], q = w1[1], s = w[r.w.turned ? 1 : 0], rank = w[r.w.turned ? 0 : 1];
            if (r.w1.format != Format::fp32 || r.w.stored.format != Format::fp32) unsupported("lokr_fused: w1 and w have to be fp32");
            if (!elements(w1) || std::max(p, q) > 16 || !elements(w) || !elements(x) || s % 32 || rank % 32 || x.size() < 2 || x.size() != g.size() || x.end()[-2] % 32 || x.back() != q * s || g.back() != p * rank || !std::equal(x.begin(), x.end() - 1, g.begin())) {
                unsupported("lokr_fused: shapes do not match: g " + shape_text(g) + ", x " + shape_text(x) + ", w1 " + shape_text(w1) + ", w [" + std::to_string(s) + ", " + std::to_string(rank) + "]");
            }
            check_fidelity(Tested::lokr, r.fidelity);
            const Format out = r.out.value_or(r.x.format == Format::fp32 ? Format::fp32 : Format::bf16);
            Fused f{};
            f.fidelity = uint32_t(r.fidelity), f.t = tile_total(rows_of(x)), f.p = p, f.q = q, f.rt = rank / 32, f.st = s / 32, f.w2t = !r.w.turned;
            f.gb = tile_bytes(r.g), f.xb = tile_bytes(r.x), f.db = tile_bytes_out(out);
            f = lay_out(f, card, r.layout);
            return planned(
                card, "lokr_fused", {f.fidelity, f.t, f.p, f.q, f.rt, f.st, f.w2t, f.gb, f.xb, f.db, r.layout.rows, r.layout.half, number(r.layout.idle)}, text(f, card),
                {r.g, r.x, r.w1, r.w.stored}, {{x, out}, {w, Format::fp32}}, [f](const std::vector<ttnn::Tensor>& t) { return build(f, t); }
            );
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const LokrFusedRequest& request, const Card& card) { return remembered(request, card, make); }

    std::vector<ttnn::Tensor> lokr_fused(const ttnn::Tensor& g, const ttnn::Tensor& x, const ttnn::Tensor& w1, const Matrix& w, Fidelity fidelity, std::optional<Format> out, const LokrFusedLayout& layout) {
        return run(*plan(LokrFusedRequest{info_of(g), info_of(x), info_of(w1), {info_of(w.stored), w.turned}, out, fidelity, layout}, card_of(g)), {g, x, w1, w.stored});
    }
}  // namespace p150a
