// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Kohaku-TT 0.1.0 (https://github.com/KohakuBlueleaf/Kohaku-TT), aten/matmul/ktt_gemm/program.cpp, Apache License 2.0, and modified. The original file has no copyright
// line. The changes are this project's, see LICENSE and NOTICE.

// Host side of the GEMM engine shared by tile_map_gemm, sum_gemm, multi_gemm and LoKr: configuration checks, plan (grid, blocks, L1), multicast layout, arguments.
// The planning rules follow Kohaku-TT ktt_gemm/program.cpp (Apache-2.0). Without an explicit kb a bf16 product gets the kb of the stock operation, so the values match too. For fp32 X the stock operation is that of TT-NN, with another kb.
#include "p150a/program.hpp"
#include "p150a/tiles.hpp"

#include <array>
#include <sstream>
#include <tuple>

namespace p150a {
    namespace {
        struct Segment {
            uint32_t map = 0, kt = 0, kb = 0, round = 0, heads = 0, tt = 0, dt = 0;
            std::vector<uint32_t> widths, table;
            uint32_t nk() const { return ceil_div(kt, kb); }
        };
        struct Gemm {
            uint32_t fidelity, direct, w_nk, mt, bm, bn, nbh, nbw, sh, sw, cap_x, cap_y;
            int64_t one_d;
            uint32_t out_bytes;
            std::vector<uint32_t> nts;
            std::vector<Segment> segs;
            std::vector<std::pair<uint32_t, uint32_t>> bytes;  // tile bytes of X and W for each segment
            uint32_t mix_p = 0, mix_q = 0, save = 0, flip = 0;  // left mix after the product (LoKr), saving Z
            uint32_t add = 0;  // adds a bf16 tensor of the output shape at the end
            uint32_t rows_out(uint32_t bm) const { return mix_p ? bm / mix_q * mix_p : bm; }  // output rows produced by a block of bm rows
            uint32_t nt() const {
                uint32_t n = 0;
                for (const auto v : nts) n += v;
                return n;
            }
        };
        struct Plan {
            bool one_d = false;
            uint32_t rows = 0, cols = 0, pcm = 0, pcn = 0, bm = 0, bn = 0, nbh = 0, nbw = 0, sh = 0, sw = 0, l1 = 0;
        };

        // Configuration: fidelity direct w_nk mt | bm bn nbh nbw sh sw (0 = automatic) | cap_x cap_y one_d (-1 = automatic) | output tile bytes,
        // number of splits and their nt, number of segments, then per segment map kt kb round heads tt dt x_bytes w_bytes nsrc widths table-length table. Optionally followed by mix_p mix_q save flip, then add.
        Gemm parse(const Spec& spec) {
            Reader r{spec};
            Gemm g{};
            g.fidelity = r.u(), g.direct = r.u(), g.w_nk = r.u(), g.mt = r.u();
            g.bm = r.u(), g.bn = r.u(), g.nbh = r.u(), g.nbw = r.u(), g.sh = r.u(), g.sw = r.u();
            g.cap_x = r.u(), g.cap_y = r.u(), g.one_d = r.next(), g.out_bytes = r.u();
            const uint32_t nsplit = r.u();
            if (nsplit < 1 || nsplit > 8) fail("1 to 8 outputs");
            for (uint32_t i = 0; i < nsplit; ++i) g.nts.push_back(r.u());
            const uint32_t nseg = r.u();
            if (nseg < 1 || nseg > 4) fail("1 to 4 products");
            for (uint32_t s = 0; s < nseg; ++s) {
                Segment q;
                q.map = r.u(), q.kt = r.u(), q.kb = r.u(), q.round = r.u();
                q.heads = r.u(), q.tt = r.u(), q.dt = r.u();
                const uint32_t xb = r.u(), wb = r.u();
                g.bytes.emplace_back(xb, wb);
                const uint32_t nsrc = r.u();
                if (nsrc < 1 || nsrc > 8) fail("1 to 8 sources per segment");
                uint32_t sum = 0;
                for (uint32_t i = 0; i < nsrc; ++i) q.widths.push_back(r.u()), sum += q.widths.back();
                const uint32_t table = r.u();
                for (uint32_t i = 0; i < table; ++i) q.table.push_back(r.u());
                if (q.kt == 0 || g.mt == 0) fail("length 0");
                if (q.map == 0 && sum != q.kt) fail("the joined widths do not add up to K");
                if (q.map == 1 && (nsrc != 1 || sum != q.kt || q.heads * q.dt != q.kt || q.tt == 0 || g.mt % q.tt)) fail("shapes do not match for the head merge");
                if (q.map == 2) {
                    if (table != q.kt || sum != q.kt) fail("the length of the K table differs from K");
                    std::vector<std::vector<bool>> seen;
                    for (const auto w : q.widths) seen.emplace_back(w, false);
                    for (const auto e : q.table) {  // One-to-one only: refuses out-of-range, duplicate and missing entries
                        const uint32_t src = e >> 24, k = e & 0xffffff;
                        if (src >= nsrc || k >= q.widths[src] || seen[src][k]) fail("the K table is not one-to-one");
                        seen[src][k] = true;
                    }
                }
                if (q.map > 2) fail("unknown tile map");
                g.segs.push_back(q);
            }
            for (const auto n : g.nts) if (n == 0) fail("N is 0");
            if (r.at < spec.size()) {
                g.mix_p = r.u(), g.mix_q = r.u(), g.save = r.u(), g.flip = r.u();
                if (g.mix_p && (!g.mix_q || g.mix_p > 16 || g.mix_q > 16 || g.mt % g.mix_q || nsplit != 1 || nseg != 1)) fail("shapes do not match for the mix");
            }
            if (r.at < spec.size()) {
                g.add = r.u();
                if (g.add && (nsplit != 1 || nseg != 1 || g.out_bytes != 2048)) fail("the addition needs exactly one product and one bf16 output");
            }
            r.end();
            return g;
        }

        constexpr std::array<std::pair<uint32_t, uint32_t>, 8> kSubblocks = {
            {{1, 4}, {4, 1}, {2, 2}, {1, 3}, {3, 1}, {1, 2}, {2, 1}, {1, 1}}
        };

        void place(Plan& p, uint32_t mt, uint32_t nt, uint32_t gx, uint32_t gy) {
            if (p.one_d) {
                p.pcm = ceil_div(mt, gx * gy), p.pcn = nt, p.rows = gy, p.cols = gx;
            } else {
                p.pcm = ceil_div(mt, gy), p.rows = ceil_div(mt, p.pcm);
                p.pcn = ceil_div(nt, gx), p.cols = ceil_div(nt, p.pcn);
            }
        }

        uint32_t l1_bytes(const Gemm& g, const std::vector<uint32_t>& kb, uint32_t bm, uint32_t bn, uint32_t sub) {
            uint64_t n = 2ull * sub * g.out_bytes;
            uint32_t blocks = 0, most = 0;
            for (size_t s = 0; s < g.segs.size(); ++s) {
                n += 2ull * bm * kb[s] * g.bytes[s].first + 2ull * kb[s] * bn * g.bytes[s].second;
                const uint32_t nk = ceil_div(g.segs[s].kt, kb[s]);
                blocks += nk, most = std::max(most, nk);
                if (g.segs.size() > 1 && !g.direct) n += 1ull * bm * bn * (g.segs[s].round ? 4096 : 2048);
            }
            if ((g.direct ? blocks : most) > 1) n += 4096ull * bm * bn;
            if (g.mix_p) n += uint64_t(tt::tile_size(kron_format(g.fidelity))) * g.mix_p * g.mix_q + 4096ull * (1 + bm * bn + (g.save ? 2 * sub : 0));
            if (g.add) n += 3ull * 2048 * g.rows_out(bm) * bn;
            return n > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(n);
        }

        Plan make_plan(Gemm& g, uint32_t gx, uint32_t gy, uint32_t budget) {
            if (g.cap_x) gx = std::min(gx, g.cap_x);
            if (g.cap_y) gy = std::min(gy, g.cap_y);
            const uint32_t mt = g.mt, nt = g.nt();
            Plan p;
            // When mixing, lay out whole groups so that a group of Q rows is never split, then expand to rows
            const uint32_t unit = g.mix_p ? g.mix_q : 1;
            place(p, mt / unit, nt, gx, gy);
            const uint32_t reuse = std::min(p.pcm, p.pcn), pcm_1d = ceil_div(mt / unit, gx * gy);
            const bool one_d = g.one_d < 0 ? pcm_1d >= 3 && pcm_1d > reuse : g.one_d == 1;
            if (one_d) {
                p.one_d = true;
                place(p, mt / unit, nt, gx, gy);
            }
            const uint32_t groups = p.pcm;
            p.pcm *= unit;
            std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>> splits;
            for (uint32_t nbh = 1; nbh <= groups; ++nbh) {
                const uint32_t bm = ceil_div(groups, nbh) * unit;
                if (nbh > 1 && (nbh - 1) * bm >= p.pcm) continue;
                for (uint32_t nbw = 1; nbw <= p.pcn; ++nbw) {
                    const uint32_t bn = ceil_div(p.pcn, nbw);
                    if (nbw > 1 && (nbw - 1) * bn >= p.pcn) continue;
                    if (p.one_d && nt >= 8 && nbw < 2) continue;
                    splits.emplace_back(nbh * nbw, nbw * mt + nbh * nt, nbh, nbw);
                }
            }
            std::sort(splits.begin(), splits.end());
            if (g.bm) splits = {{1, 0, g.nbh, g.nbw}};
            for (const auto& [count, cost, nbh, nbw] : splits) {
                const uint32_t bm = g.bm ? g.bm : ceil_div(groups, nbh) * unit, bn = g.bn ? g.bn : ceil_div(p.pcn, nbw);
                auto sub = kSubblocks.back();
                for (const auto& s : kSubblocks) {
                    if (bm % s.first == 0 && bn % s.second == 0 && (!g.mix_p || s.first == 1)) {
                        sub = s;
                        break;
                    }
                }
                if (g.sh) sub = {g.sh, g.sw};
                if (sub.first == 0 || sub.second == 0 || sub.first * sub.second > 4 || bm % sub.first || bn % sub.second || (g.mix_p && (sub.first != 1 || bm % unit)) || bm * nbh < p.pcm || bn * nbw < p.pcn) {
                    fail("the given block plan does not fit");
                }
                for (const uint32_t most : {16u, 8u, 4u, 2u, 1u}) {
                    std::vector<uint32_t> kb;
                    for (const auto& q : g.segs) kb.push_back(q.kb ? std::min(q.kb, q.kt) : std::min(most, q.kt));
                    const uint32_t l1 = l1_bytes(g, kb, bm, bn, sub.first * sub.second);
                    if (l1 <= budget) {
                        p.bm = bm, p.bn = bn, p.nbh = nbh, p.nbw = nbw, p.sh = sub.first, p.sw = sub.second, p.l1 = l1;
                        for (size_t s = 0; s < kb.size(); ++s) g.segs[s].kb = kb[s];
                        return p;
                    }
                }
            }
            fail("no plan fits in L1");
        }

        std::string text(const Gemm& g, const Plan& p, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << (p.one_d ? "1d" : "2d") << " device " << gx << "x" << gy << " cores " << p.cols << "x" << p.rows << " pc " << p.pcm << "x" << p.pcn << " block "
              << p.bm << "x" << p.bn << " x " << p.nbh << "x" << p.nbw << " sub " << p.sh << "x" << p.sw << " kb";
            for (const auto& s : g.segs) o << " " << s.kb << "/" << s.kt;
            if (g.mix_p) o << " mix " << g.mix_p << "x" << g.mix_q << (g.save ? " save" : "");
            if (g.add) o << " add";
            o << " cb " << p.l1;
            return o.str();
        }

        std::string explain_gemm(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Gemm g = parse(spec);
            const Plan p = make_plan(g, gx, gy, budget);
            return text(g, p, gx, gy);
        }

        tt::tt_metal::ProgramDescriptor build_gemm(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            using namespace tt::tt_metal;
            Gemm g = parse(spec);
            const uint32_t nseg = g.segs.size(), nsplit = g.nts.size(), nt = g.nt();
            // Tensor order: sources of each segment, W per split of each segment, mix factor, addend, outputs.
            size_t at = 0;
            std::vector<std::vector<const ttnn::Tensor*>> xs(nseg), ws(nseg);
            std::vector<Expected> expected;
            const auto take = [&](tt::DataFormat format, uint64_t rows, uint32_t columns) {
                if (at == t.size()) fail("tensor count differs from the configuration");
                expected.push_back({format, rows * columns});
                return &t.at(at++);
            };
            const uint64_t rows = g.rows_out(g.mt);
            for (uint32_t s = 0; s < nseg; ++s) for (const auto width : g.segs[s].widths) xs[s].push_back(take(stored_as(g.bytes[s].first), g.mt, width));
            for (uint32_t s = 0; s < nseg; ++s) for (const auto n : g.nts) ws[s].push_back(take(stored_as(g.bytes[s].second), g.segs[s].kt, n));
            const ttnn::Tensor* mixer = g.mix_p ? take(tt::DataFormat::Float32, 1, 1) : nullptr;
            const ttnn::Tensor* addend = g.add ? take(tt::DataFormat::Float16_b, rows, nt) : nullptr;
            std::vector<const ttnn::Tensor*> outs;
            for (const auto n : g.nts) outs.push_back(take(stored_as(g.out_bytes), rows, n));
            const ttnn::Tensor* saved = g.save ? take(tt::DataFormat::Float32, g.mt, nt) : nullptr;
            check_tensors(t, expected);
            const Topology topo(t.at(0));
            // A circular buffer must always be a multiple of the tiles pushed and popped at once (otherwise it overruns at the end)
            const Plan p = make_plan(g, topo.gx, topo.gy, budget());
            plan_text = text(g, p, topo.gx, topo.gy);

            ProgramDescriptor desc;
            const CoreRangeSet all(CoreRange(CoreCoord(0, 0), CoreCoord(p.cols - 1, p.rows - 1)));
            const uint32_t sub = p.sh * p.sw;
            uint32_t blocks = 0, most = 0;
            std::vector<uint32_t> fp32 = {24};
            for (uint32_t s = 0; s < nseg; ++s) {
                const auto& q = g.segs[s];
                add_cb(desc, all, s, 2 * p.bm * q.kb, format_of(*xs[s][0]));
                add_cb(desc, all, 4 + s, 2 * q.kb * p.bn, format_of(*ws[s][0]));
                if (nseg > 1 && !g.direct) {
                    add_cb(desc, all, 20 + s, p.bm * p.bn, q.round ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b);
                    if (q.round) fp32.push_back(20 + s);
                }
                blocks += q.nk(), most = std::max(most, q.nk());
            }
            add_cb(desc, all, 16, 2 * sub, format_of(*outs[0]));
            if ((g.direct ? blocks : most) > 1) add_cb(desc, all, 24, p.bm * p.bn, tt::DataFormat::Float32);
            if (g.mix_p) {
                add_cb(desc, all, 28, g.mix_p * g.mix_q, kron_format(g.fidelity));
                add_cb(desc, all, 31, 1, tt::DataFormat::Float32);
                add_cb(desc, all, 29, p.bm * p.bn, tt::DataFormat::Float32);
                if (saved) add_cb(desc, all, 30, 2 * sub, tt::DataFormat::Float32);
            }
            if (addend) {  // 26 base output (two blocks), 27 rounded adapter output (one block)
                const uint32_t tiles = g.rows_out(p.bm) * p.bn;
                add_cb(desc, all, 26, 2 * tiles, tt::DataFormat::Float16_b);
                add_cb(desc, all, 27, tiles, tt::DataFormat::Float16_b);
            }
            for (uint32_t id = 0; id < 4; ++id) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all, .initial_value = 0});
            }

            std::vector<uint32_t> ac = {g.mix_p, g.mix_q, saved ? saved->buffer()->address() : 0, g.mt, nt, p.bm, p.bn, p.nbh, p.nbw, p.sh, p.sw, nseg, nsplit};
            std::vector<uint32_t> wc = {g.mix_p, g.mix_q, mixer ? mixer->buffer()->address() : 0, g.flip, nt, p.bn, p.nbh, p.nbw, nseg, nsplit, g.w_nk, addend ? addend->buffer()->address() : 0, p.bm, p.sh, p.sw};
            std::vector<uint32_t> cc = {p.bm, p.bn, p.nbh * p.nbw, p.sh, p.sw, g.w_nk, nseg, g.direct, g.mix_p, g.mix_q, g.save, g.add};
            for (uint32_t i = 0, first = 0; i < nsplit; first += g.nts[i++]) {
                ac.insert(ac.end(), {outs[i]->buffer()->address(), g.nts[i], first});
                wc.insert(wc.end(), {g.nts[i], first});
            }
            for (uint32_t s = 0; s < nseg; ++s) {
                const auto& q = g.segs[s];
                ac.insert(ac.end(), {q.map, q.kt, q.kb, q.nk(), s, static_cast<uint32_t>(q.widths.size()), q.heads, q.tt, q.dt});
                for (uint32_t i = 0, first = 0; i < q.widths.size(); first += q.widths[i++]) {
                    ac.insert(ac.end(), {xs[s][i]->buffer()->address(), q.widths[i], first});
                }
                ac.insert(ac.end(), q.table.begin(), q.table.end());
                wc.insert(wc.end(), {q.kt, q.kb, q.nk(), 4 + s});
                for (const auto* w : ws[s]) wc.push_back(w->buffer()->address());
                cc.insert(cc.end(), {s, 4 + s, q.kb, q.nk(), q.kt - (q.nk() - 1) * q.kb, 20 + s});
            }

            using Args = std::vector<uint32_t>;
            KernelDescriptor::RuntimeArgs aa[2], wa[2];
            std::vector<CoreRange> acores[2], wcores[2];
            const auto rect = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t n) {
                const auto a = topo.physical(x0, y0), b = topo.physical(x1, y1);
                return Args{a.first, a.second, b.first, b.second, n};
            };
            const Args none(5, 0);
            const auto add = [&](uint32_t x, uint32_t y, bool as, uint32_t m0, uint32_t n0, const Args& ra, std::pair<uint32_t, uint32_t> from) {
                const CoreCoord c(x, y);
                Args a = {m0, n0, std::min(m0 + p.pcm, g.mt), std::min(n0 + p.pcn, nt)};
                a.insert(a.end(), ra.begin(), ra.end());
                a.insert(a.end(), {from.first, from.second});
                aa[as].push_back({c, a}), acores[as].emplace_back(c, c);
                const bool top = y == 0;
                const Args rw = p.rows > 1 ? rect(x, 1, x, p.rows - 1, p.rows - 1) : none;
                const auto wf = topo.physical(x, 0);
                Args w = {n0};
                w.insert(w.end(), rw.begin(), rw.end());
                w.insert(w.end(), {wf.first, wf.second, m0, std::min(m0 + p.pcm, g.mt), std::min(n0 + p.pcn, nt)});
                wa[top].push_back({c, w}), wcores[top].emplace_back(c, c);
            };
            if (p.one_d) {
                uint32_t i = 0;
                for (uint32_t x = 0; x < p.cols; ++x) {
                    for (uint32_t y = 0; y < p.rows; ++y, ++i) add(x, y, true, i * p.pcm, 0, none, {0, 0});
                }
            } else {
                for (auto [x0, x1] : topo.panels) {
                    if (x0 >= p.cols) continue;
                    x1 = std::min(x1, p.cols - 1);
                    for (uint32_t x = x0; x <= x1; ++x) {
                        for (uint32_t y = 0; y < p.rows; ++y) {
                            // NoC 1 rectangles go from the large coordinate to the small one
                            add(x, y, x == x1, y * p.pcm, x * p.pcn, x1 > x0 ? rect(x1 - 1, y, x0, y, x1 - x0) : none, topo.physical(x1, y));
                        }
                    }
                }
            }
            for (const int send : {0, 1}) {
                const std::vector<std::pair<std::string, std::string>> d = send ? std::vector<std::pair<std::string, std::string>>{{"SENDER", "1"}} : std::vector<std::pair<std::string, std::string>>{};
                if (!aa[send].empty()) desc.kernels.push_back(data_kernel("gemm_a_writer.cpp", 0, acores[send], aa[send], ac, t.at(0), d));
                if (!wa[send].empty()) desc.kernels.push_back(data_kernel("gemm_w_reader.cpp", 1, wcores[send], wa[send], wc, t.at(0), d));
            }
            desc.kernels.push_back(compute_kernel("gemm_compute.cpp", all, g.fidelity, cc, fp32,
                nseg == 2 && !g.direct && !g.segs[0].round && !g.segs[1].round && outs[0]->dtype() == DataType::BFLOAT16
                    ? std::vector<std::pair<std::string, std::string>>{{"FPU_ADD", "1"}} : std::vector<std::pair<std::string, std::string>>{}));
            return desc;
        }

        const bool registered = add_op("gemm", build_gemm, explain_gemm);
    }  // namespace
}  // namespace p150a
