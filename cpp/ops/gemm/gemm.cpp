// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Kohaku-TT 0.1.0 (https://github.com/KohakuBlueleaf/Kohaku-TT), aten/matmul/ktt_gemm/program.cpp, Apache License 2.0, and modified. The original file has no copyright
// line. The changes are this project's, see LICENSE and NOTICE.

// Host side of the GEMM engine shared by tile_map_gemm, sum_gemm, multi_gemm and LoKr: configuration checks, plan (grid, blocks, L1), multicast layout, arguments.
// The planning rules follow Kohaku-TT ktt_gemm/program.cpp (Apache-2.0). Without an explicit kb a bf16 product gets the kb of the stock operation, so the values match too. For fp32 X the stock operation is that of TT-NN, with another kb.
#include "measured.hpp"
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <array>
#include <numeric>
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
            uint32_t fidelity, direct, w_nk, mt;
            GemmLayout at;  // what was asked for
            uint32_t out_bytes;
            std::vector<uint32_t> nts;
            std::vector<Segment> segs;
            std::vector<std::pair<uint32_t, uint32_t>> bytes;  // tile bytes of X and W for each segment
            uint32_t mix_p = 0, mix_q = 0, save = 0, flip = 0;  // left mix after the product (LoKr), saving Z
            uint32_t add = 0;  // adds a bf16 tensor of the output shape at the end
            uint64_t rows_out(uint32_t bm) const { return mix_p ? uint64_t{bm} / mix_q * mix_p : bm; }  // output rows produced by a block of bm rows
            uint32_t nt() const {
                uint32_t n = 0;
                for (const auto v : nts) n += v;
                return n;
            }
        };
        struct Blocks {
            bool one_d = false;
            uint32_t rows = 0, cols = 0, pcm = 0, pcn = 0, bm = 0, bn = 0, nbh = 0, nbw = 0, sh = 0, sw = 0, l1 = 0;
        };

        // The numbers that name the program. Those of a measured layout (measured.hpp) have the layout and the addend left out: a sum with an addend takes the layout of the product without it.
        Spec numbers(const Gemm& g, bool measured) {
            const auto& at = g.at;
            Spec n{g.fidelity, g.direct, g.w_nk, g.mt};
            if (measured) n.insert(n.end(), 6, 0);
            else n.insert(n.end(), {at.bm, at.bn, at.nbh, at.nbw, at.sh, at.sw});
            n.insert(n.end(), {at.columns, at.rows, measured ? 0 : number(at.one_d), g.out_bytes});
            n.push_back(g.nts.size()), n.insert(n.end(), g.nts.begin(), g.nts.end());
            n.push_back(g.segs.size());
            for (size_t s = 0; s < g.segs.size(); ++s) {
                const auto& q = g.segs[s];
                n.insert(n.end(), {q.map, q.kt, q.kb, q.round, q.heads, q.tt, q.dt, g.bytes[s].first, g.bytes[s].second});
                n.push_back(q.widths.size()), n.insert(n.end(), q.widths.begin(), q.widths.end());
                n.push_back(q.table.size()), n.insert(n.end(), q.table.begin(), q.table.end());
            }
            const bool add = g.add && !measured;
            if (g.mix_p || add) n.insert(n.end(), {g.mix_p, g.mix_q, g.save, g.flip});
            if (add) n.push_back(1);
            return n;
        }
        std::string key_of(const Gemm& g, const Card& card) {
            std::string key = std::to_string(card.columns) + "x" + std::to_string(card.rows) + "|";
            for (const auto v : numbers(g, true)) key += std::to_string(v) + ",";
            key.pop_back();
            return key;
        }

        constexpr std::array<std::pair<uint32_t, uint32_t>, 8> kSubblocks = {
            {{1, 4}, {4, 1}, {2, 2}, {1, 3}, {3, 1}, {1, 2}, {2, 1}, {1, 1}}
        };

        void place(Blocks& p, uint32_t mt, uint32_t nt, uint32_t gx, uint32_t gy) {
            if (p.one_d) {
                p.pcm = ceil_div(mt, gx * gy), p.pcn = nt, p.rows = gy, p.cols = gx;
            } else {
                p.pcm = ceil_div(mt, gy), p.rows = ceil_div(mt, p.pcm);
                p.pcn = ceil_div(nt, gx), p.cols = ceil_div(nt, p.pcn);
            }
        }

        uint64_t l1_bytes(const Gemm& g, const std::vector<uint32_t>& kb, uint32_t bm, uint32_t bn, uint32_t sub) {
            uint64_t n = 2ull * sub * g.out_bytes;
            const uint64_t block = uint64_t{bm} * bn;
            const auto add = [&](uint64_t tiles, uint64_t bytes) { n = plus(n, times(tiles, bytes)); };
            uint32_t blocks = 0, most = 0;
            for (size_t s = 0; s < g.segs.size(); ++s) {
                add(times(bm, kb[s]), 2ull * g.bytes[s].first), add(times(kb[s], bn), 2ull * g.bytes[s].second);
                const uint32_t nk = ceil_div(g.segs[s].kt, kb[s]);
                blocks += nk, most = std::max(most, nk);
                if (g.segs.size() > 1 && !g.direct) add(block, g.segs[s].round ? 4096 : 2048);
            }
            if ((g.direct ? blocks : most) > 1) add(block, 4096);
            if (g.mix_p) add(g.mix_p * g.mix_q, tt::tile_size(kron_format(g.fidelity))), add(plus(block, 1 + (g.save ? 2 * sub : 0)), 4096);
            if (g.add) add(times(g.rows_out(bm), bn), 3 * 2048);
            return n;
        }

        // Every way to cut n into equal blocks, as (number of blocks, size), without those that only add empty blocks. About 2 * sqrt(n) of them
        std::vector<std::pair<uint32_t, uint32_t>> cuts(uint32_t n) {
            std::vector<std::pair<uint32_t, uint32_t>> out{{1, n}};
            while (out.back().second > 1) {
                const uint32_t count = ceil_div(n, out.back().second - 1);
                out.emplace_back(count, ceil_div(n, count));
            }
            return out;
        }

        // Fills in the K blocks that were left open.
        Blocks make_blocks(Gemm& g, uint32_t gx, uint32_t gy, uint32_t budget) {
            const auto& at = g.at;
            if (at.columns) gx = std::min(gx, at.columns);
            if (at.rows) gy = std::min(gy, at.rows);
            const uint32_t mt = g.mt, nt = g.nt();
            Blocks p;
            // When mixing, lay out whole groups so that a group of Q rows is never split, then expand to rows
            const uint32_t unit = g.mix_p ? g.mix_q : 1;
            place(p, mt / unit, nt, gx, gy);
            const uint32_t reuse = std::min(p.pcm, p.pcn), pcm_1d = ceil_div(mt / unit, gx * gy);
            const bool one_d = at.one_d.value_or(pcm_1d >= 3 && pcm_1d > reuse);
            if (one_d) {
                p.one_d = true;
                place(p, mt / unit, nt, gx, gy);
            }
            const uint32_t groups = p.pcm;
            p.pcm *= unit;
            struct Try { uint64_t count, cost; uint32_t nbh, nbw, bm, bn; };
            std::vector<Try> tries;
            if (at.bm) {
                tries = {{1, 0, at.nbh, at.nbw, at.bm, at.bn}};
            } else {
                for (const auto& [nbh, rows] : cuts(groups)) {
                    for (const auto& [nbw, bn] : cuts(p.pcn)) {
                        if (p.one_d && nt >= 8 && nbw < 2) continue;
                        tries.push_back({uint64_t{nbh} * nbw, uint64_t{nbw} * mt + uint64_t{nbh} * nt, nbh, nbw, rows * unit, bn});
                    }
                }
                std::sort(tries.begin(), tries.end(), [](const Try& a, const Try& b) { return std::tie(a.count, a.cost, a.nbh, a.nbw) < std::tie(b.count, b.cost, b.nbh, b.nbw); });
            }
            for (const auto& [count, cost, nbh, nbw, bm, bn] : tries) {
                auto sub = kSubblocks.back();
                for (const auto& s : kSubblocks) {
                    if (bm % s.first == 0 && bn % s.second == 0 && (!g.mix_p || s.first == 1)) {
                        sub = s;
                        break;
                    }
                }
                if (at.sh) sub = {at.sh, at.sw};
                if (sub.first == 0 || sub.second == 0 || uint64_t{sub.first} * sub.second > 4 || bm % sub.first || bn % sub.second || (g.mix_p && (sub.first != 1 || bm % unit)) || uint64_t{bm} * nbh < p.pcm || uint64_t{bn} * nbw < p.pcn
                    || uint64_t{bm} * (nbh - 1) >= p.pcm || uint64_t{bn} * (nbw - 1) >= p.pcn || uint64_t{nbh} * nbw > UINT32_MAX) {
                    unsupported("the given layout does not fit");
                }
                for (const uint32_t most : {16u, 8u, 4u, 2u, 1u}) {
                    std::vector<uint32_t> kb;
                    for (const auto& q : g.segs) kb.push_back(q.kb ? std::min(q.kb, q.kt) : std::min(most, q.kt));
                    const uint64_t l1 = l1_bytes(g, kb, bm, bn, sub.first * sub.second);
                    if (l1 <= budget) {
                        p.bm = bm, p.bn = bn, p.nbh = nbh, p.nbw = nbw, p.sh = sub.first, p.sw = sub.second, p.l1 = l1;
                        for (size_t s = 0; s < kb.size(); ++s) g.segs[s].kb = kb[s];
                        return p;
                    }
                }
            }
            unsupported("no layout of this matrix product fits in L1");
        }

        std::string text(const Gemm& g, const Blocks& p, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << (p.one_d ? "1d" : "2d") << " device " << gx << "x" << gy << " cores " << p.cols << "x" << p.rows << " pc " << p.pcm << "x" << p.pcn << " block "
              << p.bm << "x" << p.bn << " x " << p.nbh << "x" << p.nbw << " sub " << p.sh << "x" << p.sw << " kb";
            for (const auto& s : g.segs) o << " " << s.kb << "/" << s.kt;
            if (g.mix_p) o << " mix " << g.mix_p << "x" << g.mix_q << (g.save ? " save" : "");
            if (g.add) o << " add";
            o << " cb " << p.l1;
            return o.str();
        }

        // Tensors: the sources of each product, the W of each output of each product, w1, addend, then the outputs and Z
        tt::tt_metal::ProgramDescriptor build(const Gemm& g, const Blocks& p, const std::vector<ttnn::Tensor>& t) {
            using namespace tt::tt_metal;
            const uint32_t nseg = g.segs.size(), nsplit = g.nts.size(), nt = g.nt();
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

        // Looked at once, when the library is loaded
        const bool use_measured = [] {
            const char* off = std::getenv("P150A_TUNED");
            return !(off && std::string(off) == "0");
        }();

        // Takes the measured layout of this product, or the block shape of the nearest one that differs only in M (tokens), with the blocks counted again. False if there is none.
        bool take_measured(Gemm& g, const Card& card) {
            if (!use_measured || g.at.bm || g.at.one_d) return false;
            const auto [hit, exact] = measured(card.chip, key_of(g, card));
            if (!hit || (!exact && g.segs[0].map == 1)) return false;
            const auto [bm, bn, nbh, nbw, sh, sw] = hit->plan;
            auto& at = g.at;
            at.bm = bm, at.bn = bn, at.nbh = nbh, at.nbw = nbw, at.sh = sh, at.sw = sw, at.one_d = hit->one_d != 0;
            if (!exact) {
                const uint32_t gx = at.columns ? std::min(card.columns, at.columns) : card.columns, gy = at.rows ? std::min(card.rows, at.rows) : card.rows, unit = g.mix_p ? bm : 1;
                at.nbh = ceil_div(ceil_div(g.mt / unit, *at.one_d ? gx * gy : gy) * unit, bm);
            }
            return true;
        }

        // The inputs in the order of build(). `outputs` come after them.
        Plan finish(Gemm g, const Card& card, std::vector<TensorInfo> inputs, std::vector<TensorInfo> outputs) {
            check_pages(inputs), check_pages(outputs);  // before the search, which takes longer for more tiles
            const Gemm asked = g;
            std::string note;
            Blocks p;
            Gemm named = g;
            if (take_measured(named, card)) {
                g = named;
                try {
                    p = make_blocks(g, card.columns, card.rows, card.budget);
                } catch (const Unsupported&) {  // measured for another M or budget
                    g = named = asked, p = {};
                    note = ", the measured layout does not fit";
                }
            }
            if (!p.l1) p = make_blocks(g, card.columns, card.rows, card.budget);
            auto plan = planned(card, "gemm", numbers(named, false), text(g, p, card.columns, card.rows) + note, std::move(inputs), std::move(outputs), [g, p](const std::vector<ttnn::Tensor>& t) { return build(g, p, t); });
            plan.tuning = key_of(asked, card);
            return plan;
        }

        // ---- from the requests

        bool same_type(Format a, Format b) { return (a == Format::bfp8 ? Format::bf16 : a) == (b == Format::bfp8 ? Format::bf16 : b); }  // frameworks call a bfp8 tensor bf16
        bool same_lead(const Shape& a, const Shape& b) { return a.size() == b.size() && std::equal(a.begin(), a.end() - 1, b.begin()); }

        // What every X has to be, compared with the first one
        void check_x(const TensorInfo& x, const TensorInfo& first) {
            if (x.shape.size() < 2 || !same_lead(x.shape, first.shape)) bad_call("the leading dimensions differ: " + shape_text(first.shape) + " and " + shape_text(x.shape));
            if (!same_type(x.format, first.format)) bad_call("the formats of X differ");
            if (!elements(x.shape)) bad_call("X is empty");
            if (x.shape.back() % 32) unsupported("K " + std::to_string(x.shape.back()) + " is not a multiple of 32 (values in the padding of the tiles could leak in)");
        }
        // N of a weight for this K
        uint32_t columns_of(const Weight& w, uint64_t k) {
            const Shape& s = w.stored.shape;
            if (s.size() != 2 || s[w.turned ? 1 : 0] != k) bad_call("a weight has to be [K, N] with K " + std::to_string(k) + ", not " + shape_text(w.turned && s.size() == 2 ? Shape{s[1], s[0]} : s));
            return s[w.turned ? 0 : 1];
        }

        Format out_of(const GemmOptions& o, Format x) { return o.out.value_or(x == Format::fp32 ? Format::fp32 : Format::bf16); }
        // The numbers that all products share. mt: rows of tiles
        Gemm start(const GemmOptions& o, Tested kernels, uint64_t mt, bool turned, Format x) {
            check_fidelity(kernels, o.fidelity);
            const auto& at = o.layout;
            const std::array block{at.bm, at.bn, at.nbh, at.nbw, at.sh, at.sw};
            if (std::count(block.begin(), block.end(), 0u) % block.size()) bad_call("a layout needs all of bm, bn, nbh, nbw, sh and sw, or none of them");
            Gemm g{};
            g.fidelity = uint32_t(o.fidelity), g.w_nk = turned, g.mt = tile_total(mt), g.at = o.layout;
            g.out_bytes = tile_bytes_out(out_of(o, x));
            return g;
        }
        Format out_of(const Gemm& g) { return g.out_bytes == 4096 ? Format::fp32 : Format::bf16; }
        void add_output(Gemm& g, uint32_t n) {
            if (!n) unsupported("N is 0");
            g.nts.push_back(tiles_across(n));
        }
        Shape with_last(Shape s, uint32_t n) { return s.back() = n, s; }

        Plan make(const TileMapGemmRequest& r, const Card& card) {
            if (r.map > TileMap::permutation) bad_call("unknown map");
            if (r.xs.empty()) bad_call("no inputs");
            const Shape& x = r.xs[0].shape;
            Segment q;
            uint64_t k = 0, mt = 0;
            Shape out;
            if (r.map == TileMap::head_merge) {
                if (r.xs.size() != 1 || x.size() != 4) bad_call("the heads are merged from one [B, H, M, D]");
                check_x(r.xs[0], r.xs[0]);
                q.map = 1, q.heads = x[1], q.tt = tiles_across(x[2]), q.dt = tiles_across(x[3]);
                k = uint64_t{x[1]} * x[3], mt = times(x[0], q.tt), out = {x[0], x[2], 0};
            } else {
                for (const auto& v : r.xs) check_x(v, r.xs[0]), k += v.shape.back(), q.widths.push_back(tiles_across(v.shape.back()));
                mt = rows_of(x), out = x;
            }
            if (r.map == TileMap::permutation) {  // one-to-one only: refuses out-of-range, duplicate and missing entries
                std::vector<bool> seen(r.order.size() == k / 32 ? r.order.size() : 0);
                for (const auto v : r.order) {
                    if (v >= seen.size() || seen[v]) bad_call("the order of the columns of tiles is not one-to-one");
                    seen[v] = true;
                }
                if (seen.size() != k / 32) bad_call("the order needs one entry for each of the " + std::to_string(k / 32) + " columns of tiles");
                if (seen.size() > 200) unsupported("an order of more than 200 columns of tiles");
                std::vector<uint32_t> where;
                for (uint32_t i = 0; i < q.widths.size(); ++i) for (uint32_t j = 0; j < q.widths[i]; ++j) where.push_back(i << 24 | j);
                q.map = 2;
                for (const auto v : r.order) q.table.push_back(where[v]);
            } else if (!r.order.empty()) {
                bad_call("an order is only for the map `permutation`");
            }
            const uint32_t n = columns_of(r.w, k);
            const uint32_t bytes = tile_bytes(r.xs[0]);
            for (const auto& v : r.xs) if (v.format != r.xs[0].format) unsupported("bf16 and bfp8 inputs in one product");
            Gemm g = start(r.options, Tested::gemm, mt, r.w.turned, r.xs[0].format);
            if (r.xs.size() > 8) unsupported("more than 8 inputs");
            q.kt = tiles_across(k), q.kb = r.options.kb;
            if (r.map == TileMap::head_merge) q.widths = {q.kt};
            g.segs = {q}, g.bytes = {{bytes, tile_bytes(r.w.stored)}};
            add_output(g, n);
            std::vector<TensorInfo> inputs = r.xs;
            inputs.push_back(r.w.stored);
            return finish(g, card, inputs, {{with_last(out, n), out_of(g)}});
        }

        Plan make(const SumGemmRequest& r, const Card& card) {
            if (r.products.empty()) bad_call("no products");
            const auto& first = r.products[0];
            const auto n_of = [](const Weight& w) {
                if (w.stored.shape.size() != 2) bad_call("a weight has to be [K, N], not " + shape_text(w.stored.shape));
                return w.stored.shape[w.turned ? 0 : 1];
            };
            const uint32_t n = n_of(first.w);
            for (const auto& p : r.products) {
                if (n_of(p.w) != n || p.x.shape.empty() || !same_lead(p.x.shape, first.x.shape)) bad_call("the products of a sum have to have the same leading dimensions and the same N");
            }
            for (const auto& p : r.products) {
                check_x(p.x, p.x), columns_of(p.w, p.x.shape.back());
                tile_bytes(p.x), tile_bytes(p.w.stored);
            }
            for (const auto& p : r.products) if (p.w.turned != first.w.turned) unsupported("weights that are stored in different directions (KN and NK)");
            if (r.products.size() > 4) unsupported("more than 4 products");
            Gemm g = start(r.options, Tested::gemm, rows_of(first.x.shape), first.w.turned, first.x.format);
            g.direct = r.direct;
            add_output(g, n);
            std::vector<TensorInfo> inputs, weights;
            for (const auto& p : r.products) {
                const Format round = p.round.value_or(p.x.format == Format::fp32 ? Format::fp32 : Format::bf16);
                if (!plain(round)) unsupported("a product is rounded to bf16 or fp32");
                Segment q;
                q.kt = tiles_across(p.x.shape.back()), q.kb = p.kb ? p.kb : r.options.kb, q.round = round == Format::fp32, q.widths = {q.kt};
                g.segs.push_back(q), g.bytes.emplace_back(tile_bytes(p.x), tile_bytes(p.w.stored));
                inputs.push_back(p.x), weights.push_back(p.w.stored);
            }
            if (r.products.size() == 1 && !r.direct && !g.segs[0].round && out_of(g) == Format::fp32) unsupported("a single product that is rounded to bf16 and comes out in fp32");  // only a sum has a buffer in between
            inputs.insert(inputs.end(), weights.begin(), weights.end());
            return finish(g, card, inputs, {{with_last(first.x.shape, n), out_of(g)}});
        }

        Plan make(const MultiGemmRequest& r, const Card& card) {
            if (r.ws.empty()) bad_call("no weights");
            check_x(r.x, r.x);
            for (const auto& w : r.ws) columns_of(w, r.x.shape.back());
            for (const auto& w : r.ws) if (w.turned != r.ws[0].turned) unsupported("weights that are stored in different directions (KN and NK)");
            for (const auto& w : r.ws) if (tile_bytes(w.stored) != tile_bytes(r.ws[0].stored)) unsupported("weights in different formats");
            if (r.ws.size() > 8) unsupported("more than 8 outputs");
            Gemm g = start(r.options, Tested::gemm, rows_of(r.x.shape), r.ws[0].turned, r.x.format);
            Segment q;
            q.kt = tiles_across(r.x.shape.back()), q.kb = r.options.kb, q.widths = {q.kt};
            g.segs = {q}, g.bytes = {{tile_bytes(r.x), tile_bytes(r.ws[0].stored)}};
            std::vector<TensorInfo> inputs{r.x}, outputs;
            for (const auto& w : r.ws) {
                const uint32_t n = columns_of(w, r.x.shape.back());
                add_output(g, n), inputs.push_back(w.stored), outputs.push_back({with_last(r.x.shape, n), out_of(g)});
            }
            return finish(g, card, inputs, outputs);
        }

        Plan make(const MmMixRequest& r, const Card& card) {
            const Shape &x = r.x.shape, &w = r.w.stored.shape;
            if (w.size() != 2) bad_call("w has to be [S, R], not " + shape_text(w));
            const uint32_t s = w[r.w.turned ? 1 : 0], n = w[r.w.turned ? 0 : 1];
            const uint64_t all = elements(x), rows = s ? all / 32 / s : 0;  // rows of tiles of the stacked x
            if (!s || !n || !r.q || !all || s % 32 || n % 32 || !whole_tiles(x) || rows * 32 * s != all || rows % r.q || (x.back() != s && x.back() != uint64_t{r.q} * s)) {
                unsupported("shapes do not match: x " + shape_text(x) + ", w [" + std::to_string(s) + ", " + std::to_string(n) + "], Q " + std::to_string(r.q));
            }
            uint32_t p = 0;
            if (r.w1) {
                const Shape& f = r.w1->shape;
                if (r.w1->format != Format::fp32 || f.size() != 2 || f[r.flip ? 0 : 1] != r.q || !elements(f) || std::max(f[0], f[1]) > 16) unsupported("w1 has to be fp32 [P, Q] with sides up to 16, not " + shape_text(f) + " for Q " + std::to_string(r.q));
                p = f[r.flip ? 1 : 0];
            }
            if (!r.w1 && r.save_z) bad_call("without w1, Z is the output itself");
            const Format out = out_of(r.options, r.x.format);
            if (r.addend && (*r.addend != TensorInfo{r.sizes, Format::bf16} || out != Format::bf16)) unsupported("the addend and the output have to be bf16 in the same shape: " + shape_text(r.addend->shape) + " and " + shape_text(r.sizes));
            Gemm g = start(r.options, Tested::lokr, rows, r.w.turned, r.x.format);
            Segment q;
            q.kt = s / 32, q.kb = r.options.kb, q.widths = {q.kt};
            g.segs = {q}, g.bytes = {{tile_bytes(r.x), tile_bytes(r.w.stored)}};
            add_output(g, n);
            if (p) g.mix_p = p, g.mix_q = r.q, g.save = r.save_z, g.flip = r.flip;
            g.add = r.addend.has_value();
            std::vector<TensorInfo> inputs{r.x, r.w.stored}, outputs{{r.sizes, out}};
            if (r.w1) inputs.push_back(*r.w1);
            if (r.addend) inputs.push_back(*r.addend);
            if (r.save_z) outputs.push_back({{tile_total(rows / r.q), r.q * 32, n}, Format::fp32});
            const uint64_t made = times(p ? rows / r.q * p : rows, n / 32);
            if (!whole_tiles(r.sizes) || elements(r.sizes) / 1024 != made) bad_call("the output has " + std::to_string(made) + " tiles, which is not " + shape_text(r.sizes));
            return finish(g, card, inputs, outputs);
        }

        std::vector<ttnn::Tensor> run_all(const Request& request, const std::vector<ttnn::Tensor>& inputs) {
            const Card card = card_of(inputs.empty() ? ttnn::Tensor() : inputs[0]);
            return run(*std::visit([&](const auto& r) { return plan(r, card); }, request), inputs);
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const TileMapGemmRequest& request, const Card& card) { return remembered(request, card, make); }
    std::shared_ptr<const Plan> plan(const SumGemmRequest& request, const Card& card) { return remembered(request, card, make); }
    std::shared_ptr<const Plan> plan(const MultiGemmRequest& request, const Card& card) { return remembered(request, card, make); }
    std::shared_ptr<const Plan> plan(const MmMixRequest& request, const Card& card) { return remembered(request, card, make); }

    ttnn::Tensor tile_map_gemm(const std::vector<ttnn::Tensor>& xs, const Matrix& w, const GemmOptions& options, TileMap map, const std::vector<uint32_t>& order) {
        TileMapGemmRequest r{{}, {info_of(w.stored), w.turned}, map, order, options};
        for (const auto& x : xs) r.xs.push_back(info_of(x));
        std::vector<ttnn::Tensor> inputs = xs;
        inputs.push_back(w.stored);
        return run_all(r, inputs).at(0);
    }
    ttnn::Tensor sum_gemm(const std::vector<Summand>& products, const GemmOptions& options, bool direct) {
        SumGemmRequest r{{}, direct, options};
        std::vector<ttnn::Tensor> inputs;
        for (const auto& p : products) r.products.push_back({info_of(p.x), {info_of(p.w.stored), p.w.turned}, p.round, p.kb}), inputs.push_back(p.x);
        for (const auto& p : products) inputs.push_back(p.w.stored);
        return run_all(r, inputs).at(0);
    }
    std::vector<ttnn::Tensor> multi_gemm(const ttnn::Tensor& x, const std::vector<Matrix>& ws, const GemmOptions& options) {
        MultiGemmRequest r{info_of(x), {}, options};
        std::vector<ttnn::Tensor> inputs{x};
        for (const auto& w : ws) r.ws.push_back({info_of(w.stored), w.turned}), inputs.push_back(w.stored);
        return run_all(r, inputs);
    }
    std::vector<ttnn::Tensor> mm_mix(const ttnn::Tensor& x, const Matrix& w, const std::optional<ttnn::Tensor>& w1, uint32_t q, const Shape& sizes, const GemmOptions& options, bool flip, bool save_z, const std::optional<ttnn::Tensor>& addend) {
        const auto maybe = [](const std::optional<ttnn::Tensor>& t) { return t ? std::optional(info_of(*t)) : std::nullopt; };
        std::vector<ttnn::Tensor> inputs{x, w.stored};
        if (w1) inputs.push_back(*w1);
        if (addend) inputs.push_back(*addend);
        return run_all(MmMixRequest{info_of(x), {info_of(w.stored), w.turned}, maybe(w1), q, sizes, flip, save_z, maybe(addend), options}, inputs);
    }
}  // namespace p150a
