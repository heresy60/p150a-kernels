// Two small programs used by the LoKr backward and the LoRA up backward: mix (left mix) and contract (the product that reduces the long axis).
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        using Defs = std::vector<std::pair<std::string, std::string>>;

        // ---- mix
        struct Mix {
            uint32_t fidelity, groups, p, q, kt, flip, xb, ob, sw, units, cores;
        };
        // m has the sizes and the formats
        Mix lay_out(Mix m, const Card& card) {
            const auto fits = [&] {
                return uint64_t(tt::tile_size(kron_format(m.fidelity))) * m.p * m.q + 4096 + 2ull * m.sw * (m.q * m.xb + m.p * m.ob) <= card.budget;
            };
            for (m.sw = 4; m.sw && (m.kt % m.sw || !fits()); --m.sw) {}
            if (!m.sw) unsupported("mix: no layout fits in L1");
            m.units = m.groups * (m.kt / m.sw);
            m.cores = std::min<uint64_t>(m.units, uint64_t{card.columns} * card.rows);
            return m;
        }
        std::string text(const Mix& m, const Card& card) {
            std::ostringstream o;
            o << "mix" << device_text(card) << m.cores << " units " << m.units << " " << m.p << "x" << m.q << " sw " << m.sw;
            return o.str();
        }

        // Tensors: X, w1 (one fp32 tile), output
        ProgramDescriptor build(const Mix& m, const std::vector<ttnn::Tensor>& t) {
            const Topology topo(t.at(0));
            const uint64_t columns = uint64_t(m.groups) * m.kt;
            check_tensors(t, {{stored_as(m.xb), columns * m.q}, {tt::DataFormat::Float32, 1}, {stored_as(m.ob), columns * m.p}});
            ProgramDescriptor desc;
            std::vector<CoreRange> cores;
            KernelDescriptor::RuntimeArgs dm, cp;
            for (uint32_t i = 0, u = 0; i < m.cores; ++i) {
                const uint32_t n = m.units / m.cores + (i < m.units % m.cores ? 1 : 0);
                const CoreCoord c(i % topo.gx, i / topo.gx);
                cores.emplace_back(c, c), dm.push_back({c, Args{u, u + n}}), cp.push_back({c, Args{n}}), u += n;
            }
            const auto all = CoreRangeSet(cores).merge_ranges();
            add_cb(desc, all, 0, 2 * m.q * m.sw, format_of(t.at(0)));
            add_cb(desc, all, 1, m.p * m.q, kron_format(m.fidelity));
            add_cb(desc, all, 2, 1, tt::DataFormat::Float32);
            add_cb(desc, all, 16, 2 * m.p * m.sw, format_of(t.at(2)));
            const Args common = {t[0].buffer()->address(), t[1].buffer()->address(), t[2].buffer()->address(), m.p, m.q, m.kt, m.sw, m.flip};
            desc.kernels.push_back(data_kernel("mix_dm.cpp", 1, cores, dm, common, t[0], {{"READER", "1"}}));
            desc.kernels.push_back(data_kernel("mix_dm.cpp", 0, cores, dm, common, t[0]));
            auto k = compute_kernel("mix_compute.cpp", all, m.fidelity, {m.p, m.q, m.sw}, {});
            k.runtime_args = cp;
            desc.kernels.push_back(k);
            return desc;
        }

        Plan make(const MixRequest& r, const Card& card) {
            const Shape &x = r.x.shape, &w1 = r.w1.shape;
            if (x.size() < 2) bad_call("mix: x needs two dimensions, not " + shape_text(x));
            if (r.w1.format != Format::fp32 || w1.size() != 2 || !elements(w1) || std::max(w1[0], w1[1]) > 16) unsupported("mix: w1 has to be an fp32 matrix with sides up to 16, not " + shape_text(w1));
            const uint32_t p = w1[r.flip ? 1 : 0], q = w1[r.flip ? 0 : 1];
            if (!whole_tiles(x) || !elements(x)) unsupported("mix: the last two dimensions of x have to be multiples of 32, not " + shape_text(x));
            if (r.slices > SliceLayout::stacked) bad_call("mix: unknown layout of the slices");
            const bool stacked = r.slices == SliceLayout::stacked;
            if (stacked ? x.end()[-2] != q * 32 : x.back() % (q * 32) != 0) unsupported("mix: x has to be " + std::string(stacked ? "[G, Q * 32, S]" : "[.., T, Q * S]") + " with S a multiple of 32 and Q " + std::to_string(q) + ", not " + shape_text(x));
            check_fidelity(Tested::lokr, r.fidelity);
            const uint32_t s = stacked ? x.back() : x.back() / q, tiles = tile_total(elements(x) / 1024);
            Mix m{};
            m.fidelity = uint32_t(r.fidelity), m.p = p, m.q = q, m.kt = s / 32, m.flip = r.flip, m.xb = tile_bytes(r.x), m.ob = tile_bytes_out(r.out);
            m.groups = tiles / q / m.kt;
            m = lay_out(m, card);
            const Shape sizes = r.sizes.value_or(Shape{m.groups, p * 32, s});
            const uint64_t made = uint64_t{m.groups} * p * m.kt;
            if (!whole_tiles(sizes) || elements(sizes) / 1024 != made) bad_call("mix: the output has " + std::to_string(made) + " tiles, which is not " + shape_text(sizes));
            return planned(card, "mix", {m.fidelity, m.groups, m.p, m.q, m.kt, m.flip, m.xb, m.ob}, text(m, card), {r.x, r.w1}, {{sizes, r.out}}, [m](const std::vector<ttnn::Tensor>& t) { return build(m, t); });
        }

        // ---- contract. kind 0: token_gram, m x n tiles with k rows of tiles. kind 1: slice_gram, m = P, n = Q, k rows of tiles of which k2 (R) belong together
        struct Contract {
            uint32_t fidelity, kind, m, n, k, k2, kb, ab, bb, ob;
            bool whole;
            uint32_t rows, cols, cores, pck, bn, blocks, sh, sw, c, members, depth, l1, cr, rounds;  // whole: every core makes the whole output
        };
        bool fit(Contract& c, const Card& card, uint32_t want_kb) {
            const uint32_t gx = card.columns, gy = card.rows;
            if (c.whole) {
                c.pck = ceil_div(c.k, gx * gy), c.cores = ceil_div(c.k, c.pck), c.bn = c.n, c.members = c.cores;
                c.cols = std::min(c.cores, gx), c.rows = ceil_div(c.cores, gx);
            } else {
                c.pck = ceil_div(c.k, gy), c.rows = ceil_div(c.k, c.pck), c.bn = ceil_div(c.n, gx), c.cols = ceil_div(c.n, c.bn);
                c.cores = c.rows * c.cols, c.members = c.rows;
            }
            const uint64_t tiles = uint64_t{c.m} * c.bn;
            if (tiles > card.budget / 4096) return false;
            const uint32_t share = ceil_div(tiles, uint64_t{c.members});
            std::tie(c.sh, c.sw) = subblock(c.m, c.bn);
            for (const uint32_t split : {1u, 2u, 4u, 8u}) {
            c.cr = ceil_div(share, split), c.rounds = ceil_div(share, c.cr), c.c = c.cr * c.rounds;
            for (c.kb = want_kb ? want_kb : 4; c.kb; c.kb = want_kb ? 0 : c.kb / 2) {
                if (!want_kb && c.kb > 1 && (c.kb > c.pck || ceil_div(c.pck, c.kb) * c.kb > c.pck + c.pck / 8)) continue;
                for (c.depth = 2; c.depth; --c.depth) {
                    const uint64_t a = uint64_t{c.m} * c.ab, b = uint64_t{c.bn} * c.bb, bytes = plus(4096 * (tiles + uint64_t{c.members} * c.cr + 2), times(c.kb, c.depth * (a + b) + (c.kind ? 0 : a)));
                    if (bytes <= card.budget) {
                        c.blocks = ceil_div(c.pck, c.kb), c.l1 = bytes;
                        return true;
                    }
                }
            }
            }
            return false;
        }
        // c has the sizes and the formats
        Contract lay_out(const Contract& c, const Card& card, const GramOptions& options) {
            Contract best{};
            uint64_t cost = UINT64_MAX;
            for (const bool whole : {true, false}) {
                if (whole != options.whole.value_or(whole)) continue;
                Contract t = c;
                t.whole = whole;
                if (!fit(t, card, options.kb)) continue;
                // tile products + transposes + (per column) the share one core reads and hands out + gathering and adding
                const uint64_t v = uint64_t(t.pck) * (t.m * t.bn + (t.kind ? 0 : t.m) + (whole ? 0 : 2 * t.m)) + 2ull * t.members * t.c;
                if (v < cost) cost = v, best = t;
            }
            if (cost == UINT64_MAX) unsupported("contract: no layout fits in L1");
            return best;
        }
        std::string text(const Contract& c, const Card& card) {
            std::ostringstream o;
            o << "contract " << (c.whole ? "whole" : "column") << device_text(card) << c.cores << " (" << c.cols << "x" << c.rows << ") k/core " << c.pck
              << " out " << c.m << "x" << c.bn << " kb " << c.kb << " sub " << c.sh << "x" << c.sw << " reduce " << c.members << "x" << c.cr << "x" << c.rounds << " cb " << c.l1;
            return o.str();
        }

        // Tensors: A, B, output
        ProgramDescriptor build(const Contract& c, const std::vector<ttnn::Tensor>& t) {
            const Topology topo(t.at(0));
            check_tensors(t, {{stored_as(c.ab), uint64_t(c.k) * c.m}, {stored_as(c.bb), uint64_t(c.k) * c.n}, {stored_as(c.ob), uint64_t(c.m) * c.n}});
            ProgramDescriptor desc;
            const auto xy = [&](uint32_t x, uint32_t y) {
                const auto p = topo.physical(x, y);
                return p.first << 16 | p.second;
            };
            Args common = {t[0].buffer()->address(), t[1].buffer()->address(), t[2].buffer()->address(), c.m, c.n, c.kind, c.k2, c.kb, c.blocks, c.bn, c.c, c.members, c.cr, c.rounds};
            std::vector<CoreRange> cores, side[2];
            KernelDescriptor::RuntimeArgs sa[2], ba, cp;
            const auto add = [&](uint32_t x, uint32_t y, uint32_t k0, uint32_t n0, uint32_t me, bool send, const Args& rect, uint32_t from) {
                const CoreCoord at(x, y);
                Args a = {k0, std::min(k0 + c.pck, c.k), n0, me};
                a.insert(a.end(), rect.begin(), rect.end());
                a.insert(a.end(), {from >> 16, from & 0xffff});
                if (!c.whole) for (uint32_t i = 0; i < c.rows; ++i) a.push_back(xy(x, i));
                sa[send].push_back({at, a}), side[send].emplace_back(at, at), ba.push_back({at, a}), cores.emplace_back(at, at);
                cp.push_back({at, Args{me * c.c < c.m * c.bn ? std::min(c.rounds, ceil_div(c.m * c.bn - me * c.c, c.cr)) : 0u}});
            };
            if (c.whole) {
                for (uint32_t i = 0; i < c.cores; ++i) {
                    const uint32_t x = i % topo.gx, y = i / topo.gx;
                    common.push_back(xy(x, y));
                    add(x, y, i * c.pck, 0, i, true, Args(5, 0), 0);
                }
            } else {
                for (auto [x0, x1] : topo.panels) {
                    if (x0 >= c.cols) continue;
                    x1 = std::min(x1, c.cols - 1);
                    for (uint32_t x = x0; x <= x1; ++x) {
                        for (uint32_t y = 0; y < c.rows; ++y) {
                            Args rect(5, 0);
                            if (x1 > x0) {
                                const auto a = topo.physical(x1 - 1, y), b = topo.physical(x0, y);
                                rect = {a.first, a.second, b.first, b.second, x1 - x0};
                            }
                            add(x, y, y * c.pck, x * c.bn, y, x == x1, rect, xy(x1, y));
                        }
                    }
                }
            }
            const auto all = CoreRangeSet(cores).merge_ranges();
            const auto fa = format_of(t.at(0));
            add_cb(desc, all, 0, c.depth * c.m * c.kb, fa);
            add_cb(desc, all, 1, c.depth * c.bn * c.kb, format_of(t.at(1)));
            if (!c.kind) add_cb(desc, all, 2, c.m * c.kb, fa);
            add_cb(desc, all, 24, c.m * c.bn, tt::DataFormat::Float32);
            add_cb(desc, all, 25, c.members * c.cr, tt::DataFormat::Float32);
            add_cb(desc, all, 16, 2, format_of(t.at(2)));
            for (uint32_t id = 0; id < 4; ++id) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all, .initial_value = 0});
            }
            const Defs whole = c.whole ? Defs{{"WHOLE", "1"}} : Defs{};
            for (const int send : {0, 1}) {
                if (sa[send].empty()) continue;
                Defs d = whole;
                d.emplace_back("A_SIDE", "1");
                if (send) d.emplace_back("SENDER", "1");
                desc.kernels.push_back(data_kernel("contract_dm.cpp", 0, side[send], sa[send], common, t[0], d));
            }
            desc.kernels.push_back(data_kernel("contract_dm.cpp", 1, cores, ba, common, t[0], whole));
            auto k = compute_kernel("contract_compute.cpp", all, c.fidelity, {c.m, c.bn, c.kb, c.blocks, c.sh, c.sw, c.kind ? 0u : 1u, c.kind, c.cr, c.members}, {25});
            k.runtime_args = cp;
            desc.kernels.push_back(k);
            return desc;
        }

        Plan finish(Contract c, const Card& card, const GramOptions& options, const TensorInfo& a, const TensorInfo& b, const TensorInfo& out) {
            check_fidelity(Tested::lokr, options.fidelity);
            c.fidelity = uint32_t(options.fidelity), c.ab = tile_bytes(a), c.bb = tile_bytes(b), c.ob = tile_bytes_out(out.format);
            c = lay_out(c, card, options);
            return planned(card, "contract", {c.fidelity, c.kind, c.m, c.n, c.k, c.k2, options.kb, number(options.whole), c.ab, c.bb, c.ob}, text(c, card), {a, b}, {out}, [c](const std::vector<ttnn::Tensor>& t) { return build(c, t); });
        }
        Plan make(const TokenGramRequest& r, const Card& card) {
            const Shape &a = r.a.shape, &b = r.b.shape;
            const uint64_t rows = r.m ? elements(a) / 32 / r.m : 0;
            if (!r.m || !r.n || r.m % 32 || r.n % 32 || !whole_tiles(a) || !whole_tiles(b) || a.back() % r.m || b.back() % r.n || !rows || elements(b) / 32 / r.n != rows) {
                bad_call("token_gram: as many rows of " + std::to_string(r.m) + " as of " + std::to_string(r.n) + ", all multiples of 32, not " + shape_text(a) + " and " + shape_text(b));
            }
            Contract c{};
            c.m = r.m / 32, c.n = r.n / 32, c.k = tile_total(rows), c.k2 = 1;
            return finish(c, card, r.options, r.a, r.b, {{r.m, r.n}, r.out});
        }
        Plan make(const SliceGramRequest& r, const Card& card) {
            const Shape &g = r.g.shape, &z = r.z.shape;
            if (!r.p || !r.q || !r.r) unsupported("slice_gram: P, Q or R is 0");
            if (std::max(r.p, r.q) > UINT32_MAX / 32) unsupported("slice_gram: the output is too large");
            const uint64_t slice = 32ull * r.r, groups = elements(g) / slice / r.p;  // elements of one slice, and how often there are P of them
            if (r.r % 32 || !whole_tiles(g) || !whole_tiles(z) || g.back() % r.r || z.back() % r.r || !groups || elements(g) % times(slice, r.p) || elements(z) % times(slice, r.q) || elements(z) / slice / r.q != groups) {
                bad_call("slice_gram: g " + shape_text(g) + " and z " + shape_text(z) + " do not have the slices of P " + std::to_string(r.p) + ", Q " + std::to_string(r.q) + " and R " + std::to_string(r.r));
            }
            Contract c{};
            c.kind = 1, c.m = r.p, c.n = r.q, c.k2 = r.r / 32, c.k = tile_total(times(groups, c.k2));
            return finish(c, card, r.options, r.g, r.z, {{r.p * 32, r.q * 32}, Format::fp32});
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const MixRequest& request, const Card& card) { return remembered(request, card, make); }
    std::shared_ptr<const Plan> plan(const TokenGramRequest& request, const Card& card) { return remembered(request, card, make); }
    std::shared_ptr<const Plan> plan(const SliceGramRequest& request, const Card& card) { return remembered(request, card, make); }

    ttnn::Tensor mix(const ttnn::Tensor& x, const ttnn::Tensor& w1, Fidelity fidelity, SliceLayout slices, bool flip, const std::optional<Shape>& sizes, Format out) {
        return run(*plan(MixRequest{info_of(x), info_of(w1), flip, slices, sizes, out, fidelity}, card_of(x)), {x, w1}).at(0);
    }
    ttnn::Tensor token_gram(const ttnn::Tensor& a, const ttnn::Tensor& b, uint32_t m, uint32_t n, const GramOptions& options, Format out) {
        return run(*plan(TokenGramRequest{info_of(a), info_of(b), m, n, out, options}, card_of(a)), {a, b}).at(0);
    }
    ttnn::Tensor slice_gram(const ttnn::Tensor& g, const ttnn::Tensor& z, uint32_t p, uint32_t q, uint32_t r, const GramOptions& options) {
        return run(*plan(SliceGramRequest{info_of(g), info_of(z), p, q, r, options}, card_of(g)), {g, z}).at(0);
    }
}  // namespace p150a
