// Two small programs used by the LoKr backward and the LoRA up backward: mix (left mix) and contract (the product that reduces the long axis).
#include "p150a/program.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        using Defs = std::vector<std::pair<std::string, std::string>>;

        // ---- mix. Configuration: fidelity group-count P Q Kt w1-transpose X-bytes output-bytes.  Tensors: X, w1 (one fp32 tile), output
        struct Mix {
            uint32_t fidelity, groups, p, q, kt, flip, xb, ob, sw, units, cores;
        };
        Mix plan_mix(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Mix m{};
            m.fidelity = r.u(), m.groups = r.u(), m.p = r.u(), m.q = r.u(), m.kt = r.u(), m.flip = r.u(), m.xb = r.u(), m.ob = r.u();
            r.end();
            if (!m.groups || !m.kt || !m.p || !m.q || m.p > 16 || m.q > 16) fail("shapes do not match for the mix");
            const auto fits = [&] {
                return uint64_t(tt::tile_size(kron_format(m.fidelity))) * m.p * m.q + 4096 + 2ull * m.sw * (m.q * m.xb + m.p * m.ob) <= budget;
            };
            for (m.sw = 4; m.sw && (m.kt % m.sw || !fits()); --m.sw) {}
            if (!m.sw) fail("no plan fits in L1");
            m.units = m.groups * (m.kt / m.sw);
            m.cores = std::min(m.units, gx * gy);
            return m;
        }
        std::string text(const Mix& m, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << "mix device " << gx << "x" << gy << " cores " << m.cores << " units " << m.units << " " << m.p << "x" << m.q << " sw " << m.sw;
            return o.str();
        }
        std::string explain_mix(const Spec& s, uint32_t gx, uint32_t gy, uint32_t budget) { return text(plan_mix(s, gx, gy, budget), gx, gy); }

        ProgramDescriptor build_mix(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Mix m = plan_mix(spec, topo.gx, topo.gy, budget());
            plan_text = text(m, topo.gx, topo.gy);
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

        // ---- contract. Configuration: fidelity kind M N K K2 kb (0 = automatic) layout (-1 automatic, 0 per column, 1 whole) A-bytes B-bytes.  Tensors: A, B, output
        struct Contract {
            uint32_t fidelity, kind, m, n, k, k2, kb, ab, bb;
            bool whole;
            uint32_t rows, cols, cores, pck, bn, blocks, sh, sw, c, members, depth, l1, cr, rounds;
        };
        bool fit(Contract& c, uint32_t gx, uint32_t gy, uint32_t budget, uint32_t want_kb) {
            if (c.whole) {
                c.pck = ceil_div(c.k, gx * gy), c.cores = ceil_div(c.k, c.pck), c.bn = c.n, c.members = c.cores;
                c.cols = std::min(c.cores, gx), c.rows = ceil_div(c.cores, gx);
            } else {
                c.pck = ceil_div(c.k, gy), c.rows = ceil_div(c.k, c.pck), c.bn = ceil_div(c.n, gx), c.cols = ceil_div(c.n, c.bn);
                c.cores = c.rows * c.cols, c.members = c.rows;
            }
            const uint32_t tiles = c.m * c.bn;
            const uint32_t share = ceil_div(tiles, c.members);
            c.sh = c.sw = 1;
            for (const auto& [h, w] : {std::pair{2u, 2u}, {1u, 4u}, {4u, 1u}, {1u, 3u}, {3u, 1u}, {1u, 2u}, {2u, 1u}}) {
                if (c.m % h == 0 && c.bn % w == 0 && h * w > c.sh * c.sw) c.sh = h, c.sw = w;
            }
            for (const uint32_t split : {1u, 2u, 4u, 8u}) {
            c.cr = ceil_div(share, split), c.rounds = ceil_div(share, c.cr), c.c = c.cr * c.rounds;
            for (c.kb = want_kb ? want_kb : 4; c.kb; c.kb = want_kb ? 0 : c.kb / 2) {
                if (!want_kb && c.kb > 1 && (c.kb > c.pck || ceil_div(c.pck, c.kb) * c.kb > c.pck + c.pck / 8)) continue;
                for (c.depth = 2; c.depth; --c.depth) {
                    const uint64_t bytes = 4096ull * (tiles + c.members * c.cr + 2) + uint64_t(c.depth) * c.kb * (c.m * c.ab + c.bn * c.bb) + (c.kind ? 0 : uint64_t(c.kb) * c.m * c.ab);
                    if (bytes <= budget) {
                        c.blocks = ceil_div(c.pck, c.kb), c.l1 = bytes;
                        return true;
                    }
                }
            }
            }
            return false;
        }
        Contract plan_contract(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Contract c{};
            c.fidelity = r.u(), c.kind = r.u(), c.m = r.u(), c.n = r.u(), c.k = r.u(), c.k2 = r.u();
            const uint32_t kb = r.u();
            const int64_t layout = r.next();
            c.ab = r.u(), c.bb = r.u();
            r.end();
            if (!c.m || !c.n || !c.k || !c.k2 || c.kind > 1) fail("shapes do not match for the contraction");
            Contract best{};
            uint64_t cost = UINT64_MAX;
            for (const bool whole : {true, false}) {
                if (layout >= 0 && whole != (layout == 1)) continue;
                Contract t = c;
                t.whole = whole;
                if (!fit(t, gx, gy, budget, kb)) continue;
                // tile products + transposes + (per column) the share one core reads and hands out + gathering and adding
                const uint64_t v = uint64_t(t.pck) * (t.m * t.bn + (t.kind ? 0 : t.m) + (whole ? 0 : 2 * t.m)) + 2ull * t.members * t.c;
                if (v < cost) cost = v, best = t;
            }
            if (cost == UINT64_MAX) fail("no plan fits in L1");
            return best;
        }
        std::string text(const Contract& c, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << "contract " << (c.whole ? "whole" : "column") << " device " << gx << "x" << gy << " cores " << c.cores << " (" << c.cols << "x" << c.rows << ") k/core " << c.pck
              << " out " << c.m << "x" << c.bn << " kb " << c.kb << " sub " << c.sh << "x" << c.sw << " reduce " << c.members << "x" << c.cr << "x" << c.rounds << " cb " << c.l1;
            return o.str();
        }
        std::string explain_contract(const Spec& s, uint32_t gx, uint32_t gy, uint32_t budget) { return text(plan_contract(s, gx, gy, budget), gx, gy); }

        ProgramDescriptor build_contract(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Contract c = plan_contract(spec, topo.gx, topo.gy, budget());
            plan_text = text(c, topo.gx, topo.gy);
            // The configuration does not name the format of the output
            check_tensors(t, {{stored_as(c.ab), uint64_t(c.k) * c.m}, {stored_as(c.bb), uint64_t(c.k) * c.n}, {format_of(t.at(2)), uint64_t(c.m) * c.n}});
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
        const bool registered = add_op("mix", build_mix, explain_mix) && add_op("contract", build_contract, explain_contract);
    }  // namespace
}  // namespace p150a
