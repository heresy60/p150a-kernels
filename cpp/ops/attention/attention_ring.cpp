// attention_ring_bwd: (dq, dk, dv) of softmax(q k^T scale) v in one program, for scores so large that a plain product loses them. Rings of cores hold the keys, packets of query rows move around.
#include "p150a/program.hpp"

#include <set>
#include <sstream>

#include "kernels/attention_ring.hpp"

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        // Configuration: fidelity, K/V heads, Q heads per K/V head, tokens, width in tiles, packet rounds, whether every product takes both halves, whether there is a mask, scale (bits of the
        // float), whether to check that both laps see the same scores, laps (2, or 1 with lse and output of the forward), whether the gradients come out in
        // fp32 instead of bf16, whether the heads of a token stand side by side in the tensors (ring::Plan::joined), cores per ring, rings, then x y of every core, ring by ring in the order in which the packets move.
        struct Setup {
            uint32_t fidelity, heads, share, length, width, rounds, both, masked, scale, check, laps, full, joined, cores, rings, tiles, rows, keys, l1 = 0;
            std::vector<std::pair<uint32_t, uint32_t>> place;
        };
        struct Buffer {
            uint32_t index, tiles;
            tt::DataFormat format;
        };
        std::vector<Buffer> buffers(const Setup& u) {
            const auto fp = tt::DataFormat::Float32, bf = tt::DataFormat::Float16_b;
            const auto result = u.full ? fp : bf;
            const uint32_t packet = 2 * u.rows * u.width, column = u.keys * u.width, table = u.rows * u.keys;
            if (u.laps == 1) {
                const uint32_t wide = 2 * u.rows * (u.width + ring::EXTRA), keys = u.keys * (u.width + ring::EXTRA);
                return {{ring::Q_HI, wide, bf}, {ring::G_HI, wide, bf}, {ring::Q_HI_T, packet, bf}, {ring::G_HI_T, packet, bf}, {ring::DQ, packet, fp}, {ring::LSE, u.rows, fp},
                        {ring::FORWARD, u.rows * u.width, bf}, {ring::K_HI, keys, bf}, {ring::V_HI, keys, bf}, {ring::OUT, 2 * u.width, result}, {ring::P, table, fp}, {ring::D, table, fp},
                        {ring::DK_T, column, fp}, {ring::DV_T, column, fp}, {ring::KV_IN, 2 * u.width, bf}};
            }
            std::vector<Buffer> out = {
                {ring::Q, packet, fp}, {ring::Q_HI, packet, bf}, {ring::Q_LO, packet, fp}, {ring::G_HI, packet, bf}, {ring::Q_HI_T, packet, bf}, {ring::G_HI_T, packet, bf},
                {ring::STATS, 2 * u.rows, fp}, {ring::DQ, packet, fp}, {ring::LOCAL, u.rows, fp}, {ring::K_HI, column, bf}, {ring::K_LO, column, fp}, {ring::V_HI, column, bf},
                {ring::OUT, 2 * u.width, result}, {ring::P, 2 * table, bf}, {ring::D, table, fp}, {ring::DK_T, column, fp}, {ring::DV_T, column, fp},
                {ring::MASK, u.keys, bf}, {ring::G_IN, u.rows * u.width, fp}, {ring::KV_IN, 2 * u.width, fp}
            };
            if (u.both) out.insert(out.end(), {{ring::G_LO, packet, bf}, {ring::Q_LO_T, packet, bf}, {ring::G_LO_T, packet, bf}, {ring::V_LO, column, bf}});
            if (u.check) out.push_back({ring::CHECK, 2, fp});
            return out;
        }
        constexpr uint32_t kToken = 64, kTokens = 4;  // bytes and pages of a token buffer
        const uint32_t tokens[] = {ring::FENCE, ring::ARRIVED, ring::LATE, ring::READY, ring::SUMMED, ring::RELEASED};

        Setup plan(const Spec& spec, uint32_t gx, uint32_t gy, uint32_t budget) {
            Reader r{spec};
            Setup u{};
            for (uint32_t* v : {&u.fidelity, &u.heads, &u.share, &u.length, &u.width, &u.rounds, &u.both, &u.masked, &u.scale, &u.check, &u.laps, &u.full, &u.joined, &u.cores, &u.rings}) *v = r.u();
            if (!u.heads || !u.share || !u.length || !u.width || !u.rounds) fail("empty shape");
            if (u.both > 1 || u.masked > 1 || u.check > 1 || u.full > 1 || u.joined > 1) fail("a switch has to be 0 or 1");
            if (u.laps < 1 || u.laps > 2 || (u.laps == 1 && (u.both || u.check))) fail("one lap has no halves and nothing to check");
            if (uint64_t(u.heads) * u.share > 1u << 16 || u.length > 1u << 20 || u.width > 256 || u.rounds > 1u << 15 || u.cores > 1u << 10 || u.rings > 1u << 10) fail("shape out of range");
            u.tiles = ceil_div(u.length, 32);
            if (u.cores < 2 || !u.rings) fail("a ring needs at least 2 cores");
            if (uint64_t(u.cores) * u.rounds > u.tiles) fail("more packets than rows of tiles");
            std::set<std::pair<uint32_t, uint32_t>> seen;
            for (uint32_t i = 0; i < u.cores * u.rings; ++i) {
                const uint32_t x = r.u(), y = r.u();
                if (x >= gx || y >= gy) fail("a core of the ring is outside the grid");
                if (!seen.insert({x, y}).second) fail("a core is in two places of the rings");
                u.place.emplace_back(x, y);
            }
            r.end();
            u.rows = ceil_div(u.tiles, u.cores * u.rounds), u.keys = ceil_div(u.tiles, u.cores);
            uint64_t bytes = sizeof(tokens) / sizeof(tokens[0]) * kToken * kTokens;
            for (const auto& b : buffers(u)) bytes += uint64_t(b.tiles) * tt::tile_size(b.format);
            if (bytes > budget) fail("no room in L1: " + std::to_string(bytes) + " of " + std::to_string(budget) + " bytes");
            u.l1 = bytes;
            return u;
        }
        std::string text(const Setup& u, uint32_t gx, uint32_t gy) {
            std::ostringstream o;
            o << "attention_ring_bwd device " << gx << "x" << gy << " rings " << u.rings << " of " << u.cores << " keys " << u.keys << " rows " << u.rows << " x " << u.cores * u.rounds
              << " packets heads " << u.heads << "x" << u.share << (u.laps == 1 ? " one lap" : u.both ? " all products in halves" : " scores in halves") << (u.full ? " fp32 out" : "") << " cb " << u.l1;
            return o.str();
        }
        std::string explain(const Spec& s, uint32_t gx, uint32_t gy, uint32_t b) { return text(plan(s, gx, gy, b), gx, gy); }

        // Tensors: g q k v (fp32, with one lap bf16), with one lap the output (bf16) and lse (fp32, [heads, tokens]) of the forward, the mask (bf16, one row, only if there is one), then dq dk dv (bf16 or fp32)
        ProgramDescriptor build(const Spec& spec, const std::vector<ttnn::Tensor>& t, std::string& plan_text) {
            const Topology topo(t.at(0));
            const Setup u = plan(spec, topo.gx, topo.gy, budget());
            plan_text = text(u, topo.gx, topo.gy);
            const uint32_t mask = u.laps == 1 ? 6 : 4, out = mask + u.masked;
            if (t.size() != out + 3) fail("wrong number of tensors");
            for (uint32_t i = 0; i < t.size(); ++i) {
                const bool lse = u.laps == 1 && i == 5;
                if (format_of(t[i]) != ((u.laps == 2 && i < 4) || lse || (u.full && i >= out) ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b)) fail("tensor " + std::to_string(i) + " has the wrong format");
                // A wrong size would read or write past the tensor: q, g, dq have the pages of all Q heads, k, v, dk, dv those of the K/V heads, the mask one row
                const uint64_t heads = uint64_t(u.heads) * (i == 2 || i == 3 || i > out ? 1 : u.share);
                const uint64_t pages = u.masked && i == mask ? u.tiles : lse ? ceil_div(uint32_t(heads), 32) * uint64_t(u.tiles) : heads * u.tiles * u.width;
                const auto* b = t[i].buffer();
                if (b->num_pages() != pages) fail("tensor " + std::to_string(i) + " has " + std::to_string(b->num_pages()) + " tiles, expected " + std::to_string(pages));
                if (b->buffer_type() != BufferType::DRAM || b->buffer_layout() != TensorMemoryLayout::INTERLEAVED) fail("tensors have to be interleaved in DRAM");
            }
            ProgramDescriptor desc;
            // The two networks of the card run in opposite directions, one to the right and down, the other to the left and up. A packet on the wrong one goes around the whole card, and all of them
            // share those links. So the reader, which sends the packets, uses the network that runs towards the next core, and the writer the other one: [0] to the right or down, [1] to the left or up.
            std::vector<CoreRange> cores, side[2];
            KernelDescriptor::RuntimeArgs own, own_side[2];
            const ring::Split heads{u.heads, u.rings};
            for (uint32_t i = 0; i < u.place.size(); ++i) {
                const uint32_t g = i / u.cores, k = i % u.cores;
                const auto at = [&](uint32_t place) {
                    const auto [x, y] = u.place[g * u.cores + place % u.cores];
                    const auto p = topo.physical(x, y);
                    return p.first << 16 | p.second;
                };
                const CoreCoord c(u.place[i].first, u.place[i].second);
                const uint32_t next = at(k + 1), here = at(k);
                const bool back = int(next >> 16) - int(here >> 16) + int(next & 0xffff) - int(here & 0xffff) < 0;
                const Args mine = {k, next, at(k + u.cores - 1), heads.start(g), heads.count(g)};
                cores.emplace_back(c, c);
                own.push_back({c, mine});
                side[back].emplace_back(c, c);
                own_side[back].push_back({c, mine});
            }
            const auto all = CoreRangeSet(cores).merge_ranges();
            for (const auto& b : buffers(u)) {
                add_cb(desc, all, b.index, b.tiles, b.format);
                if (b.index == ring::Q) {  // a second view of the same memory, for the copy that needs every digit
                    auto view = desc.cbs.back().format_descriptors.front();
                    view.buffer_index = ring::Q_IN;
                    desc.cbs.back().format_descriptors.push_back(view);
                }
            }
            for (const uint32_t token : tokens) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = kToken * kTokens,
                    .core_ranges = all,
                    .format_descriptors = {CBFormatDescriptor{.buffer_index = static_cast<uint8_t>(token), .data_format = tt::DataFormat::Float16_b, .page_size = kToken}}
                });
            }
            for (const uint32_t id : {ring::EARLY_SEM, ring::LATE_SEM, ring::CREDIT_SEM}) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all, .initial_value = 0});
            }
            const auto address = [&](uint32_t i) { return static_cast<uint32_t>(t.at(i).buffer()->address()); };
            const Args common = {address(0), address(1), address(2), address(3), address(out), address(out + 1), address(out + 2), u.masked ? address(mask) : 0,
                                 u.laps == 1 ? address(4) : 0, u.laps == 1 ? address(5) : 0,
                                 u.length, u.width, u.cores, u.rounds, u.share, u.rows, u.keys, u.both, u.masked, u.joined ? u.heads : 0};
            std::vector<std::pair<std::string, std::string>> defines;
            if (u.check) defines.emplace_back("CHECK_LAPS", "1");
            if (u.laps == 1) defines.emplace_back("ONE_LAP", "1");
            for (uint32_t back = 0; back < 2; ++back) {
                if (side[back].empty()) continue;
                auto reader = data_kernel("attention_ring_reader.cpp", 1, side[back], own_side[back], common, t[0], defines);
                auto writer = data_kernel("attention_ring_writer.cpp", 0, side[back], own_side[back], common, t[0], defines);
                if (back) {
                    std::swap(std::get<DataMovementConfigDescriptor>(reader.config).noc, std::get<DataMovementConfigDescriptor>(writer.config).noc);
                }
                desc.kernels.push_back(reader);
                desc.kernels.push_back(writer);
            }
            defines.emplace_back("SCALE_BITS", std::to_string(u.scale) + "u");
            std::vector<uint32_t> whole = {ring::DQ, ring::LOCAL, ring::DK_T, ring::DV_T};  // copied in full fp32
            if (u.laps == 2) whole.insert(whole.end(), {ring::Q_IN, ring::STATS, ring::G_IN, ring::KV_IN});
            auto k = compute_kernel("attention_ring_compute.cpp", all, u.fidelity, common, whole, defines);
            k.runtime_args = own;
            desc.kernels.push_back(k);
            return desc;
        }
        const bool registered = add_op("attention_ring_bwd", build, explain);
    }  // namespace
}  // namespace p150a
