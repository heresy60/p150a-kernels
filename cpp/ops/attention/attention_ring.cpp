// attention_ring_bwd: (dq, dk, dv) of softmax(q k^T scale) v in one program, for scores so large that a plain product loses them. Rings of cores hold the keys, packets of query rows move around.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <bit>
#include <cmath>
#include <set>
#include <sstream>

#include "kernels/attention_ring.hpp"
#include "rings.hpp"

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        struct Setup {
            uint32_t fidelity, heads, share, length, width;  // K/V heads, Q heads per K/V head, tokens, width in tiles
            bool both, masked, check;                        // every product takes both halves, there is a mask, compares the scores of the two laps
            float scale;
            uint32_t laps;                                   // 2, or 1 with lse and output of the forward
            bool full, joined;                               // the gradients come out in fp32 instead of bf16, the heads of a token stand side by side (ring::Plan::joined)
            uint32_t tiles, cores, rounds, rows, keys;       // tiles: rows of tiles. Cores per ring, and the rows and keys of the busiest one
            uint64_t l1;
            std::vector<Ring> rings;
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

        // Rings of this many cores. False if their buffers do not fit into L1
        bool fit(Setup& u, const Card& card, uint32_t cores, uint32_t rounds) {
            u.cores = cores, u.rounds = rounds;
            u.rows = ceil_div(u.tiles, cores * rounds), u.keys = ceil_div(u.tiles, cores);
            u.l1 = sizeof(tokens) / sizeof(tokens[0]) * kToken * kTokens;
            for (const auto& b : buffers(u)) u.l1 += uint64_t(b.tiles) * tt::tile_size(b.format);
            return u.l1 <= card.budget;
        }
        void lay_out(Setup& u, const Card& card, const RingLayout& given) {
            if (given.rings.empty()) {
                if (u.length <= 64) unsupported(std::to_string(u.length) + " tokens: a ring has at least 3 cores with a tile row of keys each, so it needs 65 tokens or more");
                for (const auto& p : ring_plans(u.tiles, u.heads, u.share, u.laps == 1, card.columns, card.rows)) {
                    if (!fit(u, card, p.cores, p.rounds)) continue;
                    u.rings = rings_of(p.cores, card.columns, card.rows);
                    return;
                }
                unsupported("no ring for " + std::to_string(u.length) + " tokens fits in L1");
            }
            std::set<Core> seen;
            for (const auto& ring : given.rings) {
                if (ring.size() != given.rings[0].size()) bad_call("the rings have to be equally long");
                for (const auto& c : ring) {
                    if (!seen.insert(c).second) bad_call("a core of the rings is in two places");
                    if (c.x >= card.columns || c.y >= card.rows) unsupported("a core of the rings is outside the grid");
                }
            }
            const uint64_t cores = given.rings[0].size();
            if (cores < 2 || !given.rounds) bad_call("a ring needs at least 2 cores and 1 round");
            if (cores * given.rounds > u.tiles) unsupported("more packets than rows of tiles");
            if (!fit(u, card, cores, given.rounds)) unsupported("no room in L1 for these rings: " + std::to_string(u.l1) + " of " + std::to_string(card.budget) + " bytes");
            u.rings = given.rings;
        }
        std::string text(const Setup& u, const Card& card) {
            std::ostringstream o;
            o << "attention_ring_bwd device " << card.columns << "x" << card.rows << " rings " << u.rings.size() << " of " << u.cores << " keys " << u.keys << " rows " << u.rows << " x " << u.cores * u.rounds
              << " packets heads " << u.heads << "x" << u.share << (u.laps == 1 ? " one lap" : u.both ? " all products in halves" : " scores in halves") << (u.full ? " fp32 out" : "") << " cb " << u.l1;
            return o.str();
        }

        // Tensors: g q k v (fp32, with one lap bf16), with one lap the output (bf16) and lse (fp32, [heads, tokens]) of the forward, the mask (bf16, one row, only if there is one), then dq dk dv (bf16 or fp32)
        ProgramDescriptor build(const Setup& u, const std::vector<ttnn::Tensor>& t) {
            const Topology topo(t.at(0));
            const uint32_t mask = u.laps == 1 ? 6 : 4, out = mask + u.masked;
            // q, g, dq have the pages of all Q heads, k, v, dk, dv those of the K/V heads, the mask one row
            const auto in = u.laps == 1 ? tt::DataFormat::Float16_b : tt::DataFormat::Float32, result = u.full ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
            const uint64_t keys = uint64_t{u.heads} * u.tiles * u.width, queries = keys * u.share;
            std::vector<Expected> expected = {{in, queries}, {in, queries}, {in, keys}, {in, keys}};
            if (u.laps == 1) expected.insert(expected.end(), {{in, queries}, {tt::DataFormat::Float32, uint64_t{ceil_div(u.heads * u.share, 32u)} * u.tiles}});
            if (u.masked) expected.push_back({tt::DataFormat::Float16_b, u.tiles});
            expected.insert(expected.end(), {{result, queries}, {result, keys}, {result, keys}});
            check_tensors(t, expected);
            ProgramDescriptor desc;
            // The two networks of the card run in opposite directions, one to the right and down, the other to the left and up. A packet on the wrong one goes around the whole card, and all of them
            // share those links. So the reader, which sends the packets, uses the network that runs towards the next core, and the writer the other one: [0] to the right or down, [1] to the left or up.
            std::vector<CoreRange> cores, side[2];
            KernelDescriptor::RuntimeArgs own, own_side[2];
            const ring::Split heads{u.heads, static_cast<uint32_t>(u.rings.size())};
            for (uint32_t i = 0; i < u.rings.size() * u.cores; ++i) {
                const uint32_t g = i / u.cores, k = i % u.cores;
                const auto at = [&](uint32_t place) {
                    const auto p = topo.physical(u.rings[g][place % u.cores].x, u.rings[g][place % u.cores].y);
                    return p.first << 16 | p.second;
                };
                const CoreCoord c(u.rings[g][k].x, u.rings[g][k].y);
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
            defines.emplace_back("SCALE_BITS", std::to_string(std::bit_cast<uint32_t>(u.scale)) + "u");
            std::vector<uint32_t> whole = {ring::DQ, ring::LOCAL, ring::DK_T, ring::DV_T};  // copied in full fp32
            if (u.laps == 2) whole.insert(whole.end(), {ring::Q_IN, ring::STATS, ring::G_IN, ring::KV_IN});
            auto k = compute_kernel("attention_ring_compute.cpp", all, u.fidelity, common, whole, defines);
            k.runtime_args = own;
            desc.kernels.push_back(k);
            return desc;
        }

        // u has the sizes and what the request asked for. The gradients have the shapes of q, k and v
        Plan finish(Setup u, const Card& card, const std::optional<Real>& scale, const RingLayout& layout, const std::optional<TensorInfo>& mask, std::vector<TensorInfo> inputs) {
            if (u.width % 32) unsupported("the head width has to be a multiple of 32");
            u.scale = scale ? float(*scale) : static_cast<float>(std::pow(double(u.width), -0.5));
            u.width /= 32, u.tiles = tiles_across(u.length), u.masked = mask.has_value();
            if (uint64_t{u.heads} * u.share > 1u << 16 || u.length > 1u << 20 || u.width > 256) unsupported("more than 65536 heads, 1048576 tokens or a head width of 8192");
            if (mask && *mask != TensorInfo{{1, u.length}, Format::bf16}) unsupported("the mask has to be bf16 [1, " + std::to_string(u.length) + "], not " + shape_text(mask->shape));
            if (!std::isfinite(u.scale) || (u.laps == 1 && u.scale == 0)) unsupported(u.laps == 1 ? "the scale has to be finite and not 0" : "the scale has to be finite");  // one lap divides lse by it
            lay_out(u, card, layout);
            const Format result = u.full ? Format::fp32 : Format::bf16;
            const std::vector<TensorInfo> outputs = {{inputs[1].shape, result}, {inputs[2].shape, result}, {inputs[3].shape, result}};
            if (mask) inputs.push_back(*mask);
            Spec name = {u.fidelity, u.heads, u.share, u.length, u.width, u.rounds, u.both, u.masked, std::bit_cast<uint32_t>(u.scale), u.check, u.laps, u.full, u.joined, u.cores, int64_t(u.rings.size())};
            for (const auto& ring : u.rings) for (const auto& c : ring) name.push_back(c.x), name.push_back(c.y);
            return planned(card, "attention_ring_bwd", name, text(u, card), inputs, outputs, [u](const std::vector<ttnn::Tensor>& t) { return build(u, t); });
        }
        // Fills in the sizes of q [H, L, D] and k [KV, L, D]
        void sizes(Setup& u, const std::vector<TensorInfo>& gqkv, Format format) {
            const Shape &q = gqkv[1].shape, &k = gqkv[2].shape;
            bool good = q.size() == 3 && k.size() == 3 && elements(q) && elements(k) && gqkv[0].shape == q && gqkv[3].shape == k;
            for (const auto& t : gqkv) good = good && t.format == format;
            if (!good || q[1] != k[1] || q[2] != k[2] || q[0] % k[0]) {
                unsupported(std::string("g and q are [H, L, D], k and v [KV, L, D], H a multiple of KV, all ") + (format == Format::fp32 ? "fp32" : "bf16") + ", not " + shape_text(gqkv[0].shape) + ", " + shape_text(q) + ", " + shape_text(k) + " and " + shape_text(gqkv[3].shape));
            }
            u.heads = k[0], u.share = q[0] / k[0], u.length = q[1], u.width = q[2];
        }

        Plan make(const PreciseAttentionRequest& r, const Card& card) {
            Setup u{};
            sizes(u, {r.g, r.q, r.k, r.v}, Format::fp32);
            check_fidelity(Tested::precise_attention, r.fidelity);
            u.fidelity = uint32_t(r.fidelity), u.laps = 2, u.both = r.both, u.full = r.full, u.check = r.check;
            return finish(u, card, r.scale, r.layout, r.mask, {r.g, r.q, r.k, r.v});
        }
        Plan make(const OrdinaryAttentionRequest& r, const Card& card) {
            Setup u{};
            check_fidelity(Tested::attention, r.fidelity);
            u.fidelity = uint32_t(r.fidelity), u.laps = 1;
            const Shape& q = r.q.shape;
            Shape rows;
            if (r.joined) {
                const auto [heads, length] = *r.joined;
                bool good = q.size() == 3 && q[0] == 1 && heads && q[2] && q[2] % heads == 0 && length && q[1] == (uint64_t{length} + 31) / 32 * 32;
                for (const auto* t : {&r.g, &r.q, &r.k, &r.v}) good = good && *t == TensorInfo{q, Format::bf16};
                if (!good) unsupported("with the heads side by side: g, q, k, v and out [1, N, H * D] bf16, N the tokens rounded up to 32, not " + shape_text(q) + " for " + std::to_string(heads) + " heads and " + std::to_string(length) + " tokens");
                u.joined = true, u.heads = heads, u.share = 1, u.length = length, u.width = q[2] / heads;
                rows = {heads, q[1]};
            } else {
                sizes(u, {r.g, r.q, r.k, r.v}, Format::bf16);
                rows = {q[0], q[1]};
            }
            if (r.out != r.q || r.lse != TensorInfo{rows, Format::fp32}) unsupported("the output of the forward is bf16 " + shape_text(q) + " and lse fp32 " + shape_text(rows) + ", not " + shape_text(r.out.shape) + " and " + shape_text(r.lse.shape));
            return finish(u, card, r.scale, r.layout, r.mask, {r.g, r.q, r.k, r.v, r.out, r.lse});
        }

        std::optional<TensorInfo> maybe(const std::optional<ttnn::Tensor>& t) { return t ? std::optional(info_of(*t)) : std::nullopt; }
        std::optional<Real> maybe(std::optional<float> v) { return v ? std::optional<Real>(*v) : std::nullopt; }
    }  // namespace

    std::shared_ptr<const Plan> plan(const PreciseAttentionRequest& request, const Card& card) { return remembered(request, card, make); }
    std::shared_ptr<const Plan> plan(const OrdinaryAttentionRequest& request, const Card& card) { return remembered(request, card, make); }

    std::vector<ttnn::Tensor> precise_attention_bwd(const AttentionInputs& in, bool both, bool full, const RingLayout& layout) {
        PreciseAttentionRequest r{info_of(in.g), info_of(in.q), info_of(in.k), info_of(in.v), maybe(in.mask), maybe(in.scale), both, full};
        r.layout = layout;
        std::vector<ttnn::Tensor> inputs{in.g, in.q, in.k, in.v};
        if (in.mask) inputs.push_back(*in.mask);
        return run(*plan(r, card_of(in.g)), inputs);
    }
    std::vector<ttnn::Tensor> ordinary_attention_bwd(
        const AttentionInputs& in, const ttnn::Tensor& out, const ttnn::Tensor& lse, Fidelity fidelity, const std::optional<OrdinaryAttentionRequest::Joined>& joined, const RingLayout& layout
    ) {
        const OrdinaryAttentionRequest r{info_of(in.g), info_of(in.q), info_of(in.k), info_of(in.v), info_of(out), info_of(lse), maybe(in.mask), maybe(in.scale), fidelity, joined, layout};
        std::vector<ttnn::Tensor> inputs{in.g, in.q, in.k, in.v, out, lse};
        if (in.mask) inputs.push_back(*in.mask);
        return run(*plan(r, card_of(in.g)), inputs);
    }
}  // namespace p150a
