// lora_bwd: backward of the LoRA up projection. Reads dY once and computes dH = dY B^T and dB = H^T dY in one program.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        using Args = std::vector<uint32_t>;
        struct Up {
            uint32_t fidelity, m, n, rt, gb, hb, bb, nr, bm, rows, cols, share, pm, pn, blocks, ch, cb, hh, hw, bh, bw, depth, l1;  // nr: B is stored as [N, R]
        };
        // u has the sizes and the formats
        Up lay_out(Up u, const Card& card, uint32_t want) {
            // With B stored as [N, R] the kernel turns the bm tiles of a column of dY in one DST section, and a half of the 32-bit DST holds 4 tiles (lora_bwd_compute.cpp)
            if (u.nr && want > 4) unsupported("lora_up_bwd: with B stored as [N, R] the block is at most 4, not " + std::to_string(want));
            u.share = ceil_div(u.m, card.rows), u.rows = ceil_div(u.m, u.share), u.pn = ceil_div(u.n, card.columns), u.cols = ceil_div(u.n, u.pn);
            for (u.depth = 2; u.depth; --u.depth) {
                for (u.bm = want ? want : 4; u.bm; u.bm = want ? 0 : u.bm / 2) {
                    if (!want && u.bm > 1 && u.bm > u.share) continue;
                    u.blocks = ceil_div(u.share, u.bm);
                    const uint64_t pm = uint64_t{u.blocks} * u.bm, pn = u.pn, g = pn * u.gb, h = uint64_t{u.rt} * u.hb;
                    uint64_t bytes = plus(times(u.bm, u.depth * (g + h) + (u.nr ? g : h)), pn * u.rt * u.bb);
                    bytes = plus(bytes, times(4096, (pm + pn) * u.rt + 4));
                    if (bytes > card.budget) continue;
                    u.pm = pm, u.ch = ceil_div(u.pm * u.rt, u.cols), u.cb = ceil_div(u.pn * u.rt, u.rows);
                    bytes += 4096ull * (uint64_t{u.cols} * u.ch + uint64_t{u.rows} * u.cb);
                    if (bytes > card.budget) continue;
                    u.l1 = bytes;
                    std::tie(u.hh, u.hw) = subblock(u.bm, u.rt), std::tie(u.bh, u.bw) = subblock(u.rt, u.pn);
                    return u;
                }
            }
            unsupported("lora_up_bwd: no layout fits in L1");
        }
        std::string text(const Up& u, const Card& card) {
            std::ostringstream o;
            o << "lora_up_bwd" << device_text(card) << u.cols << "x" << u.rows << " block " << u.bm << "x" << u.pn << " x " << u.blocks << " r " << u.rt << " reduce dH "
              << u.cols << "x" << u.ch << " dB " << u.rows << "x" << u.cb << " G tiles " << u.m * u.n << " (each read once) cb " << u.l1;
            return o.str();
        }

        // Tensors: G, H, B, dH, dB
        ProgramDescriptor build(const Up& u, const std::vector<ttnn::Tensor>& t) {
            const Topology topo(t.at(0));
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

        Plan make(const LoraUpBwdRequest& r, const Card& card) {
            const Shape &g = r.g.shape, &h = r.h.shape, &b = r.b.stored.shape;
            if (b.size() != 2) bad_call("lora_up_bwd: B has to be [R, N], not " + shape_text(b));
            const uint32_t rank = b[r.b.turned ? 1 : 0], n = b[r.b.turned ? 0 : 1];
            if (g.size() < 2 || g.size() != h.size() || g.back() != n || h.back() != rank || !std::equal(g.begin(), g.end() - 1, h.begin())) {
                bad_call("lora_up_bwd: shapes do not match: g " + shape_text(g) + ", h " + shape_text(h) + ", B [" + std::to_string(rank) + ", " + std::to_string(n) + "]");
            }
            // The padding columns of R only touch those of dH and the padding rows of dB, so any R works
            if (!whole_tiles(g)) unsupported("lora_up_bwd: the rows and N have to be multiples of 32");
            check_fidelity(Tested::lora, r.fidelity);
            Up u{};
            u.fidelity = uint32_t(r.fidelity), u.gb = tile_bytes(r.g), u.hb = tile_bytes(r.h), u.bb = tile_bytes(r.b.stored), u.nr = r.b.turned;
            if (!elements(g) || !rank || rank > 256) unsupported("lora_up_bwd: a rank from 1 to 256, not " + std::to_string(rank) + ", and no empty tensors");
            u.m = tile_total(rows_of(g)), u.n = n / 32, u.rt = tiles_across(rank);
            u = lay_out(u, card, r.block);
            return planned(card, "lora_up_bwd", {u.fidelity, u.m, u.n, u.rt, u.gb, u.hb, u.bb, r.block, u.nr}, text(u, card), {r.g, r.h, r.b.stored}, {{h, Format::fp32}, {b, Format::fp32}}, [u](const std::vector<ttnn::Tensor>& t) { return build(u, t); });
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const LoraUpBwdRequest& request, const Card& card) { return remembered(request, card, make); }

    std::vector<ttnn::Tensor> lora_up_bwd(const ttnn::Tensor& g, const ttnn::Tensor& h, const Matrix& b, Fidelity fidelity, uint32_t block) {
        return run(*plan(LoraUpBwdRequest{info_of(g), info_of(h), {info_of(b.stored), b.turned}, fidelity, block}, card_of(g)), {g, h, b.stored});
    }
    std::vector<ttnn::Tensor> lora_up_bwd_separate(const ttnn::Tensor& g, const ttnn::Tensor& h, const Matrix& b, Fidelity fidelity) {
        const Shape gs = info_of(g).shape, hs = info_of(h).shape, bs = info_of(b.stored).shape;
        // token_gram reads the last axis in pieces, so it would take an h of twice the rank
        if (bs.size() != 2 || gs.size() < 2 || gs.size() != hs.size() || gs.back() != bs[b.turned ? 0 : 1] || hs.back() != bs[b.turned ? 1 : 0] || !std::equal(gs.begin(), gs.end() - 1, hs.begin())) {
            bad_call("lora_up_bwd_separate: shapes do not match: g " + shape_text(gs) + ", h " + shape_text(hs) + ", B stored as " + shape_text(bs));
        }
        return {tile_map_gemm({g}, {b.stored, !b.turned}, {fidelity, Format::fp32}), token_gram(h, g, hs.back(), gs.back(), {Fidelity::HiFi4})};
    }
}  // namespace p150a
