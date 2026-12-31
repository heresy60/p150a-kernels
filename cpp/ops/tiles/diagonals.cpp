// diagonals: one number for every tile, the sum of its diagonal times a scale. The last step of the gradient of w1 in LoKr: slice_gram gives a tile for every entry of w1, and kron(w1, I32) has the entry on its diagonal.
#include "p150a/remember.hpp"
#include "p150a/run.hpp"
#include "p150a/tiles.hpp"

#include <bit>
#include <sstream>

namespace p150a {
    namespace {
        using namespace tt::tt_metal;
        constexpr auto fp = tt::DataFormat::Float32;

        // Tensors: input, output
        ProgramDescriptor build(uint32_t p, uint32_t q, float scale, uint32_t gx, const std::vector<ttnn::Tensor>& t) {
            check_tensors(t, {{fp, uint64_t{p} * q}, {fp, 1}});
            const Placed on = place({p, 1, 0}, gx);
            ProgramDescriptor desc;
            add_cb(desc, on.all, 0, q + 1, fp);
            desc.kernels.push_back(data_kernel("diagonals_dm.cpp", 1, on.cores, on.number, {t[0].buffer()->address(), t[1].buffer()->address(), p, q, std::bit_cast<uint32_t>(scale)}, t[0]));
            return desc;
        }
        Plan make(const DiagonalsRequest& r, const Card& card) {
            const Shape& s = r.tiles.shape;
            if (r.tiles.format != Format::fp32 || !whole_tiles(s) || elements(s) != times(s[s.size() - 2], s.back())) unsupported("diagonals: one fp32 matrix [P * 32, Q * 32], not " + shape_text(s));
            const uint32_t p = s[s.size() - 2] / 32, q = s.back() / 32, cores = card.columns * card.rows, l1 = (q + 1) * tt::tile_size(fp);
            if (!p || !q || p > 32 || q > 32 || p > cores) unsupported("diagonals: 1 to 32 rows and columns of tiles, and a core for every row, not " + shape_text(s));
            if (l1 > card.budget) unsupported("diagonals: no plan fits in L1");
            std::ostringstream text;
            text << "diagonals" << device_text(card) << p << " tiles " << p << "x" << q << " cb " << l1 << " scale " << literal(r.scale);
            return planned(card, "diagonals", {p, q, std::bit_cast<int32_t>(float(r.scale))}, text.str(), {r.tiles}, {{{p, q}, Format::fp32}}, [p, q, scale = float(r.scale), gx = card.columns](const std::vector<ttnn::Tensor>& t) { return build(p, q, scale, gx, t); });
        }
    }  // namespace

    std::shared_ptr<const Plan> plan(const DiagonalsRequest& request, const Card& card) { return remembered(request, card, make); }

    ttnn::Tensor diagonals(const ttnn::Tensor& tiles, float scale) { return run(*plan(DiagonalsRequest{info_of(tiles), scale}, card_of(tiles)), {tiles}).at(0); }
}  // namespace p150a
