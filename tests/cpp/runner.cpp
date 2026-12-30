// Plans run with TT-NN alone: values, several outputs, and calls that do not fit the plan.   tests/cpp/run.sh sim runner
#include "card.hpp"

using namespace p150a;
using namespace test;

namespace {
    constexpr auto bf = Format::bf16, fp = Format::fp32;

    // The conversion through the registers changes nothing but nan, -0 and tiny values: below 2^-118 (3e-36), and to fp32 below 3e-35. A nan may become inf, and a tiny value does not get above the limit. On the card the stock one gives the same bits for all 65,536 patterns
    void same_values(const std::string& name, const std::vector<uint32_t>& got, const std::vector<uint32_t>& want_wide, bool wide) {
        size_t wrong = 0, odd = 0;
        std::string first;
        for (size_t i = 0; i < want_wide.size() && i < got.size(); ++i) {
            const uint32_t g = wide ? got[i] : got[i] << 16, w = want_wide[i];
            const float value = std::bit_cast<float>(w), seen = std::bit_cast<float>(g), tiny = wide ? 3e-35f : 0x1p-118f;
            if (g == w) continue;
            const bool known = std::isnan(value) ? !std::isfinite(seen) : std::abs(value) < tiny && std::abs(seen) <= tiny;
            ++(known ? odd : wrong);
            if (!known && first.empty()) {
                char text[48];
                std::snprintf(text, sizeof text, ", the first %08x -> %08x", w, g);
                first = text;
            }
        }
        check(name, got.size() == want_wide.size() && !wrong, std::to_string(wrong) + " wrong, " + std::to_string(odd) + " of nan, -0 and tiny values changed" + first);
    }

    void values() {
        std::vector<uint16_t> every(65536);
        for (uint32_t i = 0; i < every.size(); ++i) every[i] = static_cast<uint16_t>(i);
        const auto x = up16(every, {1, 128, 512});
        check("info_of", info_of(x) == TensorInfo{{1, 128, 512}, bf});
        const auto wide = retile(x, {2, 128, 256}, fp);
        check("retile gives the shape and format of the request", info_of(wide) == TensorInfo{{2, 128, 256}, fp});
        // Tile i stays tile i. The input has 4 rows of 16 tiles, the output twice 4 rows of 8
        std::vector<uint32_t> want(65536);
        for (uint32_t t = 0; t < 64; ++t) for (uint32_t r = 0; r < 32; ++r) for (uint32_t c = 0; c < 32; ++c) {
            want[(t / 8 * 32 + r) * 256 + t % 8 * 32 + c] = uint32_t(every[(t / 16 * 32 + r) * 512 + t % 16 * 32 + c]) << 16;
        }
        same_values("retile bf16 -> fp32, every bit pattern", bits_of(wide), want, true);
        const auto back = retile(wide, {1, 128, 512}, bf);
        std::vector<uint32_t> first(65536);
        for (uint32_t i = 0; i < 65536; ++i) first[i] = i << 16;
        same_values("retile fp32 -> bf16 and back to the first shape", bits_of(back), first, false);
    }

    void several_outputs() {
        {   // LoRA up, backward: dH = G B^T, dB = H^T G
            const Mat g = whole(256 * 128, 3), h = whole(256 * 32, 3), b = whole(32 * 128, 3);
            const auto out = lora_up_bwd(up(g, {256, 128}, false), up(h, {256, 32}, true), {up(b, {32, 128}, true)}, Fidelity::HiFi4);
            if (check("lora_up_bwd has two outputs", out.size() == 2)) {
                exact("lora_up_bwd dH", out[0], mul(g, turn(b, 32, 128), 256, 128, 32));
                exact("lora_up_bwd dB", out[1], mul(turn(h, 256, 32), g, 32, 256, 128));
            }
        }
        for (const uint32_t c : {32u, 96u}) {   // backward of a * z + b with fewer columns than cores: d * a, and the sums over the rows of d * z and of d
            const uint32_t T = 128;
            const Mat d = whole(T * c, 3), z = whole(T * c, 3), a = whole(c, 3);
            Mat da(T * c), dz(c), all(c);
            for (uint32_t i = 0; i < T; ++i) for (uint32_t j = 0; j < c; ++j) da[i * c + j] = d[i * c + j] * a[j], dz[j] += d[i * c + j] * z[i * c + j], all[j] += d[i * c + j];
            for (const bool shift : {true, false}) {   // two device programs
                const auto out = scale_bwd(up(d, {T, c}, false), up(z, {T, c}, false), up(a, {1, c}, false), shift);
                const std::string name = "scale_bwd with " + std::to_string(c / 32) + " columns" + (shift ? " " : ", no shift, ");
                if (!check(name + "number of outputs", out.size() == (shift ? 3 : 2))) continue;
                exact(name + "d * a", out[0], da), exact(name + "sum d * z", out[1], dz);
                if (shift) exact(name + "sum d", out[2], all);
            }
        }
        {   // LoKr, backward. P = Q = 2, S = 64, R = 32, 128 tokens
            const uint32_t T = 128, S = 64, R = 32;
            const Mat g = whole(T * 2 * R, 3), x = whole(T * 2 * S, 3), w1 = whole(4, 3), w2 = whole(S * R, 3);
            Mat dx(T * 2 * S), dw(S * R);
            for (uint32_t q = 0; q < 2; ++q) for (uint32_t i = 0; i < T; ++i) for (uint32_t k = 0; k < R; ++k) {
                const double u = w1[q] * g[i * 2 * R + k] + w1[2 + q] * g[i * 2 * R + R + k];
                for (uint32_t j = 0; j < S; ++j) dx[i * 2 * S + q * S + j] += u * w2[j * R + k], dw[j * R + k] += x[i * 2 * S + q * S + j] * u;
            }
            const auto out = lokr_fused(up(g, {T, 2 * R}, false), up(x, {T, 2 * S}, false), up(w1, {2, 2}, true), {up(w2, {S, R}, true)}, Fidelity::HiFi4, fp);
            if (check("lokr_fused has two outputs", out.size() == 2)) exact("lokr_fused dX", out[0], dx), exact("lokr_fused dW2", out[1], dw);
        }
    }

    void refusals() {
        const Card card = card_of(*device);
        const auto grid = device->compute_with_storage_grid_size();
        check("card_of", card == Card{"blackhole", uint32_t(grid.x), uint32_t(grid.y), 1343488}, card.chip);
        const auto wanted = [](uint32_t rows) { return RetileRequest{{{rows, 64}, bf}, {1, rows, 64}, fp}; };
        const auto p = plan(wanted(64), card);
        const Mat v = whole(64 * 64, 9);
        const auto good = up(v, {64, 64}, false);
        const auto entries = [] { return device->num_program_cache_entries(); };
        const auto before = entries();
        exact("a call that fits", run(*p, {good}).at(0), v);
        check("its program is kept", entries() == before + 1);

        std::vector<bfloat16> plain(64 * 64);
        const auto place = [&](const TensorSpec& s) { return ttnn::Tensor::from_vector(plain, s, device.get()); };
        const auto bf16 = DataType::BFLOAT16;
        auto gone = up(v, {64, 64}, false);
        gone.deallocate();
        // A view keeps an owner of its own, which does not notice that the memory was released. The memory of `owner` is gone
        auto owner = up(v, {64, 64}, false);
        const auto view = tt::tt_metal::view(owner, ttnn::Shape({64, 64})), padded = tt::tt_metal::view(good, ttnn::Shape({32, 64}), ttnn::Shape({64, 64}));
        owner.deallocate(true);
        const auto small = TensorSpec(ttnn::Shape({64, 64}), TensorLayout(bf16, PageConfig(Layout::TILE, Tile({16, 32})), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
        Card bigger = card, other = card;
        ++bigger.columns, other.chip = "next";
        struct Case { std::string name; std::shared_ptr<const Plan> plan; std::vector<ttnn::Tensor> inputs; std::string says; };
        const std::vector<Case> cases{
            {"no input", p, {}, "0 inputs"},
            {"one input too many", p, {good, good}, "2 inputs"},
            {"63 rows for a plan of 64", p, {ttnn::Tensor::from_vector(std::vector<bfloat16>(63 * 64), spec_of({63, 64}, bf16), device.get())}, "(63, 64)"},
            {"the same tiles in another shape", p, {up(v, {1, 64, 64}, false)}, "(1, 64, 64)"},
            {"another format", p, {up(v, {64, 64}, true)}, "format"},
            {"a tensor on the host", p, {ttnn::Tensor::from_vector(plain, spec_of({64, 64}, bf16))}, "not on the card"},
            {"a tensor that was released", p, {gone}, "not on the card"},
            {"an empty tensor", p, std::vector<ttnn::Tensor>(1), "not on the card"},
            {"a view of a released tensor", p, {view}, "not on the card"},
            {"32 rows stored as 64", plan(wanted(32), card), {padded}, "32x32"},
            {"a tensor in L1", p, {place(spec_of({64, 64}, bf16, Layout::TILE, BufferType::L1))}, "DRAM"},
            {"a tensor in rows", p, {place(spec_of({64, 64}, bf16, Layout::ROW_MAJOR))}, "tiles"},
            {"tiles of another size", p, {place(small)}, "32x32"},
            {"a plan for another grid", plan(wanted(64), bigger), {good}, std::to_string(bigger.columns) + "x" + std::to_string(bigger.rows)},
            {"a plan for another chip", plan(wanted(64), other), {good}, "next"}
        };
        for (const auto& c : cases) {
            const auto known = entries();
            const auto built = stats();  // counts the programs that were built, also those that the cache already has
            refused<BadCall>(c.name, [&] { run(*c.plan, c.inputs); }, c.says);
            check(c.name + ": nothing was started", entries() == known && stats() == built);
        }
        refused<BadCall>("retile of a tensor on the host", [&] { retile(ttnn::Tensor::from_vector(plain, spec_of({64, 64}, bf16)), {64, 64}, fp); }, "not on the card");
        refused<BadCall>("retile of a released tensor", [&] { retile(gone, {64, 64}, fp); }, "not on the card");
        refused<BadCall>("retile of an empty tensor", [&] { retile(ttnn::Tensor(), {64, 64}, fp); }, "not on the card");
        refused<BadCall>("retile of a view of a released tensor", [&] { retile(view, {64, 64}, fp); }, "not on the card");
        refused<BadCall>("the format of an empty tensor", [&] { info_of(ttnn::Tensor()); }, "empty");
        refused<Unsupported>("retile of 63 rows", [&] { retile(ttnn::Tensor::from_vector(std::vector<bfloat16>(63 * 64), spec_of({63, 64}, bf16), device.get()), {64, 64}, fp); }, "multiples of 32");
        const auto integers = ttnn::Tensor::from_vector(std::vector<uint32_t>(64 * 64), spec_of({64, 64}, DataType::UINT32), device.get());
        check("the format of whole numbers", info_of(integers).format == Format::other);
        refused<Unsupported>("retile of whole numbers", [&] { retile(integers, {64, 64}, fp); }, "only bf16 and fp32");

        Card roomy = card;
        roomy.budget = 700000;
        exact("a plan with a budget of its own", run(*plan(wanted(64), roomy), {good}).at(0), v);
    }
}  // namespace

int main() {
    if (!test::open()) return 2;
    values(), several_outputs(), refusals();
    device.reset();  // before the static objects of TT-Metal go away
    return test::finish();
}
