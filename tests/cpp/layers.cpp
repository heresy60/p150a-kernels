// Whole LoRA and LoKr layers, forward and backward, with the functions of run.hpp alone, the way docs/forward-backward.md says and a training without Kohaku-TT would do it.   tests/cpp/run.sh sim|card layers
// LoRA is y = x W^T + scale (x A^T) B^T with W [N, K], A [R, K] and B [N, R], LoKr is y = x kron(w1, w2)^T with w1 [P, Q] and w2 [R, S], all as PyTorch stores them.
// The gradients of A and w1 come out for the weight itself, that of B for scale * B. A rank above 256 takes lora_up_bwd_separate.
// Small whole numbers and scales that are powers of two, so that every answer is exact in fp32. A and B are filled up with 0 to a rank that is a multiple of 32, and their gradients have to be 0 there.
#include "card.hpp"
#include "ttnn/tensor/host_buffer/functions.hpp"

using namespace p150a;
using namespace test;

namespace {
    constexpr auto bf = Format::bf16, fp = Format::fp32;
    constexpr auto level = Fidelity::HiFi4;

    Mat scaled(Mat m, double by) {
        for (auto& v : m) v *= by;
        return m;
    }
    Mat sum(Mat a, const Mat& b) {
        for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
        return a;
    }

    void lora(uint32_t tokens, uint32_t k, uint32_t n, uint32_t rank, double scale) {
        const std::string name = "LoRA [" + std::to_string(tokens) + ", " + std::to_string(k) + "] -> " + std::to_string(n) + ", rank " + std::to_string(rank) + ", scale " + std::to_string(scale) + ": ";
        const uint32_t room = (rank + 31) / 32 * 32;
        Mat x = whole(tokens * k, 2), w = whole(n * k, 2), a = whole(room * k, 1), b = whole(n * room, 1), g = whole(tokens * n, 2);
        for (size_t i = rank * k; i < a.size(); ++i) a[i] = 0;
        for (size_t i = 0; i < b.size(); ++i) if (i % room >= rank) b[i] = 0;
        const auto X = up(x, {1, tokens, k}, false), W = up(w, {n, k}, false), A = up(a, {room, k}, true), B = up(scaled(b, scale), {n, room}, true), G = up(g, {1, tokens, n}, false);

        const auto h = tile_map_gemm({X}, {A, true}, {level, fp});
        const auto y = sum_gemm({{X, {W, true}, fp}, {h, {B, true}, fp}}, {level, fp});
        const Mat want_h = mul(x, turn(a, room, k), tokens, k, room);
        exact(name + "h", h, want_h), exact(name + "y", y, sum(mul(x, turn(w, n, k), tokens, k, n), scaled(mul(want_h, turn(b, n, room), tokens, room, n), scale)));

        const bool wide = room > 256;
        const auto back = wide ? lora_up_bwd_separate(G, h, {B, true}, level) : lora_up_bwd(G, h, {B, true}, level);  // dh, and the gradient for scale * B, stored like it, or [R, N] from the two programs
        const auto dx = sum_gemm({{G, {W}, fp}, {back.at(0), {A}, fp}}, {level, fp});
        const auto da = token_gram(back[0], X, room, k, {level});
        const Mat want_dh = scaled(mul(g, b, tokens, n, room), scale);
        exact(name + "dh", back[0], want_dh), exact(name + "dB / scale", back.at(1), wide ? mul(turn(want_h, tokens, room), g, room, tokens, n) : mul(turn(g, tokens, n), want_h, n, tokens, room));
        if (!wide) exact(name + "dB / scale from two programs", lora_up_bwd_separate(G, h, {B, true}, level).at(1), mul(turn(want_h, tokens, room), g, room, tokens, n));
        exact(name + "dA", da, mul(turn(want_dh, tokens, room), x, room, tokens, k)), exact(name + "dx", dx, sum(mul(g, w, tokens, n, k), mul(want_dh, a, tokens, room, k)));
    }

    // y = x kron(w1, w2)^T with w1 [P, Q] and w2 [R, S]. The entry of a flat tensor [T, A * B] is (t, a * B + b)
    Mat kron(const Mat& w1, const Mat& w2, uint32_t p, uint32_t q, uint32_t r, uint32_t s) {
        Mat out(size_t{p} * r * q * s);
        for (uint32_t a = 0; a < p; ++a) for (uint32_t b = 0; b < q; ++b) for (uint32_t i = 0; i < r; ++i) for (uint32_t j = 0; j < s; ++j) out[size_t{a * r + i} * q * s + b * s + j] = w1[a * q + b] * w2[i * s + j];
        return out;
    }

    // Forward and backward of LoKr on top of a frozen base product, with w2 stored as PyTorch does, [R, S]. scale is multiplied into w1
    void lokr(uint32_t tokens, uint32_t p, uint32_t q, uint32_t r, uint32_t s, double scale) {
        const std::string name = "LoKr w1 " + std::to_string(p) + "x" + std::to_string(q) + ", w2 " + std::to_string(r) + "x" + std::to_string(s) + ", " + std::to_string(tokens) + " tokens, scale " + std::to_string(scale) + ": ";
        const uint32_t k = q * s, n = p * r;
        const Mat x = whole(tokens * k, 2), plain = whole(p * q, 1), w1 = scaled(plain, scale), w2 = whole(r * s, 1), g = whole(tokens * n, 2), whole_w = kron(w1, w2, p, q, r, s);
        const auto X = up(x, {1, tokens, k}, false), W1 = up(w1, {p, q}, true), W2 = up(w2, {r, s}, true), G = up(g, {1, tokens, n}, false);
        const GemmOptions wide{level, fp};
        std::vector<ttnn::Tensor> y, back;  // y and Z, dx and dw2
        ttnn::Tensor blocks;                // the gradient of w1, before the diagonals are added
        if (s >= r) {
            y = mm_mix(X, {W2, true}, W1, q, {1, tokens, n}, wide, false, true);
            back = lokr_fused(G, X, W1, {W2, true}, level, fp);
            blocks = slice_gram(G, y.at(1), p, q, r, {level});
        } else {
            const auto z = mix(X, W1, level, SliceLayout::flat);
            y = mm_mix(z, {W2, true}, {}, p, {1, tokens, n}, wide);
            back = mm_mix(G, {W2}, W1, p, {1, tokens, k}, wide, true, true);
            blocks = slice_gram(back.at(1), X, p, q, s, {level});
            back[1] = token_gram(G, z, r, s, {level});
        }
        exact(name + "y", y[0], mul(x, turn(whole_w, n, k), tokens, k, n)), exact(name + "dx", back[0], mul(g, whole_w, tokens, n, k));
        const Mat all = mul(turn(g, tokens, n), x, n, tokens, k);  // the gradient of kron(w1, w2) as one matrix
        Mat dw1(p * q), dw2(r * s);
        for (uint32_t a = 0; a < p; ++a) for (uint32_t b = 0; b < q; ++b) {
            for (uint32_t i = 0; i < r; ++i) for (uint32_t j = 0; j < s; ++j) {
                const double v = all[size_t{a * r + i} * k + b * s + j];
                dw1[a * q + b] += v * w2[i * s + j] * scale, dw2[i * s + j] += v * w1[a * q + b];
            }
        }
        exact(name + "dw2", back[1], dw2), exact(name + "dw1", diagonals(blocks, float(scale)), dw1);
    }
}  // namespace

int main() {
    if (!test::open()) return 2;
    lora(64, 128, 96, 32, 1), lora(64, 128, 96, 32, 0.5), lora(96, 64, 256, 17, 0.25), lora(320, 96, 64, 40, 2), lora(64, 96, 128, 280, 0.5);
    lokr(64, 4, 4, 32, 32, 1), lokr(96, 3, 2, 32, 64, 0.5);                                     // S >= R
    lokr(64, 4, 4, 64, 32, 1), lokr(96, 2, 3, 96, 32, 0.25), lokr(320, 8, 8, 64, 32, 0.5);  // S < R
    {   // Added from the top of each diagonal in fp32 and then multiplied, bit for bit. The hidden part of the output tile is 0
        for (const auto& [p, q] : {std::pair{3u, 5u}, {16u, 16u}, {17u, 32u}, {1u, 1u}}) {
            std::normal_distribution<float> normal;
            std::vector<float> v(size_t{p} * q * 1024), want(p * q);
            for (auto& x : v) x = normal(gen);
            for (uint32_t a = 0; a < p; ++a) for (uint32_t b = 0; b < q; ++b) {
                float sum = 0;
                for (uint32_t i = 0; i < 32; ++i) sum += v[size_t{a * 32 + i} * q * 32 + b * 32 + i];
                want[a * q + b] = sum * 0.3f;
            }
            const auto out = diagonals(ttnn::Tensor::from_vector(v, spec_of({p * 32, q * 32}, DataType::FLOAT32), device.get()), 0.3f);
            const std::string name = "diagonals of " + std::to_string(p) + "x" + std::to_string(q) + " tiles: ";
            check(name + "the bits", out.to_vector<float>() == want), check(name + "shape and format", info_of(out) == TensorInfo{{p, q}, fp});
            const auto host = out.cpu();
            const auto stored = tt::tt_metal::host_buffer::get_as<float>(host);  // the tile as it lies in DRAM: 4 quarters of 16 x 16
            uint32_t hidden = 0;
            for (uint32_t i = 0; i < stored.size(); ++i) if (i / 512 * 16 + i / 16 % 16 >= p || i / 256 % 2 * 16 + i % 16 >= q) hidden += std::bit_cast<uint32_t>(stored[i]) != 0;
            check(name + "the hidden part is 0", stored.size() == 1024 && !hidden, std::to_string(hidden) + " others in " + std::to_string(stored.size()));
        }
    }
    {   // 33 outputs: the forward works, but in its backward 33 is the K of a product
        const Mat x = whole(64 * 64, 2), w = whole(33 * 64, 2);
        const auto W = up(w, {33, 64}, false);
        exact("33 outputs: the forward", tile_map_gemm({up(x, {64, 64}, false)}, {W, true}, {level}), mul(x, turn(w, 33, 64), 64, 64, 33));
        const auto G = up(whole(64 * 33, 2), {64, 33}, false);
        refused<Unsupported>("33 outputs: the backward", [&] { tile_map_gemm({G}, {W}, {level}); }, "multiple of 32");
        refused<BadCall>("two programs: h of another rank", [&] { lora_up_bwd_separate(up(whole(64 * 32, 1), {64, 32}, false), up(whole(64 * 64, 1), {64, 64}, true), {up(whole(32 * 32, 1), {32, 32}, true)}, level); }, "do not match");
        refused<Unsupported>("33 outputs: the backward of LoRA", [&] { lora_up_bwd(G, up(whole(64 * 32, 1), {64, 32}, true), {up(whole(32 * 33, 1), {32, 33}, true)}, level); }, "multiples of 32");
    }
    device.reset();  // before the static objects of TT-Metal go away
    return test::finish();
}
