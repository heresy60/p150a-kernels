// What each kernel can be asked for. Standard types only.
// Shapes are those before padding. In a comment, T is a number of rows that is a multiple of 32, and [.., T, C] a tensor with any number of dimensions in front.
#pragma once
#include <array>
#include <optional>
#include <variant>

#include "types.hpp"

namespace p150a {
    // Tile i of the input becomes tile i of a new tensor of shape `sizes` and format `out`, both bf16 or fp32. No arithmetic.
    // Both have the same number of tiles, and their last two dimensions are multiples of 32.
    struct RetileRequest {
        TensorInfo input;
        Shape sizes;
        Format out = Format::bf16;
        auto operator<=>(const RetileRequest&) const = default;
    };

    // y + d with y in bf16 and d in fp32, both [.., T, C] with C a multiple of 32. The sum is rounded to bf16 once.
    struct AddCastRequest {
        TensorInfo y, d;
        auto operator<=>(const AddCastRequest&) const = default;
    };

    // Half-split rotary embedding: x*cos + S(x)*sin, where S swaps the two halves of every 128 values. x bf16, the tables fp32 [T, 128] with one row for every 128 values of x, in the order of its tiles.
    // Tile i of x becomes tile i of the output, which has the shape `sizes`. The backward is the same kernel with S(sin) as the sine table.
    struct RotateRequest {
        TensorInfo x, cos, sin;
        Shape sizes;
        auto operator<=>(const RotateRequest&) const = default;
    };

    // Element-wise formulas on bf16 tensors of one shape. A vector is (1, .., 1, C) and is used for every row.
    //   silu_bwd(g, x) = g * silu'(x)       swiglu(u, v) = silu(u) * v      swiglu_bwd(g, u, v) -> du, dv
    //   gate(y, z) = y * sigmoid(z)         gate_bwd(g, y, z) -> dy, dz
    //   gated_add(h, z; g) = h + g * z      modulate(n; a, b) = a * n + b, only for a multiple of 32 rows
    enum class Elementwise : uint8_t { silu_bwd, swiglu, swiglu_bwd, gate, gate_bwd, gated_add, modulate };
    inline constexpr std::array elementwise_names = {"silu_bwd", "swiglu", "swiglu_bwd", "gate", "gate_bwd", "gated_add", "modulate"};
    struct ElementwiseRequest {
        Elementwise formula;
        std::vector<TensorInfo> inputs, vectors;
        bool first = true, second = true;  // which outputs are wanted. A formula with one output has no second one
        // 0 computes step by step like the stock operations of TT-NN, 1 in one function of the vector unit. The values are the same but for gated_add, where 1 rounds the sum once, to nearest even, and 0 twice.
        // Empty: the one that was faster on Blackhole, and 0 for gated_add
        std::optional<uint32_t> way = {};
        uint32_t block = 0;  // tiles that are worked on at once, 0 = automatic
        auto operator<=>(const ElementwiseRequest&) const = default;
    };

    // Backward of h + a * z and of a * z + b: d * a, the sum over the rows of d * z, and with `shift` the sum over the rows of d. All bf16.
    // d and z are one matrix [1, .., T, C], a is a vector (1, .., 1, C), and the sums have its shape.
    struct ScaleBwdRequest {
        TensorInfo d, z, a;
        bool shift = false;
        uint32_t step = 0;  // rows of tiles that are worked on at once, 0 = automatic
        auto operator<=>(const ScaleBwdRequest&) const = default;
    };

    // SiTU: (gate tanh(g/gate) sigmoid(g)) * (up tanh(h/up)), where h and g are the first and second half of the last axis of x, a multiple of 64. bf16, computed in fp32.
    // With d, the gradient of the output, it is the derivative for x: both halves in one tensor.
    struct SituRequest {
        TensorInfo x;
        std::optional<TensorInfo> d;
        Real up = 25, gate = 4;  // from 2^-60 to 2^60
        auto operator<=>(const SituRequest&) const = default;
    };

    // RMS norm of a query or key over each head of 128 values, times a weight, rounded to bf16, and then the half-split rotary embedding. x bf16 [1, .., T, heads * 128], weight bf16 or fp32 [128].
    // The tables are the same for every head and hold one half each, fp32 [T, 64]: cos = [c, c] and sin = [-s, s] are passed as c and s.
    // With d, the gradient of the output, it is the derivative for x. There is none for the weight.
    struct NormRotateRequest {
        TensorInfo x, weight, cos, sin;
        std::optional<TensorInfo> d;
        Real eps = 1e-6f;
        auto operator<=>(const NormRotateRequest&) const = default;
    };

    // How the matrix products divide the work, in tiles. The first six are given together or not at all, and what is 0 or empty is chosen automatically.
    // The layout changes the time and not the values, as long as the kb of the product is given: an automatic one depends on the L1 that the blocks leave free.
    struct GemmLayout {
        uint32_t bm = 0, bn = 0;    // rows and columns of the block of outputs that a core keeps in L1
        uint32_t nbh = 0, nbw = 0;  // blocks of a core, down and across
        uint32_t sh = 0, sw = 0;    // rows and columns that are multiplied at once, at most 4 tiles
        uint32_t columns = 0, rows = 0;  // at most so many columns and rows of cores, 0 = all
        std::optional<bool> one_d = {};  // true: every core has some rows and all columns of the output. false: rows and columns are divided. Empty: whichever moves less
        auto operator<=>(const GemmLayout&) const = default;
    };
    struct GemmOptions {
        Fidelity fidelity = Fidelity::missing;  // has to be given
        std::optional<Format> out = {};      // bf16 or fp32. Empty: fp32 if X is fp32, otherwise bf16
        uint32_t kb = 0;  // tiles of K that are added up before the sum is rounded to fp32. It changes the last digits. 0: 16, or as much as fits into L1. TT-NN and Kohaku-TT have rules of their own
        GemmLayout layout = {};
        auto operator<=>(const GemmOptions&) const = default;
    };
    // A matrix [K, N], bf16, fp32 or bfp8. turned: `stored` is its transpose [N, K], which is read as it is.
    struct Weight {
        TensorInfo stored;
        bool turned = false;
        auto operator<=>(const Weight&) const = default;
    };

    // X W for an X [.., M, K] that is put together while it is read, without a copy.
    //   concat       the xs side by side: [.., M, K1], [.., M, K2] ..
    //   head_merge   one x [B, H, M, D] -> [B, M, H * D]
    //   permutation  the xs side by side, and then column of tiles order[i] at place i. At most 200 columns
    enum class TileMap : uint8_t { concat, head_merge, permutation };
    struct TileMapGemmRequest {
        std::vector<TensorInfo> xs;  // 1 to 8, bf16, fp32 or bfp8. K is a multiple of 32
        Weight w;
        TileMap map = TileMap::concat;
        std::vector<uint32_t> order = {};
        GemmOptions options = {};
        auto operator<=>(const TileMapGemmRequest&) const = default;
    };
    // X1 W1 + X2 W2 + .., 1 to 4 products with the same M and N. Each is rounded to `round` and added in this order, as separate operations would. direct: all of K goes through one fp32 sum, and `round` is not used.
    struct Product {
        TensorInfo x;
        Weight w;
        std::optional<Format> round = {};  // empty: the format of x
        uint32_t kb = 0;                   // as in GemmOptions. 0: the kb given there
        auto operator<=>(const Product&) const = default;
    };
    struct SumGemmRequest {
        std::vector<Product> products;
        bool direct = false;
        GemmOptions options = {};
        auto operator<=>(const SumGemmRequest&) const = default;
    };
    // X W1, X W2, .. for one X, 1 to 8 outputs. The weights are stored in one format and one direction.
    struct MultiGemmRequest {
        TensorInfo x;
        std::vector<Weight> ws;
        GemmOptions options = {};
        auto operator<=>(const MultiGemmRequest&) const = default;
    };
    // LoKr. x is [.., T, Q * S], read as Q rows of slices: Z = [T / 32, Q * 32, S] @ w with a w [S, R]. A stacked x [T / 32, Q * 32, S] has the same tiles in the same order and is taken too.
    // With w1, an fp32 matrix [P, Q] with sides up to 16: kron(w1, I32) @ Z. flip: w1 is [Q, P] and used transposed. The output has the shape `sizes`, any with those tiles: flat [.., T, P * R] or stacked.
    // addend, bf16 in the shape of the output: the result is rounded to bf16 and added. save_z: Z is the second output, fp32 [T / 32, Q * 32, R].
    struct MmMixRequest {
        TensorInfo x;
        Weight w;
        std::optional<TensorInfo> w1;
        uint32_t q = 1;
        Shape sizes;
        bool flip = false, save_z = false;
        std::optional<TensorInfo> addend = {};
        GemmOptions options = {};
        auto operator<=>(const MmMixRequest&) const = default;
    };

    // Backward of H B in one program that reads every tile of G once: dH = G B^T [.., T, R] and dB = H^T G, both fp32. G [.., T, N], H [.., T, R] with R up to 256, N a multiple of 32, B [R, N].
    // If B is stored transposed, dB = G^T H is returned in the same way, [N, R].
    struct LoraUpBwdRequest {
        TensorInfo g, h;
        Weight b;
        Fidelity fidelity = Fidelity::missing;  // has to be given
        uint32_t block = 0;                  // rows of tiles that are worked on at once, 0 = automatic. It changes the last digits of dB. At most 4 if B is stored turned
        auto operator<=>(const LoraUpBwdRequest&) const = default;
    };
    // LoKr without the product with w2: kron(w1, I32) @ X for a stack X = [G, Q * 32, S] of slices, S a multiple of 32, w1 fp32 [P, Q] with sides up to 16. flip: w1 is [Q, P] and used transposed.
    // How x is meant. Its shape does not tell: [1, 64, 64] with Q = 2 can be both, with other values in the output.
    enum class SliceLayout : uint8_t {
        flat,    // [.., T, Q * S], which has the tiles of the stack in the same order
        stacked  // the stack itself
    };
    struct MixRequest {
        TensorInfo x, w1;
        bool flip;
        SliceLayout slices;
        std::optional<Shape> sizes = {};  // of the output, any with its tiles. Empty: the stack [G, P * 32, S]
        Format out = Format::fp32;
        Fidelity fidelity = Fidelity::missing;  // has to be given
        auto operator<=>(const MixRequest&) const = default;
    };
    // Products that reduce the long axis.
    struct GramOptions {
        Fidelity fidelity = Fidelity::missing;  // has to be given
        uint32_t kb = 0;                     // tiles of the long axis that are added up at once, 0 = automatic. It changes the last digits
        std::optional<bool> whole = {};      // true: every core makes the whole output from its part of the long axis. false: only some columns of it. Empty: whichever is estimated to be faster
        auto operator<=>(const GramOptions&) const = default;
    };
    // The sum of a^T b over all rows, [M, N] with M and N multiples of 32. The last axis of a is read in pieces of M and that of b in pieces of N, so flat [.., T, Q * M] and stacked [T / 32, Q * 32, M] tensors are taken alike.
    struct TokenGramRequest {
        TensorInfo a, b;
        uint32_t m, n;
        Format out = Format::fp32;
        GramOptions options = {};
        auto operator<=>(const TokenGramRequest&) const = default;
    };
    // The sum over the groups of stack(g) @ stack(z)^T, fp32 [P * 32, Q * 32]: what the gradient of w1 is made from, see DiagonalsRequest. g [.., T, P * R] and z [.., T, Q * R], or stacked.
    struct SliceGramRequest {
        TensorInfo g, z;
        uint32_t p, q, r;
        GramOptions options = {};
        auto operator<=>(const SliceGramRequest&) const = default;
    };
    // One number for every tile of an fp32 matrix [P * 32, Q * 32], with P and Q up to 32: the sum of its diagonal, times scale. fp32 [P, Q]. With the result of slice_gram this is the gradient of w1.
    // scale: 1, or what w1 was multiplied with before the kernels got it. Then it is the gradient of w1 before that.
    struct DiagonalsRequest {
        TensorInfo tiles;
        Real scale = 1;
        auto operator<=>(const DiagonalsRequest&) const = default;
    };
    // Backward of LoKr in one program: U = kron(w1, I32)^T stack(G) stays in L1 and gives dX = U w2 and dw2 = X^T U. G [.., T, P * R], X [.., T, Q * S], w1 fp32 [P, Q] with sides up to 16.
    // w is w2 transposed, fp32 [S, R] with both multiples of 32. If it is stored as w2 [R, S], dw2 = U^T X is returned in the same way.
    struct LokrFusedLayout {
        uint32_t rows = 0;                // rows of cores in a group, 0 = automatic
        uint32_t half = 0;                // slices of Q that are worked on at once: 1, 2, 4 or 8, 0 = automatic
        std::optional<bool> idle = {};  // which cores make U. true: only those of a group that have no columns of S. false or empty: all of them take turns
        auto operator<=>(const LokrFusedLayout&) const = default;
    };
    struct LokrFusedRequest {
        TensorInfo g, x, w1;
        Weight w;
        std::optional<Format> out = {};      // of dX. Empty: fp32 if X is fp32, otherwise bf16
        Fidelity fidelity = Fidelity::missing;  // has to be given
        LokrFusedLayout layout = {};
        auto operator<=>(const LokrFusedRequest&) const = default;
    };

    struct Core {
        uint32_t x, y;  // column and row in the grid of compute cores
        auto operator<=>(const Core&) const = default;
    };
    // Rings of cores for the attention backward. Every ring holds the keys of some heads, and packets of query rows go round it. All rings are equally long, and no core is in two of them. Empty: chosen automatically, for 65 tokens or more.
    struct RingLayout {
        std::vector<std::vector<Core>> rings = {};  // each in the order in which the packets move
        uint32_t rounds = 1;                        // how often every core gives out a packet. Only looked at with rings
        auto operator<=>(const RingLayout&) const = default;
    };
    // The rings that are used if a RingLayout names none: as many as fit, with this many cores each. Unsupported for less than 3 cores or more than the grid has.
    std::vector<std::vector<Core>> rings_of(uint32_t cores, uint32_t columns, uint32_t rows);
    // The gradients dq, dk, dv of softmax(q k^T * scale) v for the gradient g of the output. q and g are [H, L, D], k and v [KV, L, D] with H a multiple of KV: head h uses the keys of head h / (H / KV). D is a multiple of 32.
    // mask: bf16 [1, L], 0 for a key that may be looked at and -1e30 for one that may not. scale: empty is D^-0.5.
    //
    // Precise: everything in fp32, for scores so large that a plain product loses them. The softmax is computed again in a first lap round the ring.
    struct PreciseAttentionRequest {
        TensorInfo g, q, k, v;  // fp32
        std::optional<TensorInfo> mask = {};
        std::optional<Real> scale = {};
        bool both = true;    // every product in two halves, not only the scores
        bool full = true;    // the gradients in fp32, otherwise bf16
        bool check = false;  // also compares the scores of the two laps
        Fidelity fidelity = Fidelity::HiFi4;  // the only one: this kernel is there for its accuracy
        RingLayout layout = {};
        auto operator<=>(const PreciseAttentionRequest&) const = default;
    };
    // Ordinary: bf16 in and out, one lap. It takes the output and lse of the forward, lse[h, i] = log sum_j exp(scale * q_i k_j) over the keys that may be looked at, fp32 [H, L].
    // Both have to come from one forward of the same q, k, v and mask in the same fidelity as this call. Nothing can check that.
    struct OrdinaryAttentionRequest {
        TensorInfo g, q, k, v, out;  // bf16, out like q
        TensorInfo lse;
        std::optional<TensorInfo> mask = {};
        std::optional<Real> scale = {};  // not 0
        Fidelity fidelity = Fidelity::missing;  // has to be given
        // The heads of a token stand side by side: g, q, k, v and out are [1, N, H * D] and lse is [H, N], with N the tokens rounded up to 32. Only the first `tokens` count, and the mask is [1, tokens].
        struct Joined {
            uint32_t heads, tokens;
            auto operator<=>(const Joined&) const = default;
        };
        std::optional<Joined> joined = {};
        RingLayout layout = {};
        auto operator<=>(const OrdinaryAttentionRequest&) const = default;
    };

    using Request = std::variant<
        RetileRequest, AddCastRequest, RotateRequest, ElementwiseRequest, ScaleBwdRequest, SituRequest, NormRotateRequest, TileMapGemmRequest, SumGemmRequest, MultiGemmRequest, MmMixRequest,
        LoraUpBwdRequest, MixRequest, TokenGramRequest, SliceGramRequest, DiagonalsRequest, LokrFusedRequest, PreciseAttentionRequest, OrdinaryAttentionRequest>;
}  // namespace p150a
