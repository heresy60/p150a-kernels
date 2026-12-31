// Runs a plan with TT-NN alone (ttnn::generic_op). The tensors lie on one card in 32x32 tiles, interleaved in DRAM.
#pragma once
#include "plan.hpp"

namespace p150a {
    // Starts the plan and returns its outputs, new tensors in the order of plan.outputs. Like every TT-NN operation it does not wait for the card.
    // BadCall, before anything is started, if the inputs or the card are not those of the plan.
    std::vector<ttnn::Tensor> run(const Plan& plan, const std::vector<ttnn::Tensor>& inputs);

    // BadCall for an empty tensor.
    TensorInfo info_of(const ttnn::Tensor& t);
    // The open card with the measured budget of its chip. Unsupported for a chip that nobody has measured: fill in Card yourself then.
    Card card_of(tt::tt_metal::distributed::MeshDevice& device);
    // The card that holds t. BadCall if t is on the host or was released.
    Card card_of(const ttnn::Tensor& t);

    // One function per kernel: request, plan and run in one call.
    ttnn::Tensor retile(const ttnn::Tensor& x, const Shape& sizes, Format out);
    ttnn::Tensor add_cast(const ttnn::Tensor& y, const ttnn::Tensor& d);
    ttnn::Tensor rotate(const ttnn::Tensor& x, const ttnn::Tensor& cos, const ttnn::Tensor& sin, const Shape& sizes);
    // The outputs that were asked for, in their order
    std::vector<ttnn::Tensor> elementwise(Elementwise formula, const std::vector<ttnn::Tensor>& inputs, const std::vector<ttnn::Tensor>& vectors = {}, bool first = true, bool second = true);
    // d * a, sum of d * z, and with shift the sum of d
    std::vector<ttnn::Tensor> scale_bwd(const ttnn::Tensor& d, const ttnn::Tensor& z, const ttnn::Tensor& a, bool shift);
    ttnn::Tensor situ(const ttnn::Tensor& x, float up = 25, float gate = 4);
    ttnn::Tensor situ_bwd(const ttnn::Tensor& d, const ttnn::Tensor& x, float up = 25, float gate = 4);
    ttnn::Tensor norm_rotate(const ttnn::Tensor& x, const ttnn::Tensor& weight, const ttnn::Tensor& cos, const ttnn::Tensor& sin, float eps = 1e-6f);
    ttnn::Tensor norm_rotate_bwd(const ttnn::Tensor& d, const ttnn::Tensor& x, const ttnn::Tensor& weight, const ttnn::Tensor& cos, const ttnn::Tensor& sin, float eps = 1e-6f);

    // Matrix products, see the requests of the same kernels. A [K, N] matrix, or with `turned` its transpose [N, K], read as it is stored
    struct Matrix {
        ttnn::Tensor stored;
        bool turned = false;
    };
    struct Summand {
        ttnn::Tensor x;
        Matrix w;
        std::optional<Format> round = {};
        uint32_t kb = 0;
    };
    ttnn::Tensor tile_map_gemm(const std::vector<ttnn::Tensor>& xs, const Matrix& w, const GemmOptions& options, TileMap map = TileMap::concat, const std::vector<uint32_t>& order = {});
    ttnn::Tensor sum_gemm(const std::vector<Summand>& products, const GemmOptions& options, bool direct = false);
    std::vector<ttnn::Tensor> multi_gemm(const ttnn::Tensor& x, const std::vector<Matrix>& ws, const GemmOptions& options);
    // The output and, with save_z, Z
    std::vector<ttnn::Tensor> mm_mix(
        const ttnn::Tensor& x, const Matrix& w, const std::optional<ttnn::Tensor>& w1, uint32_t q, const Shape& sizes, const GemmOptions& options, bool flip = false, bool save_z = false, const std::optional<ttnn::Tensor>& addend = {}
    );

    // dH and dB, which is stored like B
    std::vector<ttnn::Tensor> lora_up_bwd(const ttnn::Tensor& g, const ttnn::Tensor& h, const Matrix& b, Fidelity fidelity, uint32_t block = 0);
    // The same in two programs, for a rank above 256 or when lora_up_bwd does not fit in L1: dH, and dB always as [R, N], also if B is stored turned. R a multiple of 32.
    // dB is computed in HiFi4 whatever the fidelity, which is that of dH: in HiFi2 this order of the operands has 1.4 times the error of lora_up_bwd.
    std::vector<ttnn::Tensor> lora_up_bwd_separate(const ttnn::Tensor& g, const ttnn::Tensor& h, const Matrix& b, Fidelity fidelity);
    ttnn::Tensor mix(const ttnn::Tensor& x, const ttnn::Tensor& w1, Fidelity fidelity, SliceLayout slices, bool flip = false, const std::optional<Shape>& sizes = {}, Format out = Format::fp32);
    ttnn::Tensor token_gram(const ttnn::Tensor& a, const ttnn::Tensor& b, uint32_t m, uint32_t n, const GramOptions& options, Format out = Format::fp32);
    ttnn::Tensor slice_gram(const ttnn::Tensor& g, const ttnn::Tensor& z, uint32_t p, uint32_t q, uint32_t r, const GramOptions& options);
    // The gradient of w1 from the result of slice_gram, see DiagonalsRequest
    ttnn::Tensor diagonals(const ttnn::Tensor& tiles, float scale = 1);
    // dX and dw, which is stored like w
    std::vector<ttnn::Tensor> lokr_fused(
        const ttnn::Tensor& g, const ttnn::Tensor& x, const ttnn::Tensor& w1, const Matrix& w, Fidelity fidelity, std::optional<Format> out = {}, const LokrFusedLayout& layout = {}
    );

    // dq, dk, dv
    struct AttentionInputs {
        ttnn::Tensor g, q, k, v;
        std::optional<ttnn::Tensor> mask = {};
        std::optional<float> scale = {};
    };
    std::vector<ttnn::Tensor> precise_attention_bwd(const AttentionInputs& in, bool both = true, bool full = true, const RingLayout& layout = {});
    std::vector<ttnn::Tensor> ordinary_attention_bwd(
        const AttentionInputs& in, const ttnn::Tensor& out, const ttnn::Tensor& lse, Fidelity fidelity, const std::optional<OrdinaryAttentionRequest::Joined>& joined = {}, const RingLayout& layout = {}
    );
}  // namespace p150a
