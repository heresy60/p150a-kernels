// Runs a plan with TT-NN alone (ttnn::generic_op). The tensors lie on one card in 32x32 tiles, interleaved in DRAM.
#pragma once
#include "plan.hpp"

namespace p150a {
    // Starts the plan and returns its outputs, new tensors in the order of plan.outputs. Like every TT-NN operation it does not wait for the card.
    // BadCall, before anything is started, if the inputs or the card are not those of the plan.
    std::vector<ttnn::Tensor> run(const Plan& plan, const std::vector<ttnn::Tensor>& inputs);

    // Unsupported if the format is none of bf16, fp32 and bfp8. BadCall for an empty tensor.
    TensorInfo info_of(const ttnn::Tensor& t);
    // The open card with the measured budget of its chip. Unsupported for a chip that nobody has measured: fill in Card yourself then.
    Card card_of(tt::tt_metal::distributed::MeshDevice& device);
    // The card that holds t. BadCall if t is on the host or was released.
    Card card_of(const ttnn::Tensor& t);

    // One function per kernel: request, plan and run in one call.
    ttnn::Tensor retile(const ttnn::Tensor& x, const std::vector<uint32_t>& sizes, Format out);
}  // namespace p150a
