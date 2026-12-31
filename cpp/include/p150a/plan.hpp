// From a request to a plan: a checked program that can be run with TT-NN (run.hpp) or by the queue of a framework. No device is needed to make one.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/program_descriptors.hpp>

#include "requests.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace p150a {
    // Takes the tensors of a call, inputs then outputs.
    using Program = std::function<tt::tt_metal::ProgramDescriptor(const std::vector<ttnn::Tensor>&)>;

    struct Plan {
        Card card;
        std::string name;                         // the program on this card: with another grid or budget the same name can stand for another one. Two plans with the same name may have outputs of different shapes
        std::string text;                         // how the work is laid out, for people
        std::vector<TensorInfo> inputs, outputs;  // the tensors of a call, in this order
        Program build;
        std::string tuning;  // matrix products: the key of this product in the table of measured layouts (configs/hardware), whatever its layout is
    };

    // Throws Unsupported or BadCall. The same request for the same card is planned once, and a refusal is remembered too. Safe to call from several threads.
    std::shared_ptr<const Plan> plan(const RetileRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const AddCastRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const RotateRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const ElementwiseRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const ScaleBwdRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const SituRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const NormRotateRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const TileMapGemmRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const SumGemmRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const MultiGemmRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const MmMixRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const LoraUpBwdRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const MixRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const TokenGramRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const SliceGramRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const DiagonalsRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const LokrFusedRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const PreciseAttentionRequest& request, const Card& card);
    std::shared_ptr<const Plan> plan(const OrdinaryAttentionRequest& request, const Card& card);
}  // namespace p150a
