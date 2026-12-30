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
        std::string name;                         // the program. Two plans with the same name may have outputs of different shapes
        std::string text;                         // how the work is laid out, for people
        std::vector<TensorInfo> inputs, outputs;  // the tensors of a call, in this order
        Program build;
    };

    // Throws Unsupported or BadCall. The same request for the same card is planned once, and a refusal is remembered too. Safe to call from several threads.
    std::shared_ptr<const Plan> plan(const RetileRequest& request, const Card& card);
}  // namespace p150a
