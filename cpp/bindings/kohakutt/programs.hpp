// What torch_ops.cpp needs of the device side. Standard types only: headers of TT-Metal and of torch never meet in one file.
#pragma once
#include <string>
#include <vector>

#include "p150a/requests.hpp"

namespace p150a {
    // A plan without its program
    struct Planned {
        std::string name, text, tuning;
        std::vector<TensorInfo> inputs, outputs;
    };
    // The card that Kohaku-TT has open, with the measured budget of its chip.
    Card open_card();
    // The plan of a request for a card that need not exist. Throws Unsupported or BadCall.
    Planned describe(const Request& request, const Card& card);
    // The same for the open card. Registers the program with Kohaku-TT the first time.
    Planned prepare(const Request& request);
}  // namespace p150a
