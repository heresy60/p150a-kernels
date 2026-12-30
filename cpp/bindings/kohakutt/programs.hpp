// What torch_ops.cpp needs of the device side. Standard types only: headers of TT-Metal and of torch never meet in one file.
#pragma once
#include <string>

#include "p150a/requests.hpp"

namespace p150a {
    // The open card: chip and grid from the device, the measured budget of the chip.
    Card open_card();
    // Plans the request, registers the program with Kohaku-TT the first time, and returns its name there. Throws Unsupported or BadCall.
    std::string prepare(const RetileRequest& request, const Card& card);
    // Name and layout of the plan, as text. Needs no card.
    std::string describe(const RetileRequest& request, const Card& card);
}  // namespace p150a
