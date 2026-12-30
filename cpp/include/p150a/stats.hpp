// What was started so far in this process. Standard types only.
#pragma once
#include <string>

namespace p150a {
    // How often each program was built, and its plan. A program that a cache hands out again is not built. JSON.
    std::string stats();
    void reset_stats();
}  // namespace p150a
