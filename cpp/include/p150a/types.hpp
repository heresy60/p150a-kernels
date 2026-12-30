// The words of a request, in standard types only, so that code without the headers of TT-Metal can include them.
#pragma once
#include <compare>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace p150a {
    enum class Format : uint8_t { bf16, fp32, bfp8 };

    // The shape before padding: 63 tokens are 63, although they take as many tiles as 64.
    struct TensorInfo {
        std::vector<uint32_t> shape;
        Format format = Format::bf16;
        auto operator<=>(const TensorInfo&) const = default;
    };

    // The card a plan is made for. budget: bytes of L1 per core that the circular buffers of one program may take.
    struct Card {
        std::string chip;
        uint32_t columns = 0, rows = 0, budget = 0;
        auto operator<=>(const Card&) const = default;
    };

    // A right call that the kernel cannot take, for example because of its size. The caller may compute it in another way.
    struct Unsupported : std::invalid_argument {
        using std::invalid_argument::invalid_argument;
    };
    // A wrong call. Another way would only hide the mistake.
    struct BadCall : std::invalid_argument {
        using std::invalid_argument::invalid_argument;
    };

    // The measured budget of a chip. Unsupported for a chip that nobody has measured: give Card a budget then.
    inline uint32_t budget_for(const std::string& chip) {
        if (chip == "blackhole") {
            return 1343488;  // still fits with Ethernet dispatch
        }
        throw Unsupported("p150a_kernels: no measured L1 budget for the chip " + chip + ". Set Card::budget");
    }
}  // namespace p150a
