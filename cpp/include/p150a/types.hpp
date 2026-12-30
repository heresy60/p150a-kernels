// The words of a request, in standard types only, so that code without the headers of TT-Metal can include them.
#pragma once
#include <compare>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace p150a {
    using Shape = std::vector<uint32_t>;
    // How the values of a tensor are stored. No kernel takes `other`, it stands for everything else that a tensor can be.
    enum class Format : uint8_t { bf16, fp32, bfp8, other };
    // An fp32 value in a request. Two of them are the same if their bits are: a request is a key in the table of plans, and with the usual comparison NaN would find the plan of another value.
    struct Real {
        float value = 0;
        constexpr Real(float v = 0) : value(v) {}
        constexpr operator float() const { return value; }
        friend std::strong_ordering operator<=>(const Real& a, const Real& b) { return std::strong_order(a.value, b.value); }
        friend bool operator==(const Real& a, const Real& b) { return (a <=> b) == 0; }
    };
    // How many digits a product looks at. Only the requests of kernels whose values depend on it have one. It has no default: `missing`, which is what a forgotten one becomes, is a wrong call.
    enum class Fidelity : uint8_t { LoFi, HiFi2, HiFi3, HiFi4, missing };

    // The shape before padding: 63 tokens are 63, although they take as many tiles as 64.
    struct TensorInfo {
        Shape shape;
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
