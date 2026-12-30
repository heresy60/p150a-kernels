#include "p150a/checks.hpp"

#include <algorithm>
#include <array>

namespace p150a {
    void unsupported(const std::string& why) { throw Unsupported("p150a_kernels: " + why); }
    void bad_call(const std::string& why) { throw BadCall("p150a_kernels: " + why); }

    uint64_t times(uint64_t a, uint64_t b) {
        uint64_t c;
        return __builtin_mul_overflow(a, b, &c) ? UINT64_MAX : c;
    }
    uint64_t plus(uint64_t a, uint64_t b) {
        uint64_t c;
        return __builtin_add_overflow(a, b, &c) ? UINT64_MAX : c;
    }
    uint64_t elements(const Shape& shape) {
        if (std::find(shape.begin(), shape.end(), 0u) != shape.end()) return 0;  // also behind a product that did not fit
        uint64_t n = 1;
        for (const uint32_t v : shape) n = times(n, v);
        return n;
    }
    uint64_t rows_of(const Shape& shape) {
        uint64_t n = 1;
        for (size_t i = 0; i + 1 < shape.size(); ++i) n = times(n, i + 2 < shape.size() ? shape[i] : (uint64_t{shape[i]} + 31) / 32);
        return n;
    }
    uint64_t pages_of(const Shape& shape) { return shape.empty() ? 1 : times(rows_of(shape), (uint64_t{shape.back()} + 31) / 32); }
    void check_pages(const std::vector<TensorInfo>& tensors) {
        for (const auto& t : tensors) if (pages_of(t.shape) > UINT32_MAX) unsupported("a tensor of " + shape_text(t.shape) + " has more than 2^32 - 1 tiles");
    }
    uint32_t tiles_across(uint64_t n) {
        const uint64_t tiles = n / 32 + (n % 32 != 0);
        if (tiles > UINT32_MAX) unsupported("a size of " + std::to_string(n) + " is too large");
        return static_cast<uint32_t>(tiles);
    }
    uint32_t tile_total(uint64_t tiles) {
        if (!tiles || tiles > UINT32_MAX) unsupported("the tile count is zero or does not fit into 32 bits");
        return static_cast<uint32_t>(tiles);
    }
    std::string shape_text(const Shape& shape) {
        std::string out = "(";
        for (const uint32_t v : shape) out += (out.size() > 1 ? ", " : "") + std::to_string(v);
        return out + ")";
    }
    bool whole_tiles(const Shape& shape, uint32_t width) { return shape.size() > 1 && shape.end()[-1] % width == 0 && shape.end()[-2] % 32 == 0; }
    bool is_vector(const Shape& shape, uint32_t width) { return !shape.empty() && shape.back() == width && elements(shape) == width; }

    namespace {
        constexpr std::array fidelities = {"LoFi", "HiFi2", "HiFi3", "HiFi4"};
        enum class Why : uint8_t {
            tested,        // tests/card compares it with fp64 and with the stock operations
            inaccurate,    // measured: more than four times the error of HiFi2
            not_measured,  // it may be as good, but nobody compared it with fp64
            pointless      // the precise attention exists for its accuracy, and that is lost with the digits
        };
        struct Group {
            const char* name;
            std::array<Why, 4> why;  // LoFi, HiFi2, HiFi3, HiFi4
        };
        // None is refused because the stock operations of a backend give other bits there. That would belong to the backend
        constexpr std::array<Group, 5> groups = {{
            {"gemm", {Why::inaccurate, Why::tested, Why::tested, Why::tested}},
            {"lora", {Why::inaccurate, Why::tested, Why::not_measured, Why::tested}},
            {"lokr", {Why::inaccurate, Why::tested, Why::not_measured, Why::tested}},
            {"attention", {Why::not_measured, Why::tested, Why::tested, Why::not_measured}},
            {"precise attention", {Why::pointless, Why::pointless, Why::pointless, Why::tested}},
        }};
    }  // namespace

    Tested tested_group(const std::string& name) {
        const auto at = std::find_if(groups.begin(), groups.end(), [&](const Group& g) { return name == g.name; });
        if (at == groups.end()) bad_call("unknown group of kernels " + name);
        return Tested(at - groups.begin());
    }

    void check_fidelity(Tested kernels, Fidelity fidelity) {
        if (fidelity == Fidelity::missing) bad_call("no fidelity was given");
        if (fidelity > Fidelity::HiFi4) bad_call("unknown fidelity");
        if (size_t(kernels) >= groups.size()) bad_call("unknown group of kernels");
        const auto& group = groups[size_t(kernels)];
        if (group.why[size_t(fidelity)] == Why::tested) return;
        std::string good;
        for (size_t i = 0; i < fidelities.size(); ++i) if (group.why[i] == Why::tested) good += (good.empty() ? "" : " and ") + std::string(fidelities[i]);
        unsupported(std::string(group.name) + " is " + (group.why[size_t(fidelity)] == Why::inaccurate ? "too inaccurate" : "not tested") + " in " + fidelities[size_t(fidelity)] + ", only in " + good);
    }
}  // namespace p150a
