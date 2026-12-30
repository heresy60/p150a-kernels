#include "measured.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>

namespace p150a {
    namespace {
        constexpr Measured table[] = {
#include "measured_layouts.hpp"
        };

        // Reads the numbers of a key one after the other
        struct Numbers {
            std::string_view rest;
            constexpr uint64_t next() {
                uint64_t v = 0;
                size_t i = 0;
                for (; i < rest.size() && rest[i] != ','; ++i) v = v * 10 + uint64_t(rest[i] - '0');
                rest.remove_prefix(std::min(i + 1, rest.size()));
                return v;
            }
            constexpr void skip(uint64_t n) { for (; n; --n) next(); }
        };
        constexpr std::string_view numbers(std::string_view key) { return key.substr(key.find('|') + 1); }

        // A layout may only change the time. If K blocks were left to the automatic rule in an entry, another layout could get other ones, and with them other last digits
        constexpr bool whole(const Measured& m) {
            for (const auto v : m.plan) if (!v) return false;
            Numbers n{numbers(m.key)};
            n.skip(14);
            n.skip(n.next());  // the outputs
            for (uint64_t products = n.next(); products; --products) {
                n.skip(2);
                if (!n.next()) return false;  // kb
                n.skip(6);
                n.skip(n.next()), n.skip(n.next());  // the widths and the table of K
            }
            return true;
        }
        static_assert(std::all_of(std::begin(table), std::end(table), whole), "a measured layout has an empty place, or was measured without a kb");

        constexpr int rows = 3;  // place of M in the numbers
        // The key without M, and M
        std::pair<std::string, uint64_t> split(std::string_view key) {
            const auto all = numbers(key);
            Numbers n{all};
            n.skip(rows);
            const size_t at = all.size() - n.rest.size();
            const uint64_t m = n.next();
            return {std::string(key.substr(0, key.size() - all.size() + at)) + std::string(n.rest), m};
        }
    }  // namespace

    Found measured(const std::string& chip, const std::string& key) {
        for (const auto& m : table) if (m.chip == chip && m.key == key) return {&m, true};
        const auto [same, rows] = split(key);
        const auto far = [&](const Measured& m) { const auto v = split(m.key).second; return v > rows ? v - rows : rows - v; };
        const Measured* best = nullptr;
        for (const auto& m : table) {
            if (m.chip != chip || split(m.key).first != same) continue;
            if (!best || std::tuple(far(m), m.key) < std::tuple(far(*best), best->key)) best = &m;
        }
        return {best, false};
    }
}  // namespace p150a
