#include "rings.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <tuple>

#include "p150a/checks.hpp"

namespace p150a {
    namespace {
        Ring snake(uint32_t gx, uint32_t gy) {
            Ring out;
            for (uint32_t y = 0; y < gy; ++y) for (uint32_t x = 0; x < gx; ++x) out.push_back({y % 2 ? gx - 1 - x : x, y});
            return out;
        }

        // Pieces of one snake over the grid, folded: 1, 3, 5, ... 6, 4, 2, so that no step is longer than two places
        std::vector<Ring> strips(uint32_t cores, uint32_t gx, uint32_t gy) {
            const Ring line = snake(gx, gy);
            std::vector<Ring> out;
            for (size_t from = 0; from + cores <= line.size(); from += cores) {
                Ring ring;
                for (uint32_t i = 0; i < cores; i += 2) ring.push_back(line[from + i]);
                for (uint32_t i = cores / 2; i-- > 0;) ring.push_back(line[from + 2 * i + 1]);
                out.push_back(ring);
            }
            return out;
        }

        // A closed walk over w x h cores with steps of one place. Empty if there is none
        Ring rectangle(uint32_t w, uint32_t h) {
            if (std::min(w, h) < 2 || w * h % 2) return {};
            if (h % 2) {
                Ring out = rectangle(h, w);
                for (auto& c : out) std::swap(c.x, c.y);
                return out;
            }
            Ring out;
            for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x + 1 < w; ++x) out.push_back({1 + (y % 2 ? w - 2 - x : x), y});
            for (uint32_t y = h; y-- > 0;) out.push_back({0, y});
            return out;
        }

        // As many w x h loops as fit, side by side
        std::vector<Ring> rectangles(uint32_t cores, uint32_t gx, uint32_t gy) {
            std::vector<Ring> best;
            for (uint32_t h = 2; h <= gy; ++h) {
                const uint32_t w = cores / h;
                if (cores % h || w < 2 || w > gx) continue;
                const Ring loop = rectangle(w, h);
                if (loop.empty()) continue;
                std::vector<Ring> tiled;
                for (uint32_t j = 0; j < gy / h; ++j) {
                    for (uint32_t i = 0; i < gx / w; ++i) {
                        Ring ring = loop;
                        for (auto& c : ring) c.x += i * w, c.y += j * h;
                        tiled.push_back(ring);
                    }
                }
                if (tiled.size() > best.size()) best = tiled;  // the first of several with as many
            }
            return best;
        }

        // A closed walk with steps of one place through all cells. Empty if there is none, or none was found
        Ring loop_over(const std::set<Core>& cells) {
            std::map<Core, Ring> near;
            size_t odd = 0, fewest = 4;
            for (const auto& c : cells) {
                odd += (c.x + c.y) % 2;
                auto& list = near[c];
                for (const Core n : {Core{c.x + 1, c.y}, {c.x, c.y + 1}, {c.x - 1, c.y}, {c.x, c.y - 1}}) if (cells.count(n)) list.push_back(n);  // 0 - 1 is no cell
                fewest = std::min(fewest, list.size());
            }
            if (odd * 2 != cells.size() || fewest < 2) return {};
            Ring walk{*cells.begin()};
            std::set<Core> seen{walk[0]};
            int left = 300000;
            const std::function<bool()> go = [&] {
                --left;
                const Ring& here = near[walk.back()];
                if (walk.size() == cells.size()) return std::find(here.begin(), here.end(), walk[0]) != here.end();
                if (left < 0) return false;
                std::vector<std::pair<size_t, Core>> next;  // first the one with the fewest ways out
                for (const auto& n : here) {
                    if (!seen.count(n)) next.emplace_back(std::count_if(near[n].begin(), near[n].end(), [&](const Core& m) { return !seen.count(m); }), n);
                }
                std::stable_sort(next.begin(), next.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [ways, n] : next) {
                    walk.push_back(n), seen.insert(n);
                    if (go()) return true;
                    seen.erase(n), walk.pop_back();
                }
                return false;
            };
            return go() ? walk : Ring{};
        }

        // Four loops: each half of the grid is cut between two rings by a staircase, the spare cores stay in the middle
        std::vector<Ring> quarters(uint32_t cores, uint32_t gx, uint32_t gy) {
            const uint32_t h = gy / 2, low = gx / 2 - 1, choices = 4;
            uint32_t all = 1;
            for (uint32_t y = 0; y < h; ++y) all *= choices;
            const auto stairs = [&](uint32_t number) {  // one place per row, the last row counts fastest
                std::vector<uint32_t> at(h);
                for (uint32_t y = h; y-- > 0; number /= choices) at[y] = low + number % choices;
                return at;
            };
            const auto total = [](const std::vector<uint32_t>& v) { uint32_t n = 0; for (const auto x : v) n += x; return n; };
            for (uint32_t i = 0; i < all; ++i) {
                const auto cut = stairs(i);
                if (total(cut) != cores) continue;
                std::set<Core> cells;
                for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < cut[y]; ++x) cells.insert({x, y});
                const Ring left = loop_over(cells);
                if (left.empty()) continue;
                for (uint32_t j = 0; j < all; ++j) {
                    const auto start = stairs(j);
                    if (gx * h - total(start) != cores || !std::equal(start.begin(), start.end(), cut.begin(), std::greater_equal<>())) continue;
                    cells.clear();
                    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = start[y]; x < gx; ++x) cells.insert({x, y});
                    const Ring right = loop_over(cells);
                    if (right.empty()) continue;
                    std::vector<Ring> out;
                    for (const uint32_t down : {0u, h}) for (Ring ring : {left, right}) {
                        for (auto& c : ring) c.y += down;
                        out.push_back(ring);
                    }
                    return out;
                }
            }
            return {};
        }
    }  // namespace

    // Loops of one-place steps where they use as many rings as the snake's pieces would, else folded pieces
    std::vector<std::vector<Core>> rings_of(uint32_t cores, uint32_t columns, uint32_t rows) {
        if (cores < 3 || uint64_t{columns} * rows < cores || uint64_t{columns} * rows > 1u << 16) unsupported("no rings of " + std::to_string(cores) + " cores on " + std::to_string(columns) + "x" + std::to_string(rows));
        auto loops = rectangles(cores, columns, rows);
        if (loops.size() == columns * rows / cores) return loops;
        if (cores == 26 && columns == 11 && rows == 10) {
            static const auto found = quarters(cores, columns, rows);
            if (!found.empty()) return found;
        }
        return strips(cores, columns, rows);
    }

    std::vector<RingPlan> ring_plans(uint32_t tiles, uint32_t heads, uint32_t share, bool pairs, uint32_t columns, uint32_t rows) {
        std::vector<std::tuple<uint64_t, uint32_t, uint32_t>> found;  // cost, rounds, cores: also the order of equal costs
        const uint32_t grid = columns * rows, most = 4;
        for (uint32_t cores = 3; cores <= std::min(grid, tiles); ++cores) {
            const uint64_t keys = (tiles + cores - 1) / cores, rings = grid / cores, per_ring = (heads + rings - 1) / rings * share;
            for (uint32_t rounds = 1; rounds <= std::min(most, tiles / cores); ++rounds) {
                const uint32_t packets = cores * rounds;
                uint64_t busy = 0;
                for (uint32_t r = 0; r < rounds; ++r) {
                    const uint32_t n = tiles / packets + (r * cores < tiles % packets);
                    busy += pairs ? (n + 1) / 2 * 2 : n;
                }
                found.emplace_back(per_ring * keys * cores * busy, rounds, cores);
            }
        }
        std::sort(found.begin(), found.end());
        std::vector<RingPlan> out;
        for (const auto& [cost, rounds, cores] : found) out.push_back({cores, rounds});
        return out;
    }
}  // namespace p150a
