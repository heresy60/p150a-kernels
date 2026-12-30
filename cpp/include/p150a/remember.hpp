// Keeps the plan, or the refusal, of every request. The key is the whole request and the card, not the configuration of the program: two requests with outputs of different shapes can have the same one.
#pragma once
#include <map>
#include <mutex>
#include <variant>

#include "plan.hpp"

namespace p150a {
    template <class Request>
    std::shared_ptr<const Plan> remembered(const Request& request, const Card& card, Plan (*make)(const Request&, const Card&)) {
        if (!card.columns || !card.rows || !card.budget) throw BadCall("p150a_kernels: Card needs columns, rows and a budget, not " + std::to_string(card.columns) + ", " + std::to_string(card.rows) + " and " + std::to_string(card.budget));
        if (uint64_t{card.columns} * card.rows > UINT16_MAX) throw BadCall("p150a_kernels: Card has " + std::to_string(card.columns) + "x" + std::to_string(card.rows) + " cores. The planners count up to 65535");
        struct Refusal {
            bool wrong_call;
            std::string why;
        };
        static std::mutex mutex;
        static std::map<std::pair<Request, Card>, std::variant<std::shared_ptr<const Plan>, Refusal>> known;
        std::lock_guard lock(mutex);
        auto at = known.find({request, card});
        if (at == known.end()) {
            std::variant<std::shared_ptr<const Plan>, Refusal> entry;
            try {
                entry = std::make_shared<const Plan>(make(request, card));
            } catch (const BadCall& e) {
                entry = Refusal{true, e.what()};
            } catch (const Unsupported& e) {
                entry = Refusal{false, e.what()};
            }
            at = known.emplace(std::pair{request, card}, std::move(entry)).first;
        }
        if (const auto* refusal = std::get_if<Refusal>(&at->second)) {
            if (refusal->wrong_call) {
                throw BadCall(refusal->why);
            }
            throw Unsupported(refusal->why);
        }
        return std::get<0>(at->second);
    }
}  // namespace p150a
