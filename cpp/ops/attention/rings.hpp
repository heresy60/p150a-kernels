// Which cores form the rings of the attention backward, and in which order the packets visit them. Pure functions, no device. The order decides the order of the sums, and with it the last digits of the gradients.
#pragma once
#include "p150a/requests.hpp"

namespace p150a {
    using Ring = std::vector<Core>;
    struct RingPlan {
        uint32_t cores, rounds;  // cores per ring, and how often every core gives out a packet
    };
    // From the best to the worst. heads: K/V heads. The cost is the number of score tiles of the busiest core: its keys, times the rows of the largest packet of every step, because the ring moves in step.
    // pairs: the kernel takes two rows at a time, so an odd one costs as much as two
    std::vector<RingPlan> ring_plans(uint32_t tiles, uint32_t heads, uint32_t share, bool pairs, uint32_t columns, uint32_t rows);
}  // namespace p150a
