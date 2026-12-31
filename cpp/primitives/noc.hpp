// SPDX-License-Identifier: Apache-2.0
//
// The order of ready, data and valid is that of Kohaku-TT 0.1.0 (https://github.com/KohakuBlueleaf/Kohaku-TT), aten/matmul/ktt_gemm/a_writer.cpp and w_reader.cpp, Apache License 2.0. The original
// files have no copyright line. The linked transfer and the barriers are this project's, see LICENSE and NOTICE.

// Multicasts: one core sends a block to the others of its row, column or group. The only place that writes one, because a wrong order can stop the NoC (docs/architecture.md, "Multicasts").
#pragma once
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"

namespace p150a {
    FORCE_INLINE volatile tt_l1_ptr uint32_t* word(uint32_t a) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    }

    // The receiving cores: two corners in the order of the NoC in use, and their number without the sender
    struct Receivers {
        uint32_t x0, y0, x1, y1, count;
    };

    // Writes `bytes` from `from` to the address `to` of every receiver and then VALID to their semaphore `valid`, whose copy in this core has to hold VALID.
    // The caller makes sure that its earlier multicast has arrived everywhere (noc_async_write_barrier): one that is not linked to the one before may only start then, otherwise the NoC can hang (hardware bug).
    // Until that barrier the source and `valid` stay untouched.
    FORCE_INLINE void multicast(const Receivers& r, uint32_t from, uint32_t to, uint32_t bytes, uint32_t valid) {
        noc_async_write_multicast(from, get_noc_multicast_addr(r.x0, r.y0, r.x1, r.y1, to), bytes, r.count, true);  // linked: data and signal reserve the path once
        noc_async_writes_flushed();  // the data leaves this core before the signal does
        noc_semaphore_set_multicast(valid, get_noc_multicast_addr(r.x0, r.y0, r.x1, r.y1, valid), r.count);
    }

    // One block for a whole row or column of cores, at the same address in all of them: the sender waits until every receiver has asked for it.
    FORCE_INLINE void send_block(const Receivers& r, uint32_t at, uint32_t bytes, uint32_t ready, uint32_t valid) {
        if (r.count > 0) {
            noc_semaphore_wait(word(ready), r.count);
            noc_semaphore_set(word(ready), 0);
            noc_async_write_barrier();
            multicast(r, at, at, bytes, valid);
        }
    }
    FORCE_INLINE void receive_block(uint32_t sender_x, uint32_t sender_y, uint32_t ready, uint32_t valid) {
        noc_semaphore_set(word(valid), INVALID);
        noc_semaphore_inc(get_noc_addr(sender_x, sender_y, ready), 1);
        noc_semaphore_wait(word(valid), VALID);
    }
}  // namespace p150a
