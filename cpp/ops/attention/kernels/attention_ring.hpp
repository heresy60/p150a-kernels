// What the three kernels of the ring attention backward agree on: buffers, arguments and the order of the steps. The order was checked with a model of these steps on the CPU.
// A ring of C cores holds the keys, core k the key tiles keys.count(k). Packets of query rows start on different cores and move one core per step. Lap 0 collects the row
// statistics (maximum, sum of P, sum of P T), lap 1 makes P and D from them and the three gradients.
// ONE_LAP: the statistics come from the forward (its output and its lse), so there is only the second lap. q, g, k and v then have EXTRA more tiles per row of tiles. What is added to a row
// of scores and of g v^T stands in the extra tiles of q and g, and those of k and v pick it for the keys it belongs to: the matrix product adds it on the way. The matrix unit adds 16 products at once
// and keeps about 11 bits of that sum, so the parts of one number never stand in the same half of a tile.
#pragma once
#include <cstdint>

namespace ring {
    // Buffers of the packets have two slots, slot s % 2 for step s, and are addressed by index: nothing is ever pushed to them. IN is the only view of a buffer that a copy reads in full fp32.
    enum Cb : uint32_t {
        Q_IN = 0,                        // the same memory as Q
        Q = 1, Q_HI = 2, Q_LO = 3,       // fp32, bf16, fp32: Q = Q_HI + Q_LO
        G_HI = 4, G_LO = 5,              // bf16
        Q_HI_T = 6, Q_LO_T = 7, G_HI_T = 8, G_LO_T = 9,  // bf16, transposed: tile (d, row) at d * rows + row
        STATS = 10, DQ = 11,             // fp32: one tile per row tile, and the running dq
        LOCAL = 12,                      // this core's statistics of the packet before they are merged
        K_HI = 13, K_LO = 14, V_HI = 15, V_LO = 17,      // bf16, fp32, bf16, bf16
        OUT = 16,                        // FIFO: dq of finished packets, then dk and dv of a finished head
        P = 18, D = 19, DK_T = 20, DV_T = 21,            // fp32. With two laps P is bf16 and holds two tables, P rounded to bf16 and after it the rest
        MASK = 22, G_IN = 23, KV_IN = 24,                // bf16, fp32, fp32 FIFO
        FENCE = 25, ARRIVED = 26, LATE = 27, READY = 28, SUMMED = 29, RELEASED = 30,  // tokens
        CHECK = 31,                      // FIFO of scores, only with CHECK_LAPS
        LSE = LOCAL, FORWARD = G_IN,     // ONE_LAP uses two of the numbers for: lse spread over the row (fp32), the output of the forward (bf16)
    };
    enum Semaphore : uint32_t { EARLY_SEM, LATE_SEM, CREDIT_SEM };
#ifdef ONE_LAP
    constexpr uint32_t LAPS = 1;
#else
    constexpr uint32_t LAPS = 2;
#endif

    constexpr uint32_t EXTRA = 2;

    struct Split {  // n things over `parts`, the first ones get one more
        uint32_t n, parts;
        uint32_t count(uint32_t i) const { return n / parts + (i < n % parts ? 1 : 0); }
        uint32_t start(uint32_t i) const { return i * (n / parts) + (i < n % parts ? i : n % parts); }
    };

    struct Plan {
        uint32_t address[10];            // g q k v dq dk dv mask, output and lse of the forward
        uint32_t length, width, cores, rounds, share, most_rows, most_keys, both, masked;
        uint32_t joined;                 // K/V heads of the tensors if the heads of a token stand side by side, [tokens, heads * width]; 0 if head follows head, [heads, tokens, width]
        uint32_t me, next, back, head, heads;            // of this core: place in the ring, neighbours (x << 16 | y), first K/V head, how many
        Split keys, rows;

        template <typename Common, typename Own>
        static Plan read(Common common, Own own) {
            Plan p;
            uint32_t at = 0;
            for (uint32_t& a : p.address) a = common(at++);
            for (uint32_t* v : {&p.length, &p.width, &p.cores, &p.rounds, &p.share, &p.most_rows, &p.most_keys, &p.both, &p.masked, &p.joined}) *v = common(at++);
            at = 0;
            for (uint32_t* v : {&p.me, &p.next, &p.back, &p.head, &p.heads}) *v = own(at++);
            p.keys = {p.tiles(), p.cores}, p.rows = {p.tiles(), p.cores * p.rounds};
            return p;
        }
        uint32_t tiles() const { return (length + 31) / 32; }
        uint32_t stride() const { return width + (LAPS == 1 ? EXTRA : 0); }  // tiles per row in Q_HI, G_HI, K_HI and V_HI
        // First tile of a head in a row of tiles, and how far the next row is. per: heads of this tensor per K/V head
        uint32_t page(uint32_t head, uint32_t row, uint32_t per) const { return (joined ? row * joined * per + head : head * tiles() + row) * width; }
        uint32_t row_step(uint32_t per) const { return joined ? joined * per * width : width; }
        uint32_t my_keys() const { return keys.count(me); }
        uint32_t last_key_tile() const { return length % 32 && me == cores - 1 ? my_keys() - 1 : ~0u; }   // the tile with places that are no keys
        uint32_t head_steps() const { return cores * LAPS * rounds; }
        uint32_t steps() const { return head_steps() * share * heads; }
        uint32_t packet_at(uint32_t round, uint32_t turn) const { return round * cores + (me + cores - turn) % cores; }
    };

    struct Step {
        uint32_t s, slot, q, round, lap, turn, packet, rows;  // q: Q head counted from the first one of this ring
        bool home, last, head_begins, head_ends;              // comes from DRAM, dq complete afterwards, first and last step of a K/V head
        bool collects;                                        // the lap that only makes the statistics
        Step(const Plan& p, uint32_t s) : s(s), slot(s % 2) {
            const uint32_t in_head = s % p.head_steps(), in_round = in_head % (p.cores * LAPS), per_kv = p.head_steps() * p.share;
            q = s / p.head_steps(), round = in_head / (p.cores * LAPS), lap = in_round / p.cores, turn = in_round % p.cores;
            packet = p.packet_at(round, turn), rows = p.rows.count(packet);
            collects = lap + 1 < LAPS, home = in_round == 0, last = in_round == p.cores * LAPS - 1;
            head_begins = s % per_kv == 0, head_ends = (s + 1) % per_kv == 0;
        }
    };
}  // namespace ring
