// Calls that follow each other without waiting: outputs handed on unread, inputs released early, sizes in turns, the program cache on and off, the card closed and opened again.
// Every value is -1, 0 or 1, so every answer is a whole number that the formats hold exactly.   tests/cpp/run.sh sim|card queue
#include <algorithm>
#include <chrono>

#include "card.hpp"

using namespace p150a;
using namespace test;

namespace {
    constexpr auto bf = Format::bf16, fp = Format::fp32;

    // Y = X W with HiFi4. The numbers are explained at parse() in cpp/ops/gemm/gemm.cpp
    p150a::Plan product(uint32_t rows, uint32_t k, uint32_t columns, Format in, Format out) {
        const auto bytes = [](Format f) { return f == fp ? 4096 : 2048; };
        return plan_of("gemm", {3, 0, 0, rows / 32, 0, 0, 0, 0, 0, 0, 0, 0, -1, bytes(out), 1, columns / 32, 1, 0, k / 32, 0, 0, 0, 0, 0, bytes(in), bytes(in), 1, k / 32, 0},
            {{{rows, k}, in}, {{k, columns}, in}}, {{{rows, columns}, out}});
    }

    struct Read { std::string name; ttnn::Tensor got; Mat want; };

    // Reads everything at the end, in one check per kind of result
    void read_all(const std::string& name, const std::vector<Read>& all) {
        size_t wrong = 0, values = 0, bad = 0;
        std::string first;
        for (const auto& r : all) {
            const Mat g = down(r.got);
            size_t off = g.size() == r.want.size() ? 0 : r.want.size();
            if (!off) for (size_t i = 0; i < g.size(); ++i) off += g[i] != r.want[i];
            wrong += off, values += r.want.size(), bad += off != 0;
            if (off && first.empty()) first = ", first " + r.name;
        }
        check(name, !all.empty() && !wrong, std::to_string(all.size()) + " results, " + std::to_string(bad) + " wrong, " + std::to_string(wrong) + " of " + std::to_string(values) + " values differ" + first);
    }

    // The two outputs of lora_up_bwd go on into other kernels before anything was read. With `release` the inputs are gone and their memory is written again.
    // Inputs and answers are made before, so that the calls come faster than the card can work and really wait in the queue
    void chain(const std::string& name, uint32_t calls, bool release) {
        const auto back = plan_of("lora_up_bwd", {3, 8, 4, 1, 2048, 4096, 4096, 0, 0}, {{{256, 128}, bf}, {{256, 32}, fp}, {{32, 128}, fp}}, {{{256, 32}, fp}, {{32, 128}, fp}});
        const auto next = product(256, 32, 32, fp, fp);
        struct Call { std::vector<ttnn::Tensor> in; ttnn::Tensor w; Mat first, second; };
        std::vector<Call> ready;
        for (uint32_t i = 0; i < calls; ++i) {
            const Mat g = whole(256 * 128, 1), h = whole(256 * 32, 1), b = whole(32 * 128, 1), w = whole(32 * 32, 1);
            const Mat dh = mul(g, turn(b, 32, 128), 256, 128, 32), db = mul(turn(h, 256, 32), g, 32, 256, 128);
            // [32, 128] is one row of 4 tiles, [128, 32] is one column of them
            Mat moved(128 * 32);
            for (uint32_t t = 0; t < 4; ++t) for (uint32_t r = 0; r < 32; ++r) for (uint32_t c = 0; c < 32; ++c) moved[(t * 32 + r) * 32 + c] = db[r * 128 + t * 32 + c];
            ready.push_back({{up(g, {256, 128}, false), up(h, {256, 32}, true), up(b, {32, 128}, true)}, up(w, {32, 32}, true), mul(dh, w, 256, 32, 32), moved});
        }
        const Mat g9(256 * 128, 99), h9(256 * 32, 99), b9(32 * 128, 99);
        const auto G9 = up(g9, {256, 128}, false), H9 = up(h9, {256, 32}, true), B9 = up(b9, {32, 128}, true);
        std::vector<Read> all;
        std::vector<Read> filler;  // kept, so that no older hole is left and the next tensors have to go where the inputs just were
        std::vector<std::pair<uint64_t, uint64_t>> free;  // where the inputs of this call and the two before lay, in every bank
        const auto range = [](const ttnn::Tensor& t) { return std::pair<uint64_t, uint64_t>{t.buffer()->address(), t.buffer()->address() + t.buffer()->aligned_size_per_bank()}; };
        uint32_t reused = 0;
        // The card is faster than the host with calls this small. Heavy products before them (about 0.1 s) keep it busy until all are queued. The simulator runs every call at once, so they would show nothing there
        const bool real = !std::getenv("TT_METAL_SIMULATOR");
        std::vector<ttnn::Tensor> heavy;
        if (real) heavy.push_back(ttnn::Tensor::from_vector(std::vector<bfloat16>(8192 * 8192), spec_of({8192, 8192}, DataType::BFLOAT16), device.get()));
        const auto slow = real ? product(8192, 8192, 8192, bf, bf) : next;
        if (real) {  // every kernel of the loop once, so that none is compiled while the clock runs
            run(slow, {heavy[0], heavy[0]});
            const auto out = run(back, ready[0].in);
            run(next, {out[0], ready[0].w}), retile(out[1], {128, 32}, bf);
            retile(G9, {128, 256}, bf), retile(H9, {32, 256}, fp), retile(B9, {128, 32}, fp);
        }
        distributed::Finish(device->mesh_command_queue());
        const auto start = std::chrono::steady_clock::now();
        const auto ms = [&] { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count(); };
        for (uint32_t i = 0; real && i < 10; ++i) run(slow, {heavy[0], heavy[0]});
        for (uint32_t i = 0; i < calls; ++i) {
            auto& c = ready[i];
            const auto out = run(back, c.in);
            if (release) {
                if (free.size() == 9) free.erase(free.begin(), free.begin() + 3);
                for (const auto& t : c.in) free.push_back(range(t));
                c.in.clear();
                // By another kernel and from the host in turns
                const auto fresh = i % 2 ? std::vector<ttnn::Tensor>{retile(G9, {128, 256}, bf), retile(H9, {32, 256}, fp), retile(B9, {128, 32}, fp)}
                                         : std::vector<ttnn::Tensor>{up(g9, {256, 128}, false), up(h9, {256, 32}, true), up(b9, {32, 128}, true)};
                for (const auto& t : fresh) {
                    reused += std::any_of(free.begin(), free.end(), [&, now = range(t)](const auto& old) { return now.first < old.second && old.first < now.second; });
                    filler.push_back({"call " + std::to_string(i + 1), t, Mat(t.logical_volume(), 99)});
                }
            }
            const std::string call = " of call " + std::to_string(i + 1);
            all.push_back({"dH W" + call, run(next, {out[0], c.w}).at(0), std::move(c.first)});
            all.push_back({"dB" + call, retile(out[1], {128, 32}, bf), std::move(c.second)});
        }
        const auto queued = ms();
        distributed::Finish(device->mesh_command_queue());
        const auto done = ms();
        const std::string times = std::to_string(calls) + " calls queued after " + std::to_string(queued) + " ms, done after " + std::to_string(done) + " ms";
        if (real) check(name + ": the calls waited in the queue", done >= queued + 10, times);
        read_all(name, all);
        if (release) {
            check(name + ": the memory of the inputs was used again", reused >= calls, std::to_string(reused) + " of " + std::to_string(3 * calls) + " tensors");
            read_all(name + ": what was written over the inputs", filler);
        }
    }

    void turns() {
        const auto a = product(64, 64, 32, bf, bf), b = product(320, 64, 32, bf, bf);
        std::vector<Read> all;
        for (uint32_t i = 0; i < 9; ++i) {
            const uint32_t rows = i % 2 ? 320 : 64;
            const Mat x = whole(rows * 64, 1), w = whole(64 * 32, 1);
            all.push_back({std::to_string(rows) + " rows in call " + std::to_string(i + 1), run(i % 2 ? b : a, {up(x, {rows, 64}, false), up(w, {64, 32}, false)}).at(0), mul(x, w, rows, 64, 32)});
        }
        read_all("gemm, two sizes in turns", all);
        all.clear();
        bool shapes = true;
        for (uint32_t i = 0; i < 8; ++i) {
            const Mat x = whole(32 * 64, 1);
            Mat turned(64 * 32);
            for (uint32_t t = 0; t < 2; ++t) for (uint32_t r = 0; r < 32; ++r) for (uint32_t c = 0; c < 32; ++c) turned[(t * 32 + r) * 32 + c] = x[r * 64 + t * 32 + c];
            const std::vector<uint32_t> to = i % 2 ? std::vector<uint32_t>{32, 64} : std::vector<uint32_t>{64, 32};
            const auto y = retile(up(x, {32, 64}, false), to, fp);
            shapes &= info_of(y) == TensorInfo{to, fp};
            all.push_back({"call " + std::to_string(i + 1), y, i % 2 ? x : turned});
        }
        check("retile, one program and two output shapes in turns: shapes", shapes);
        read_all("retile, one program and two output shapes in turns: values", all);
        const Mat x = whole(64 * 64, 1);
        const auto t = up(x, {64, 64}, false);
        exact("the same tensor as both inputs", run(product(64, 64, 64, bf, bf), {t, t}).at(0), mul(x, x, 64, 64, 64));
    }

    void all_of(const std::string& cache, uint32_t calls) {
        chain("outputs handed on unread, " + cache, calls, false);
        chain("inputs released and written over, " + cache, calls, true);
        turns();
        std::cout << "programs in the cache: " << device->num_program_cache_entries() << std::endl;
    }
}  // namespace

int main(int argc, char** argv) {
    if (!test::open()) return 2;
    const uint32_t calls = argc > 1 ? std::stoul(argv[1]) : 50;
    device->enable_program_cache();
    all_of("cache on", calls);
    check("the cache was used", device->num_program_cache_entries() > 0);
    device->disable_and_clear_program_cache();
    all_of("cache off", calls);
    check("the cache was not used", device->num_program_cache_entries() == 0);
    device.reset();
    test::open();
    chain("after closing and opening the card", 5, true);
    device.reset();  // before the static objects of TT-Metal go away
    return test::finish();
}
