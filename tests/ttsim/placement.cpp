// Where the tensors of a program are stored, on the simulator ttsim. Links the common library and TT-NN only, no Kohaku-TT and no torch: through Kohaku-TT a tensor outside DRAM cannot be made.
// The device kernels read and write interleaved DRAM pages. With all tensors there, gemm has to give the right values. With any of them in L1 it has to be refused before it runs.
// Started by run.sh, which sets the simulator.   placement BUDGET
#include <cstdlib>
#include <iostream>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_workload.hpp>

#include "p150a/program.hpp"
#include "p150a/registry.hpp"

using namespace tt::tt_metal;

namespace {
    TensorSpec bf16(uint32_t rows, uint32_t columns, BufferType where) {
        return {ttnn::Shape({rows, columns}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(TensorMemoryLayout::INTERLEAVED, where))};
    }
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || !std::getenv("TT_METAL_SIMULATOR")) {
        std::cerr << "start this with tests/ttsim/run.sh, it must not open a real card" << std::endl;
        return 2;
    }
    const uint32_t budget = std::stoul(argv[1]);
    p150a::set_budget(budget);
    // X [rows, 64] @ W [64, 32], all bf16, HiFi2. The numbers are explained at parse() in cpp/ops/gemm/gemm.cpp. No backend is registered: a program can be made without one
    const auto product = [](uint32_t rows) { return p150a::program("gemm", {1, 0, 0, rows / 32, 0, 0, 0, 0, 0, 0, 0, 0, -1, 2048, 1, 1, 1, 0, 2, 0, 0, 0, 0, 0, 2048, 2048, 1, 2, 0}); };
    const auto device = distributed::MeshDevice::create_unit_mesh(0);
    const auto grid = device->compute_with_storage_grid_size();
    std::cout << "grid " << grid.x << "x" << grid.y << std::endl;

    // Small whole numbers, so that every product and sum is exact in bf16: Y = X[:, :32] + 2 * X[:, 32:]
    const uint32_t most = 160;
    std::vector<bfloat16> x(most * 64), w(64 * 32), y(most * 32);
    const auto value = [](uint32_t row, uint32_t column) { return float((row * 7 + column * 3) % 41) - 20; };
    for (uint32_t i = 0; i < most; ++i) {
        for (uint32_t j = 0; j < 64; ++j) x[i * 64 + j] = bfloat16(value(i, j));
        for (uint32_t j = 0; j < 32; ++j) y[i * 32 + j] = bfloat16(value(i, j) + 2 * value(i, j + 32));
    }
    for (uint32_t i = 0; i < 64; ++i) {
        for (uint32_t j = 0; j < 32; ++j) w[i * 32 + j] = bfloat16(i == j ? 1.f : i == j + 32 ? 2.f : 0.f);
    }
    const auto tensors = [&](int in_l1, uint32_t rows = 64) {
        const auto where = [&](int i) { return i == in_l1 ? BufferType::L1 : BufferType::DRAM; };
        const std::vector<bfloat16> zeros(rows * 32);
        return std::vector<ttnn::Tensor>{
            ttnn::Tensor::from_vector(std::vector(x.begin(), x.begin() + rows * 64), bf16(rows, 64, where(0)), device.get()), ttnn::Tensor::from_vector(w, bf16(64, 32, where(1)), device.get()),
            ttnn::Tensor::from_vector(zeros, bf16(rows, 32, where(2)), device.get())
        };
    };
    int checks = 0, failed = 0;
    const auto check = [&](const std::string& name, bool good, const std::string& note) {
        std::cout << (good ? "PASS " : "FAIL ") << name << " | " << note << std::endl;
        ++checks, failed += !good;
    };

    // Two sizes in turns. Whoever takes the program that was made last runs the second size in the third call
    for (const uint32_t rows : {64u, 160u, 64u}) {
        const auto t = tensors(-1, rows);
        const auto program = product(rows);
        distributed::MeshWorkload work;
        work.add_program(distributed::MeshCoordinateRange(device->shape()), Program(program(t)));
        distributed::EnqueueMeshWorkload(device->mesh_command_queue(), work, true);
        const auto got = t[2].to_vector<bfloat16>();
        size_t wrong = 0;
        for (size_t i = 0; i < got.size(); ++i) wrong += got[i] != y.at(i);
        check("all tensors in DRAM: gemm runs with " + std::to_string(rows) + " rows", got.size() == rows * 32 && !wrong, std::to_string(wrong) + " of " + std::to_string(got.size()) + " values wrong");
    }
    const char* names[] = {"X", "W", "the output"};
    for (int i = 2; i >= 0; --i) {
        std::string why = "not refused";
        try {
            product(64)(tensors(i));
        } catch (const std::invalid_argument& e) {
            why = e.what();
        }
        check(std::string(names[i]) + " in L1: refused", why.find("not interleaved in DRAM") != std::string::npos, why);
    }

    // The plan has to be the one that was checked before the program was queued, whatever is free in L1 when it is built. kb = 0 leaves the K block to the plan, and another one changes the last digits.
    // X [64, 4096] @ W [4096, 1760] on one core: K blocks of 2 tiles in the room that is checked, 4 with a little more, 1 with 800 KB
    const p150a::Spec spec{1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 1, 1, -1, 2048, 1, 55, 1, 0, 128, 0, 0, 0, 0, 0, 2048, 2048, 1, 128, 0};
    const auto make = [&](uint32_t rows, uint32_t columns) { return ttnn::Tensor::from_vector(std::vector<bfloat16>(uint64_t(rows) * columns), bf16(rows, columns, BufferType::DRAM), device.get()); };
    const std::vector<ttnn::Tensor> wide{make(64, 4096), make(4096, 1760), make(64, 1760)};
    const auto program = p150a::program("gemm", spec);
    const auto built = [&] {
        p150a::reset_stats();
        program(wide);
        const auto text = p150a::stats();
        const auto at = text.find("\"plan\":\"") + 8;
        return text.substr(at, text.find('"', at) - at);
    };
    const auto planned = [&](uint32_t budget) { return p150a::explain("gemm", spec, grid.x, grid.y, budget); };
    const auto free = [&] {
        const auto& alloc = device->allocator();
        const uint64_t base = alloc->get_base_allocator_addr(HalMemType::L1);
        const auto lowest = device->lowest_occupied_compute_l1_address();
        return static_cast<uint32_t>((lowest ? uint64_t(*lowest) : base + alloc->get_bank_size(BufferType::L1)) - base);
    };
    std::cout << "free L1 " << free() << ", a plan for that room would be " << planned(free()) << std::endl;
    check("all of L1 free: the checked plan", built() == planned(budget), built());
    {
        // One tensor over all cores that leaves less than the plan needs
        const uint32_t tiles = grid.x * grid.y * 320;
        const auto big = ttnn::Tensor::from_vector(std::vector<bfloat16>(tiles * 1024ull), bf16(32, tiles * 32, BufferType::L1), device.get());
        std::cout << "free L1 " << free() << ", a plan for that room would be " << planned(free()) << std::endl;
        std::string why = "not refused";
        p150a::reset_stats();
        try {
            program(wide);
        } catch (const std::invalid_argument& e) {
            why = e.what();
        }
        const auto says = [&](const std::string& part) { return why.find(part) != std::string::npos; };
        check("a tensor in L1 that leaves too little: refused, not planned again", says("p150a_kernels: gemm") && says(planned(budget)) && says(std::to_string(free()) + " are free") && p150a::stats() == "[]", why);
    }
    {
        // The program caches of TT-NN and Kohaku-TT swap in the arguments of a cached program without looking at how many there are. So the counts, common ones and the most of any core, are part of every kernel
        const auto desc = p150a::program("retile", {4, 0, 1})({ttnn::Tensor::from_vector(std::vector<bfloat16>(4096), bf16(64, 64, BufferType::DRAM), device.get()),
            ttnn::Tensor::from_vector(std::vector<float>(4096), TensorSpec(ttnn::Shape({64, 64}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM))), device.get())});
        std::string seen;
        for (const auto& k : desc.kernels) {
            for (const auto& [name, value] : k.defines) seen += name == "P150A_ARGS" ? value + " " : "";
        }
        check("every kernel, the compute kernel too, names its argument counts once", seen == "3_1 3_1 2_1 ", seen);
    }
    std::cout << "checks " << checks << " failed " << failed << std::endl;
    return failed != 0;
}
