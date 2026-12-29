// Where the tensors of a program are stored, on the simulator ttsim. Links the common library and TT-NN only, no Kohaku-TT and no torch: through Kohaku-TT a tensor outside DRAM cannot be made.
// The device kernels read and write interleaved DRAM pages. With all tensors there, gemm has to give the right values. With any of them in L1 it has to be refused before it runs.
// Started by run.sh, which sets the simulator.   placement KERNEL-FOLDER
#include <cstdlib>
#include <iostream>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_workload.hpp>

#include "p150a/program.hpp"

using namespace tt::tt_metal;

namespace {
    p150a::Program program;  // what the library registers

    TensorSpec bf16(uint32_t rows, uint32_t columns, BufferType where) {
        return {ttnn::Shape({rows, columns}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(TensorMemoryLayout::INTERLEAVED, where))};
    }
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || !std::getenv("TT_METAL_SIMULATOR")) {
        std::cerr << "start this with tests/ttsim/run.sh, it must not open a real card" << std::endl;
        return 2;
    }
    p150a::set_kernel_dir(argv[1]);
    p150a::set_registrar([](const std::string&, p150a::Program p) { program = std::move(p); });
    // X [64, 64] @ W [64, 32], all bf16, HiFi2. The numbers are explained at parse() in cpp/ops/gemm/gemm.cpp
    p150a::define("gemm", {1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, -1, 2048, 1, 1, 1, 0, 2, 0, 0, 0, 0, 0, 2048, 2048, 1, 2, 0});
    const auto device = distributed::MeshDevice::create_unit_mesh(0);
    const auto grid = device->compute_with_storage_grid_size();
    std::cout << "grid " << grid.x << "x" << grid.y << std::endl;

    // Small whole numbers, so that every product and sum is exact in bf16: Y = X[:, :32] + 2 * X[:, 32:]
    std::vector<bfloat16> x(64 * 64), w(64 * 32), y(64 * 32);
    const auto value = [](uint32_t row, uint32_t column) { return float((row * 7 + column * 3) % 41) - 20; };
    for (uint32_t i = 0; i < 64; ++i) {
        for (uint32_t j = 0; j < 64; ++j) x[i * 64 + j] = bfloat16(value(i, j));
        for (uint32_t j = 0; j < 32; ++j) w[i * 32 + j] = bfloat16(i == j ? 1.f : i == j + 32 ? 2.f : 0.f), y[i * 32 + j] = bfloat16(value(i, j) + 2 * value(i, j + 32));
    }
    const auto tensors = [&](int in_l1) {
        const auto where = [&](int i) { return i == in_l1 ? BufferType::L1 : BufferType::DRAM; };
        const std::vector<bfloat16> zeros(64 * 32);
        return std::vector<ttnn::Tensor>{
            ttnn::Tensor::from_vector(x, bf16(64, 64, where(0)), device.get()), ttnn::Tensor::from_vector(w, bf16(64, 32, where(1)), device.get()),
            ttnn::Tensor::from_vector(zeros, bf16(64, 32, where(2)), device.get())
        };
    };
    int checks = 0, failed = 0;
    const auto check = [&](const std::string& name, bool good, const std::string& note) {
        std::cout << (good ? "PASS " : "FAIL ") << name << " | " << note << std::endl;
        ++checks, failed += !good;
    };

    {
        const auto t = tensors(-1);
        distributed::MeshWorkload work;
        work.add_program(distributed::MeshCoordinateRange(device->shape()), Program(program(t)));
        distributed::EnqueueMeshWorkload(device->mesh_command_queue(), work, true);
        const auto got = t[2].to_vector<bfloat16>();
        size_t wrong = 0;
        for (size_t i = 0; i < y.size(); ++i) wrong += got.at(i) != y[i];
        check("all tensors in DRAM: gemm runs", got.size() == y.size() && !wrong, std::to_string(wrong) + " of " + std::to_string(y.size()) + " values wrong");
    }
    const char* names[] = {"X", "W", "the output"};
    for (int i = 2; i >= 0; --i) {
        std::string why = "not refused";
        try {
            program(tensors(i));
        } catch (const std::invalid_argument& e) {
            why = e.what();
        }
        check(std::string(names[i]) + " in L1: refused", why.find("not interleaved in DRAM") != std::string::npos, why);
    }
    std::cout << "checks " << checks << " failed " << failed << std::endl;
    return failed != 0;
}
