// A project of its own that uses the installed folder: of this library it includes p150a/run.hpp and links libp150a_kernels.so, nothing else.   consumer WORD...
// WORD: what may not appear in the paths of the libraries this process has loaded.
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include <p150a/run.hpp>
#include <tt-metalium/distributed.hpp>

using namespace tt::tt_metal;

int main(int argc, char** argv) {
    if (!std::getenv("TT_METAL_SIMULATOR") && !std::getenv("P150A_TEST_CARD")) {
        std::cerr << "start this with run.sh, it opens a device" << std::endl;
        return 2;
    }
    int checks = 0, failed = 0;
    const auto check = [&](const std::string& name, bool good, const std::string& note = "") {
        std::cout << (good ? "PASS " : "FAIL ") << name << (note.empty() ? "" : " | " + note) << std::endl;
        ++checks, failed += !good;
    };
    {
        const auto device = distributed::MeshDevice::create_unit_mesh(0);
        std::vector<float> values(64 * 128);
        for (size_t i = 0; i < values.size(); ++i) values[i] = float(i % 199) - 99;
        const TensorSpec spec(ttnn::Shape({64, 128}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
        const auto x = ttnn::Tensor::from_vector(values, spec, device.get());
        const auto y = p150a::retile(x, {4, 32, 64}, p150a::Format::bf16);
        const auto z = p150a::retile(y, {64, 128}, p150a::Format::fp32);
        check("retile and back", z.to_vector<float>() == values && p150a::info_of(y) == p150a::TensorInfo{{4, 32, 64}, p150a::Format::bf16});
        std::string why = "not refused";
        try {
            p150a::retile(x, {64, 64}, p150a::Format::bf16);
        } catch (const p150a::Unsupported& e) {
            why = std::string("Unsupported: ") + e.what();
        }
        check("a wrong shape is Unsupported", why.starts_with("Unsupported: "), why);
        std::ifstream maps("/proc/self/maps");
        std::string found;
        for (std::string line; std::getline(maps, line);) {
            for (int i = 1; i < argc; ++i) if (line.find(argv[i]) != std::string::npos && found.empty()) found = line;
        }
        check("nothing else is loaded", argc > 1 && found.empty(), found);
    }  // tensors and the device go before the static objects of TT-Metal
    std::cout << "checks " << checks << " failed " << failed << std::endl;
    return failed != 0;
}
