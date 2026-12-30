// Opening the device and moving values for the C++ tests. Only the simulator, or the real card if P150A_TEST_CARD=1.
#pragma once
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>

#include "check.hpp"
#include "p150a/program.hpp"
#include "p150a/registry.hpp"
#include "p150a/run.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace test {
    using namespace tt::tt_metal;
    using Shape = std::vector<uint32_t>;
    using Mat = std::vector<double>;  // row major

    inline std::shared_ptr<distributed::MeshDevice> device;
    inline std::mt19937 gen(7);

    // False if nothing says which device may be opened. The caller ends with 2 then.
    inline bool open() {
        const char* real = std::getenv("P150A_TEST_CARD");
        if (!std::getenv("TT_METAL_SIMULATOR") && !(real && std::string(real) == "1")) {
            std::cerr << "start this with tests/cpp/run.sh, it opens a device" << std::endl;
            return false;
        }
        device = distributed::MeshDevice::create_unit_mesh(0);
        const auto grid = device->compute_with_storage_grid_size();
        std::cout << "grid " << grid.x << "x" << grid.y << std::endl;
        return true;
    }

    inline TensorSpec spec_of(const Shape& shape, DataType type, Layout layout = Layout::TILE, BufferType where = BufferType::DRAM) {
        return {ttnn::Shape(ttsl::SmallVector<uint32_t>(shape.begin(), shape.end())), TensorLayout(type, PageConfig(layout), MemoryConfig(TensorMemoryLayout::INTERLEAVED, where))};
    }
    inline size_t count(const Shape& s) {
        size_t n = 1;
        for (const auto v : s) n *= v;
        return n;
    }

    inline ttnn::Tensor up16(const std::vector<uint16_t>& bits, const Shape& shape) {
        std::vector<bfloat16> v(bits.size());
        std::memcpy(static_cast<void*>(v.data()), bits.data(), 2 * bits.size());
        return ttnn::Tensor::from_vector(v, spec_of(shape, DataType::BFLOAT16), device.get());
    }
    inline ttnn::Tensor up(const Mat& v, const Shape& shape, bool wide) {
        if (wide) return ttnn::Tensor::from_vector(std::vector<float>(v.begin(), v.end()), spec_of(shape, DataType::FLOAT32), device.get());
        std::vector<bfloat16> b;
        for (const double x : v) b.push_back(bfloat16(float(x)));
        return ttnn::Tensor::from_vector(b, spec_of(shape, DataType::BFLOAT16), device.get());
    }
    // The stored bits, bf16 in the lower half
    inline std::vector<uint32_t> bits_of(const ttnn::Tensor& t) {
        std::vector<uint32_t> out;
        if (t.dtype() == DataType::FLOAT32) {
            const auto v = t.to_vector<float>();
            out.resize(v.size());
            std::memcpy(out.data(), v.data(), 4 * v.size());
        } else {
            const auto v = t.to_vector<bfloat16>();
            std::vector<uint16_t> half(v.size());
            std::memcpy(half.data(), static_cast<const void*>(v.data()), 2 * v.size());
            out.assign(half.begin(), half.end());
        }
        return out;
    }
    inline Mat down(const ttnn::Tensor& t) {
        Mat out;
        if (t.dtype() == DataType::FLOAT32) for (const float x : t.to_vector<float>()) out.push_back(x);
        else for (const bfloat16 x : t.to_vector<bfloat16>()) out.push_back(float(x));
        return out;
    }

    // Whole numbers up to `most`: sums and products of them stay exact
    inline Mat whole(size_t n, int most) {
        Mat m(n);
        for (auto& v : m) v = int(gen() % (2 * most + 1)) - most;
        return m;
    }
    inline Mat mul(const Mat& a, const Mat& b, size_t m, size_t k, size_t n) {
        Mat c(m * n);
        for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < k; ++j) for (size_t l = 0; l < n; ++l) c[i * n + l] += a[i * k + j] * b[j * n + l];
        return c;
    }
    inline Mat turn(const Mat& a, size_t m, size_t n) {
        Mat b(m * n);
        for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < n; ++j) b[j * m + i] = a[i * n + j];
        return b;
    }

    inline void exact(const std::string& name, const ttnn::Tensor& got, const Mat& want) {
        const Mat g = down(got);
        size_t wrong = 0, filled = 0;
        for (size_t i = 0; i < std::min(g.size(), want.size()); ++i) wrong += g[i] != want[i], filled += want[i] != 0;
        check(name, g.size() == want.size() && filled && !wrong, std::to_string(wrong) + " of " + std::to_string(want.size()) + " values differ");
    }

    // A plan of a kernel that has no named request yet
    inline p150a::Plan plan_of(const std::string& op, const p150a::Spec& spec, std::vector<p150a::TensorInfo> inputs, std::vector<p150a::TensorInfo> outputs) {
        const auto card = p150a::card_of(*device);
        p150a::set_budget(card.budget);  // these kernels still take it from there
        return {card, p150a::name_of(op, spec), "", std::move(inputs), std::move(outputs), p150a::program(op, spec)};
    }
}  // namespace test
