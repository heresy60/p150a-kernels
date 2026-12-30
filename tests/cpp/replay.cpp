// Runs the calls that record_calls.py wrote down, without Kohaku-TT, torch and Python, and compares shape, format and every bit of the outputs.   tests/cpp/run.sh sim|card replay
// Two rounds: the second one uses programs from the cache and tensors at other addresses.
// On the simulator the attention kernel is skipped, which it cannot run, and different bits are only counted: nobody promises that its arithmetic is that of the card.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include "card.hpp"

using namespace p150a;
using namespace test;

namespace {
    struct Value { TensorInfo info; std::string file; };
    struct Call { std::string name, op; Spec spec; std::shared_ptr<const Plan> plan; std::vector<Value> in, out; };

    Format format(const std::string& s) {
        return s == "bf16" ? Format::bf16 : s == "fp32" ? Format::fp32 : s == "bfp8" ? Format::bfp8 : throw std::runtime_error("unknown format " + s);
    }

    template <class T>
    std::vector<T> read_file(const Value& v) {
        std::vector<T> out(count(v.info.shape));
        std::ifstream f(v.file, std::ios::binary);
        f.read(reinterpret_cast<char*>(out.data()), out.size() * sizeof(T));
        if (f.gcount() != std::streamsize(out.size() * sizeof(T)) || f.peek() != EOF) throw std::runtime_error(v.file + " has another size than its shape");
        return out;
    }

    // The stored bits, bf16 in the lower half as in bits_of()
    std::vector<uint32_t> bits_of(const Value& v) {
        if (v.info.format == Format::fp32) return read_file<uint32_t>(v);
        const auto half = read_file<uint16_t>(v);
        return {half.begin(), half.end()};
    }

    ttnn::Tensor load(const Value& v) {
        if (v.info.format == Format::fp32) return ttnn::Tensor::from_vector(read_file<float>(v), spec_of(v.info.shape, DataType::FLOAT32), device.get());
        if (v.info.format == Format::bf16) return up16(read_file<uint16_t>(v), v.info.shape);
        std::vector<float> wide;
        for (const uint32_t b : bits_of(v)) {
            const uint32_t w = b << 16;
            float f;
            std::memcpy(&f, &w, 4);
            wide.push_back(f);
        }
        const auto t = ttnn::Tensor::from_vector(wide, spec_of(v.info.shape, DataType::BFLOAT8_B), device.get());
        const auto back = t.to_vector<float>();
        size_t wrong = back.size() != wide.size();
        for (size_t i = 0; !wrong && i < wide.size(); ++i) wrong += back[i] != wide[i];
        check(v.file + ": bfp8 holds the recorded values", !wrong);
        return t;
    }

    Call read_call(const std::filesystem::path& folder, const Card& here) {
        Call c{folder.filename(), {}, {}, {}, {}, {}};
        std::ifstream f(folder / "call.txt");
        Card card;
        std::vector<uint32_t> sizes;
        Format out = Format::bf16;
        for (std::string line; std::getline(f, line);) {
            std::istringstream s(line);
            std::string kind, word;
            s >> kind;
            if (kind == "op") s >> c.op;
            else if (kind == "spec") for (int64_t v; s >> v;) c.spec.push_back(v);
            else if (kind == "retile") { c.op = kind, s >> word, out = format(word); for (uint32_t v; s >> v;) sizes.push_back(v); }
            else if (kind == "card") s >> card.chip >> card.columns >> card.rows >> card.budget;
            else {
                Value v;
                size_t rank;
                s >> word >> rank;
                v.info.format = format(word), v.info.shape.resize(rank);
                for (auto& d : v.info.shape) s >> d;
                s >> word;
                v.file = folder / word;
                (kind == "in" ? c.in : c.out).push_back(v);
            }
        }
        if (card != here) throw std::runtime_error(c.name + " was recorded on another card or grid");
        const auto infos = [](const std::vector<Value>& all) { std::vector<TensorInfo> i; for (const auto& v : all) i.push_back(v.info); return i; };
        c.plan = c.spec.empty() ? plan(RetileRequest{c.in.at(0).info, sizes, out}, card) : std::make_shared<const Plan>(plan_of(c.op, c.spec, infos(c.in), infos(c.out)));
        return c;
    }
}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path folder = argc > 1 ? argv[1] : "runs/replay";
    if (!std::filesystem::is_directory(folder)) {
        std::cerr << folder << " is missing: record it on the card with tests/cpp/record_calls.py" << std::endl;
        return 2;
    }
    if (!test::open()) return 2;
    const bool real = !std::getenv("TT_METAL_SIMULATOR");
    std::vector<std::filesystem::path> folders;
    for (const auto& e : std::filesystem::directory_iterator(folder)) folders.push_back(e.path());
    std::sort(folders.begin(), folders.end());
    std::map<std::string, std::array<size_t, 3>> kernels;  // calls, values, values with other bits
    std::vector<ttnn::Tensor> alive;
    for (int round = 1; round <= 2; ++round) {
        for (const auto& path : folders) {
            const auto c = read_call(path, card_of(*device));
            if (!real && c.op == "attention_ring_bwd") {
                if (round == 1) std::cout << "SKIP " << c.name << std::endl;
                continue;
            }
            std::vector<ttnn::Tensor> in;
            for (const auto& v : c.in) in.push_back(load(v));
            const auto out = run(*c.plan, in);
            size_t wrong = 0, values = 0, filled = 0;
            bool same = out.size() == c.out.size();
            for (size_t i = 0; same && i < out.size(); ++i) {
                same = info_of(out[i]) == c.out[i].info;
                const auto got = test::bits_of(out[i]), want = bits_of(c.out[i]);
                same &= got.size() == want.size();
                for (size_t j = 0; same && j < want.size(); ++j) wrong += got[j] != want[j], filled += want[j] != 0;
                values += want.size();
            }
            auto& k = kernels[c.op];
            ++k[0], k[1] += values, k[2] += wrong;
            check(c.name + ", round " + std::to_string(round), same && filled && (!real || !wrong), std::to_string(wrong) + " of " + std::to_string(values) + " values with other bits");
            alive.insert(alive.end(), in.begin(), in.end()), alive.insert(alive.end(), out.begin(), out.end());
        }
    }
    for (const auto& [op, k] : kernels) std::cout << op << ": " << k[0] << " calls, " << k[2] << " of " << k[1] << " values with other bits" << std::endl;
    check(real ? "all 13 kernels ran" : "all kernels but attention ran", kernels.size() == (real ? 13 : 12), std::to_string(kernels.size()));
    alive.clear();
    device.reset();  // before the static objects of TT-Metal go away
    return test::finish();
}
