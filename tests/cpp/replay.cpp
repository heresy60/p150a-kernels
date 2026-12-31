// Runs the calls that record_calls.py wrote down, without Kohaku-TT, torch and Python, and compares shape, format and every bit of the outputs.   tests/cpp/run.sh sim|card replay
// The table below makes each call the way a C++ project would, with the functions of run.hpp.
// Two rounds: the second one uses programs from the cache and tensors at other addresses.
// On the simulator the attention kernel is skipped, which it cannot run, and different bits are only counted: nobody promises that its arithmetic is that of the card.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>

#include "card.hpp"

using namespace p150a;
using namespace test;

namespace {
    struct Value { TensorInfo info; std::string file; };
    struct Call { std::string name, program; std::vector<Value> in, out; };

    using Tensors = std::vector<ttnn::Tensor>;
    constexpr auto bf = Format::bf16, fp = Format::fp32;
    constexpr auto level = Fidelity::HiFi2;  // of all recorded calls that do not name one
    const GemmOptions product{level}, rounded{level, bf};
    Tensors one(const ttnn::Tensor& t) { return {t}; }

    // The folder of a recorded call without its number -> the same call. t: its inputs in the order of the plan
    const std::map<std::string, std::function<Tensors(const Tensors& t)>> calls{
        {"tile_map_gemm_concat", [](const Tensors& t) { return one(tile_map_gemm({t[0], t[1]}, {t[2]}, product)); }},
        {"tile_map_gemm_permutation", [](const Tensors& t) { return one(tile_map_gemm({t[0]}, {t[1]}, product, TileMap::permutation, {2, 0, 3, 1})); }},
        {"tile_map_gemm_head_merge", [](const Tensors& t) { return one(tile_map_gemm({t[0]}, {t[1]}, product, TileMap::head_merge)); }},
        {"tile_map_gemm_bfp8_weight", [](const Tensors& t) { return one(tile_map_gemm({t[0]}, {t[1]}, product)); }},
        {"sum_gemm_sum", [](const Tensors& t) { return one(sum_gemm({{t[0], {t[2]}, bf}, {t[1], {t[3]}, fp}}, rounded)); }},
        {"multi_gemm_two_outputs", [](const Tensors& t) { return multi_gemm(t[0], {{t[1]}, {t[2]}}, product); }},
        {"mm_mix_mix_and_Z", [](const Tensors& t) { return mm_mix(t[0], {t[1]}, t[2], 2, {1, 64, 64}, rounded, false, true); }},
        {"mm_mix_mix_and_add", [](const Tensors& t) { return mm_mix(t[0], {t[1]}, t[2], 2, {1, 64, 64}, rounded, false, false, t[3]); }},
        {"mix_plain", [](const Tensors& t) { return one(mix(t[0], t[1], level, SliceLayout::flat)); }},
        {"mix_flip", [](const Tensors& t) { return one(mix(t[0], t[1], level, SliceLayout::flat, true)); }},
        {"token_gram_tokens_to_fp32", [](const Tensors& t) { return one(token_gram(t[0], t[1], 64, 32, {level})); }},
        {"token_gram_tokens_to_bf16", [](const Tensors& t) { return one(token_gram(t[0], t[1], 64, 32, {level}, bf)); }},
        {"slice_gram_slices", [](const Tensors& t) { return one(slice_gram(t[0], t[1], 2, 2, 32, {level})); }},
        {"diagonals_scaled", [](const Tensors& t) { return one(diagonals(t[0], 0.3f)); }},
        {"lokr_fused_w2_as_S_R", [](const Tensors& t) { return lokr_fused(t[0], t[1], t[2], {t[3]}, level); }},
        {"lokr_fused_w2_as_R_S", [](const Tensors& t) { return lokr_fused(t[0], t[1], t[2], {t[3], true}, level); }},
        {"lora_up_bwd_rank_32", [](const Tensors& t) { return lora_up_bwd(t[0], t[1], {t[2]}, level); }},
        {"lora_up_bwd_rank_17", [](const Tensors& t) { return lora_up_bwd(t[0], t[1], {t[2]}, level); }},
        {"lora_up_bwd_B_stored_turned", [](const Tensors& t) { return lora_up_bwd(t[0], t[1], {t[2], true}, level); }},
        {"elementwise_silu_bwd", [](const Tensors& t) { return elementwise(Elementwise::silu_bwd, t); }},
        {"elementwise_swiglu", [](const Tensors& t) { return elementwise(Elementwise::swiglu, t); }},
        {"elementwise_swiglu_bwd", [](const Tensors& t) { return elementwise(Elementwise::swiglu_bwd, t); }},
        {"elementwise_gate", [](const Tensors& t) { return elementwise(Elementwise::gate, t); }},
        {"elementwise_gate_bwd", [](const Tensors& t) { return elementwise(Elementwise::gate_bwd, t); }},
        {"elementwise_gated_add", [](const Tensors& t) { return elementwise(Elementwise::gated_add, {t[0], t[1]}, {t[2]}); }},
        {"elementwise_modulate", [](const Tensors& t) { return elementwise(Elementwise::modulate, {t[0]}, {t[1], t[2]}); }},
        {"elementwise_small_modulate", [](const Tensors& t) { return elementwise(Elementwise::modulate, {t[0]}, {t[1], t[2]}); }},
        {"scale_bwd_without_shift", [](const Tensors& t) { return scale_bwd(t[0], t[1], t[2], false); }},
        {"scale_bwd_with_shift", [](const Tensors& t) { return scale_bwd(t[0], t[1], t[2], true); }},
        {"scale_bwd_few_columns", [](const Tensors& t) { return scale_bwd(t[0], t[1], t[2], true); }},
        {"situ_forward", [](const Tensors& t) { return one(situ(t[0])); }},
        {"situ_backward", [](const Tensors& t) { return one(situ_bwd(t[1], t[0])); }},
        {"norm_rotate_forward", [](const Tensors& t) { return one(norm_rotate(t[0], t[1], t[2], t[3])); }},
        {"norm_rotate_backward", [](const Tensors& t) { return one(norm_rotate_bwd(t[4], t[0], t[1], t[2], t[3])); }},
        {"rotate_forward", [](const Tensors& t) { return one(rotate(t[0], t[1], t[2], {128, 128})); }},
        {"rotate_backward", [](const Tensors& t) { return one(rotate(t[0], t[1], t[2], {1, 64, 256})); }},
        {"retile_forward", [](const Tensors& t) { return one(retile(t[0], {2, 64, 128}, fp)); }},
        {"retile_backward", [](const Tensors& t) { return one(retile(t[0], {1, 64, 256}, bf)); }},
        {"add_cast_sum", [](const Tensors& t) { return one(add_cast(t[0], t[1])); }},
        {"precise_attention_bwd_two_laps", [](const Tensors& t) { return precise_attention_bwd({t[0], t[1], t[2], t[3]}); }},
        {"precise_attention_bwd_two_laps,_hidden_keys", [](const Tensors& t) { return precise_attention_bwd({t[0], t[1], t[2], t[3], t[4]}); }},
        {"ordinary_attention_bwd_one_lap", [](const Tensors& t) { return ordinary_attention_bwd({t[0], t[1], t[2], t[3]}, t[4], t[5], level); }},
        {"ordinary_attention_bwd_one_lap,_hidden_keys", [](const Tensors& t) { return ordinary_attention_bwd({t[0], t[1], t[2], t[3], t[6]}, t[4], t[5], level); }},
        {"ordinary_attention_bwd_heads_side_by_side", [](const Tensors& t) { return ordinary_attention_bwd({t[0], t[1], t[2], t[3]}, t[4], t[5], level, OrdinaryAttentionRequest::Joined{2, 90}); }}
    };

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
        Call c{folder.filename().string().substr(3), {}, {}, {}};
        std::ifstream f(folder / "call.txt");
        Card card;
        for (std::string line; std::getline(f, line);) {
            std::istringstream s(line);
            std::string kind, word;
            s >> kind;
            if (kind == "program") s >> c.program;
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
            const auto kernel = c.program.substr(0, c.program.find(','));
            if (!real && kernel == "p150a::attention_ring_bwd") {
                if (round == 1) std::cout << "SKIP " << c.name << std::endl;
                continue;
            }
            std::vector<ttnn::Tensor> in;
            for (const auto& v : c.in) in.push_back(load(v));
            reset_stats();
            const auto out = calls.at(c.name)(in);
            size_t wrong = 0, values = 0, filled = 0;
            bool same = out.size() == c.out.size();
            for (size_t i = 0; same && i < out.size(); ++i) {
                same = info_of(out[i]) == c.out[i].info;
                const auto got = test::bits_of(out[i]), want = bits_of(c.out[i]);
                same &= got.size() == want.size();
                for (size_t j = 0; same && j < want.size(); ++j) wrong += got[j] != want[j], filled += want[j] != 0;
                values += want.size();
            }
            auto& k = kernels[kernel];
            ++k[0], k[1] += values, k[2] += wrong;
            check(c.name + ", round " + std::to_string(round), same && filled && (!real || !wrong), std::to_string(wrong) + " of " + std::to_string(values) + " values with other bits");
            if (round == 1) check(c.name + ": the same program", stats().find("\"" + c.program + "\"") != std::string::npos, c.program);  // TT-NN keeps it for the second round
            alive.insert(alive.end(), in.begin(), in.end()), alive.insert(alive.end(), out.begin(), out.end());
        }
    }
    for (const auto& [op, k] : kernels) std::cout << op << ": " << k[0] << " calls, " << k[2] << " of " << k[1] << " values with other bits" << std::endl;
    check(real ? "all 14 kernels ran" : "all kernels but attention ran", kernels.size() == (real ? 14 : 13), std::to_string(kernels.size()));
    check("every call of the table was recorded", folders.size() == calls.size(), std::to_string(folders.size()));
    alive.clear();
    device.reset();  // before the static objects of TT-Metal go away
    return test::finish();
}
