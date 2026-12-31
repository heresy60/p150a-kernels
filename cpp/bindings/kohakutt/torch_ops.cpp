// Torch registration: torch.ops.p150a with one operation per kernel, which passes the tensors and builds the request, and some questions about the card, the fidelities and the programs that ran.
#include <ktt/extension/torch.hpp>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <sstream>

#include "p150a/checks.hpp"
#include "p150a/stats.hpp"
#include "programs.hpp"
#include "stored_inputs.hpp"

namespace {
    using namespace p150a;
    using Tensors = std::vector<at::Tensor>;
    // The outputs. Then the program, its layout and its key in the table of measured layouts. Then the reason if the kernel cannot take the call: torch turns every C++ exception into a RuntimeError, so Unsupported
    // goes back as a value and BadCall becomes a ValueError. No caller has to read the words.
    using Answer = std::tuple<Tensors, std::vector<std::string>, std::string>;

    uint32_t number(int64_t v, const char* what) {
        if (v < 0 || v > UINT32_MAX) throw Unsupported("p150a_kernels: " + std::string(what) + " of " + std::to_string(v));
        return static_cast<uint32_t>(v);
    }
    // -1: left open
    std::optional<bool> choice(int64_t v, const char* what) {
        if (v < -1 || v > 1) throw BadCall("p150a_kernels: " + std::string(what) + " is -1, 0 or 1, not " + std::to_string(v));
        return v < 0 ? std::nullopt : std::optional(v == 1);
    }
    Shape shape(at::IntArrayRef sizes) {
        Shape out;
        for (const auto v : sizes) out.push_back(number(v, "a size"));
        return out;
    }
    Format format(at::ScalarType t) { return t == at::kBFloat16 ? Format::bf16 : t == at::kFloat ? Format::fp32 : Format::other; }
    at::ScalarType type(Format f) { return f == Format::fp32 ? at::kFloat : at::kBFloat16; }
    // A bfp8 tensor shows up as bf16 in its torch dtype. torch has no such type for the meta tensors of a plan without a card, there float8_e4m3fn stands for it.
    TensorInfo info(const at::Tensor& t) {
        const auto blocks = !t.is_meta() ? block_format(t) : t.scalar_type() == at::kFloat8_e4m3fn ? "bfp8" : "";
        return {shape(t.sizes()), blocks.empty() ? format(t.scalar_type()) : blocks == "bfp8" ? Format::bfp8 : Format::other};
    }
    std::vector<TensorInfo> infos(at::TensorList all) {
        std::vector<TensorInfo> out;
        for (const auto& t : all) out.push_back(info(t));
        return out;
    }

    // For the kernels that take bfp8 and bf16: a bfp8 tensor is passed as it is stored only if it is all of what is stored. Anything else is copied, and the copy is bf16. The other kernels see bfp8 and refuse the view like the whole tensor.
    // A tensor on the meta device does not know in which shape it was stored. There a whole tensor in another shape counts as bfp8, although a real one is copied.
    TensorInfo info_of_copy(const at::Tensor& t) {
        auto i = info(t);
        if (i.format == Format::bfp8 && !(t.is_meta() ? t.is_contiguous() && t.numel() == int64_t(t.storage().nbytes()) : lendable(t))) i.format = Format::bf16;
        return i;
    }
    // The kernels read stored tiles from number 0, so sliced, transposed and expanded views are copied first.
    at::Tensor stored(const at::Tensor& t, Format planned) {
        const bool from_start = t.is_contiguous() && t.storage_offset() == 0;
        return planned == Format::bfp8 || (from_start && block_format(t).empty()) ? t : t.clone(at::MemoryFormat::Contiguous);
    }

    // card: "" runs the request on the open card. "chip columns rows budget" only plans it for that card, with tensors on the meta device.
    template <class F>
    Answer answer(c10::string_view card, Tensors tensors, const F& request) {
        try {
            const auto want = card.empty() ? at::DeviceType::PrivateUse1 : at::DeviceType::Meta;
            for (const auto& t : tensors) if (t.device().type() != want) throw Unsupported("p150a_kernels: a tensor is not on the card");
            for (const auto& t : tensors) if (t.device() != tensors[0].device()) throw BadCall("p150a_kernels: the tensors are on different cards");
            const Request r = request();
            if (card.empty()) {
                const auto plan = prepare(r);
                std::vector<ktt::extension::Output> outputs;
                for (const auto& o : plan.outputs) outputs.push_back({{o.shape.begin(), o.shape.end()}, type(o.format)});
                for (size_t i = 0; i < tensors.size(); ++i) tensors[i] = stored(tensors[i], plan.inputs.at(i).format);
                const KeepStored keep(std::any_of(plan.inputs.begin(), plan.inputs.end(), [](const TensorInfo& i) { return i.format == Format::bfp8; }));
                return {ktt::extension::run(plan.name, tensors, outputs), {plan.name, plan.text, plan.tuning}, ""};
            }
            Card there;
            std::istringstream words{std::string(card)};
            if (!(words >> there.chip >> there.columns >> there.rows >> there.budget)) throw BadCall("p150a_kernels: a card is written as chip, columns, rows and budget, not " + std::string(card));
            const auto plan = describe(r, there);
            Tensors outputs;
            for (const auto& o : plan.outputs) outputs.push_back(at::empty(std::vector<int64_t>(o.shape.begin(), o.shape.end()), at::TensorOptions().dtype(type(o.format)).device(at::kMeta)));
            return {outputs, {plan.name, plan.text, plan.tuning}, ""};
        } catch (const Unsupported& e) {
            return {Tensors{}, {}, e.what()};
        } catch (const BadCall& e) {
            C10_THROW_ERROR(ValueError, e.what());
        }
    }

    Answer retile(const at::Tensor& a, at::IntArrayRef sizes, at::ScalarType dtype, c10::string_view card) {
        return answer(card, {a}, [&] { return RetileRequest{info(a), shape(sizes), format(dtype)}; });
    }
    Answer add_cast(const at::Tensor& y, const at::Tensor& d, c10::string_view card) {
        return answer(card, {y, d}, [&] { return AddCastRequest{info(y), info(d)}; });
    }
    Answer rotate(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin, at::IntArrayRef sizes, c10::string_view card) {
        return answer(card, {x, cos, sin}, [&] { return RotateRequest{info(x), info(cos), info(sin), shape(sizes)}; });
    }
    Answer elementwise(c10::string_view formula, at::TensorList inputs, at::TensorList vectors, bool first, bool second, std::optional<int64_t> way, int64_t block, c10::string_view card) {
        Tensors all = inputs.vec();
        all.insert(all.end(), vectors.begin(), vectors.end());
        return answer(card, all, [&] {
            const auto at = std::find(elementwise_names.begin(), elementwise_names.end(), formula);
            if (at == elementwise_names.end()) throw BadCall("p150a_kernels: unknown formula " + std::string(formula));
            ElementwiseRequest r{Elementwise(at - elementwise_names.begin()), infos(inputs), infos(vectors), first, second};
            if (way) r.way = number(*way, "way");
            r.block = number(block, "block");
            return r;
        });
    }
    Answer scale_bwd(const at::Tensor& d, const at::Tensor& z, const at::Tensor& a, bool shift, int64_t step, c10::string_view card) {
        return answer(card, {d, z, a}, [&] { return ScaleBwdRequest{info(d), info(z), info(a), shift, number(step, "step")}; });
    }
    Answer situ(const at::Tensor& x, const std::optional<at::Tensor>& d, double up, double gate, c10::string_view card) {
        Tensors all{x};
        if (d) all.push_back(*d);
        return answer(card, all, [&] { return SituRequest{info(x), d ? std::optional(info(*d)) : std::nullopt, static_cast<float>(up), static_cast<float>(gate)}; });
    }
    Answer norm_rotate(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& cos, const at::Tensor& sin, const std::optional<at::Tensor>& d, double eps, c10::string_view card) {
        Tensors all{x, weight, cos, sin};
        if (d) all.push_back(*d);
        return answer(card, all, [&] { return NormRotateRequest{info(x), info(weight), info(cos), info(sin), d ? std::optional(info(*d)) : std::nullopt, static_cast<float>(eps)}; });
    }

    // ---- matrix products
    Tensors joined(at::TensorList a, at::TensorList b) {
        Tensors all = a.vec();
        all.insert(all.end(), b.begin(), b.end());
        return all;
    }
    Fidelity fidelity_of(c10::string_view name) {
        constexpr std::array names = {"LoFi", "HiFi2", "HiFi3", "HiFi4"};
        const auto at = std::find(names.begin(), names.end(), name);
        if (at == names.end()) throw BadCall("p150a_kernels: unknown fidelity " + std::string(name));
        return Fidelity(at - names.begin());
    }
    // Why this group of kernels does not run in a fidelity, or nothing. For callers that compute a part with stock operations and need the answer before.
    std::string refused_fidelity(c10::string_view kernels, c10::string_view fidelity) {
        try {
            check_fidelity(tested_group(std::string(kernels)), fidelity_of(fidelity));
            return "";
        } catch (const Unsupported& e) {
            return e.what();
        } catch (const BadCall& e) {
            C10_THROW_ERROR(ValueError, e.what());
        }
    }
    std::optional<Format> maybe(std::optional<at::ScalarType> t) { return t ? std::optional(format(*t)) : std::nullopt; }
    // layout: bm bn nbh nbw sh sw columns rows one_d
    GemmOptions options(c10::string_view fidelity, std::optional<at::ScalarType> out, int64_t kb, at::IntArrayRef layout) {
        if (layout.size() != 9) throw BadCall("p150a_kernels: a layout has 9 numbers");
        const auto v = [&](size_t i) { return number(layout[i], "a layout"); };
        return {fidelity_of(fidelity), maybe(out), number(kb, "kb"), {v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7), choice(layout[8], "one_d")}};
    }

    Answer tile_map_gemm(at::TensorList xs, const at::Tensor& w, bool turned, c10::string_view map, at::IntArrayRef order, std::optional<at::ScalarType> out, c10::string_view fidelity, int64_t kb, at::IntArrayRef layout, c10::string_view card) {
        return answer(card, joined(xs, {w}), [&] {
            constexpr std::array maps = {"concat", "head_merge", "permutation"};
            const auto at = std::find(maps.begin(), maps.end(), map);
            if (at == maps.end()) throw BadCall("p150a_kernels: unknown mapping " + std::string(map));
            TileMapGemmRequest r{{}, {info_of_copy(w), turned}, TileMap(at - maps.begin()), {}, options(fidelity, out, kb, layout)};
            for (const auto& x : xs) r.xs.push_back(info_of_copy(x));
            for (const auto v : order) r.order.push_back(v < 0 || v > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(v));  // refused there
            return r;
        });
    }
    Answer sum_gemm(at::TensorList xs, at::TensorList ws, const c10::List<bool>& turned, const std::vector<at::ScalarType>& rounds, at::IntArrayRef kbs, bool direct, std::optional<at::ScalarType> out, c10::string_view fidelity, at::IntArrayRef layout, c10::string_view card) {
        return answer(card, joined(xs, ws), [&] {
            for (const size_t n : {ws.size(), turned.size(), rounds.empty() ? xs.size() : rounds.size(), kbs.size()}) if (n != xs.size()) throw BadCall("p150a_kernels: sum_gemm needs as many weights, rounds and kbs as inputs");
            SumGemmRequest r{{}, direct, options(fidelity, out, 0, layout)};
            for (size_t i = 0; i < xs.size(); ++i) r.products.push_back({info_of_copy(xs[i]), {info_of_copy(ws[i]), turned[i]}, rounds.empty() ? std::nullopt : std::optional(format(rounds[i])), number(kbs[i], "kb")});
            return r;
        });
    }
    Answer multi_gemm(const at::Tensor& x, at::TensorList ws, const c10::List<bool>& turned, std::optional<at::ScalarType> out, c10::string_view fidelity, int64_t kb, at::IntArrayRef layout, c10::string_view card) {
        return answer(card, joined({x}, ws), [&] {
            if (turned.size() != ws.size()) throw BadCall("p150a_kernels: multi_gemm needs the direction of every weight");
            MultiGemmRequest r{info_of_copy(x), {}, options(fidelity, out, kb, layout)};
            for (size_t i = 0; i < ws.size(); ++i) r.ws.push_back({info_of_copy(ws[i]), turned[i]});
            return r;
        });
    }
    Answer mm_mix(
        const at::Tensor& x, const at::Tensor& w, bool turned, const std::optional<at::Tensor>& w1, int64_t q, at::IntArrayRef sizes, bool flip, bool save_z, const std::optional<at::Tensor>& addend, std::optional<at::ScalarType> out,
        c10::string_view fidelity, int64_t kb, at::IntArrayRef layout, c10::string_view card
    ) {
        Tensors all{x, w};
        if (w1) all.push_back(*w1);
        if (addend) all.push_back(*addend);
        return answer(card, all, [&] {
            return MmMixRequest{info_of_copy(x), {info_of_copy(w), turned}, w1 ? std::optional(info(*w1)) : std::nullopt, number(q, "q"), shape(sizes), flip, save_z, addend ? std::optional(info(*addend)) : std::nullopt, options(fidelity, out, kb, layout)};
        });
    }

    // ---- LoRA and LoKr
    Weight weight(const at::Tensor& stored, bool turned) { return {info_of_copy(stored), turned}; }

    Answer lora_up_bwd(const at::Tensor& g, const at::Tensor& h, const at::Tensor& b, bool turned, c10::string_view fidelity, int64_t block, c10::string_view card) {
        return answer(card, {g, h, b}, [&] { return LoraUpBwdRequest{info_of_copy(g), info_of_copy(h), weight(b, turned), fidelity_of(fidelity), number(block, "block")}; });
    }
    Answer mix(const at::Tensor& x, const at::Tensor& w1, bool flip, bool stacked, at::OptionalIntArrayRef sizes, at::ScalarType out, c10::string_view fidelity, c10::string_view card) {
        return answer(card, {x, w1}, [&] { return MixRequest{info_of_copy(x), info(w1), flip, stacked ? SliceLayout::stacked : SliceLayout::flat, sizes ? std::optional(shape(*sizes)) : std::nullopt, format(out), fidelity_of(fidelity)}; });
    }
    Answer token_gram(const at::Tensor& a, const at::Tensor& b, int64_t m, int64_t n, at::ScalarType out, c10::string_view fidelity, int64_t kb, int64_t whole, c10::string_view card) {
        return answer(card, {a, b}, [&] { return TokenGramRequest{info_of_copy(a), info_of_copy(b), number(m, "m"), number(n, "n"), format(out), {fidelity_of(fidelity), number(kb, "kb"), choice(whole, "layout")}}; });
    }
    Answer slice_gram(const at::Tensor& g, const at::Tensor& z, int64_t p, int64_t q, int64_t r, c10::string_view fidelity, int64_t kb, int64_t whole, c10::string_view card) {
        return answer(card, {g, z}, [&] { return SliceGramRequest{info_of_copy(g), info_of_copy(z), number(p, "p"), number(q, "q"), number(r, "r"), {fidelity_of(fidelity), number(kb, "kb"), choice(whole, "layout")}}; });
    }
    Answer diagonals(const at::Tensor& tiles, double scale, c10::string_view card) {
        return answer(card, {tiles}, [&] { return DiagonalsRequest{info(tiles), static_cast<float>(scale)}; });
    }
    Answer lokr_fused(
        const at::Tensor& g, const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w, bool turned, std::optional<at::ScalarType> out, c10::string_view fidelity, int64_t rows, int64_t half, int64_t suppliers, c10::string_view card
    ) {
        return answer(card, {g, x, w1, w}, [&] {
            return LokrFusedRequest{info_of_copy(g), info_of_copy(x), info(w1), {info(w), turned}, maybe(out), fidelity_of(fidelity), {number(rows, "rows"), number(half, "half"), choice(suppliers, "suppliers")}};
        });
    }

    // ---- attention. sizes: cores of every ring, empty = automatic. cores: x y of every core, ring by ring
    RingLayout layout_of(at::IntArrayRef sizes, at::IntArrayRef cores, int64_t rounds) {
        RingLayout out{{}, number(rounds, "rounds")};
        size_t at = 0;
        for (const auto n : sizes) {
            if (n < 1) throw BadCall("p150a_kernels: a ring of " + std::to_string(n) + " cores");
            auto& ring = out.rings.emplace_back();
            for (int64_t i = 0; i < n; ++i, at += 2) {
                if (at + 1 >= cores.size()) throw BadCall("p150a_kernels: the rings have more cores than coordinates");
                ring.push_back({number(cores[at], "a column"), number(cores[at + 1], "a row")});
            }
        }
        if (at != cores.size()) throw BadCall("p150a_kernels: the rings have fewer cores than coordinates");
        return out;
    }
    std::optional<TensorInfo> maybe(const std::optional<at::Tensor>& t) { return t ? std::optional(info(*t)) : std::nullopt; }
    std::optional<Real> maybe(std::optional<double> v) { return v ? std::optional<Real>(static_cast<float>(*v)) : std::nullopt; }

    Answer precise_attention_bwd(
        const at::Tensor& g, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const std::optional<at::Tensor>& mask, std::optional<double> scale, bool both, bool full, bool check, c10::string_view fidelity,
        at::IntArrayRef sizes, at::IntArrayRef cores, int64_t rounds, c10::string_view card
    ) {
        Tensors all{g, q, k, v};
        if (mask) all.push_back(*mask);
        return answer(card, all, [&] { return PreciseAttentionRequest{info(g), info(q), info(k), info(v), maybe(mask), maybe(scale), both, full, check, fidelity_of(fidelity), layout_of(sizes, cores, rounds)}; });
    }
    // tokens: empty for [H, L, D]. Otherwise the heads of a token stand side by side, and only the first `tokens` count
    Answer ordinary_attention_bwd(
        const at::Tensor& g, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& out, const at::Tensor& lse, const std::optional<at::Tensor>& mask, std::optional<double> scale, c10::string_view fidelity,
        int64_t heads, std::optional<int64_t> tokens, at::IntArrayRef sizes, at::IntArrayRef cores, int64_t rounds, c10::string_view card
    ) {
        Tensors all{g, q, k, v, out, lse};
        if (mask) all.push_back(*mask);
        return answer(card, all, [&] {
            OrdinaryAttentionRequest r{info(g), info(q), info(k), info(v), info(out), info(lse), maybe(mask), maybe(scale), fidelity_of(fidelity)};
            if (heads && !tokens) throw BadCall("p150a_kernels: heads side by side need the number of tokens");
            if (tokens) r.joined = {number(heads, "heads"), number(*tokens, "tokens")};
            r.layout = layout_of(sizes, cores, rounds);
            return r;
        });
    }
    // x y of every core of rings_of()
    std::vector<int64_t> rings(int64_t cores, int64_t columns, int64_t rows) {
        std::vector<int64_t> out;
        for (const auto& ring : rings_of(number(cores, "cores"), number(columns, "columns"), number(rows, "rows"))) for (const auto& c : ring) out.push_back(c.x), out.push_back(c.y);
        return out;
    }
}  // namespace

TORCH_LIBRARY(p150a, m) {
    // One operation per kernel, see answer()
    const auto kernel = [&m](const std::string& arguments, auto* function) { m.def((arguments + ", str card) -> (Tensor[] out, str[] plan, str refused)").c_str(), function); };
    kernel("retile(Tensor a, int[] sizes, ScalarType dtype", &retile);
    kernel("add_cast(Tensor y, Tensor d", &add_cast);
    kernel("rotate(Tensor x, Tensor cos, Tensor sin, int[] sizes", &rotate);
    kernel("elementwise(str formula, Tensor[] inputs, Tensor[] vectors, bool first, bool second, int? way, int block", &elementwise);
    kernel("scale_bwd(Tensor d, Tensor z, Tensor a, bool shift, int step", &scale_bwd);
    kernel("situ(Tensor x, Tensor? d, float up, float gate", &situ);
    kernel("norm_rotate(Tensor x, Tensor weight, Tensor cos, Tensor sin, Tensor? d, float eps", &norm_rotate);
    kernel("tile_map_gemm(Tensor[] xs, Tensor w, bool turned, str map, int[] order, ScalarType? dtype, str fidelity, int kb, int[] layout", &tile_map_gemm);
    kernel("sum_gemm(Tensor[] xs, Tensor[] ws, bool[] turned, ScalarType[] rounds, int[] kbs, bool direct, ScalarType? dtype, str fidelity, int[] layout", &sum_gemm);
    kernel("multi_gemm(Tensor x, Tensor[] ws, bool[] turned, ScalarType? dtype, str fidelity, int kb, int[] layout", &multi_gemm);
    kernel("mm_mix(Tensor x, Tensor w, bool turned, Tensor? w1, int q, int[] sizes, bool flip, bool save_z, Tensor? addend, ScalarType? dtype, str fidelity, int kb, int[] layout", &mm_mix);
    kernel("lora_up_bwd(Tensor g, Tensor h, Tensor b, bool turned, str fidelity, int block", &lora_up_bwd);
    kernel("mix(Tensor x, Tensor w1, bool flip, bool stacked, int[]? sizes, ScalarType dtype, str fidelity", &mix);
    kernel("token_gram(Tensor a, Tensor b, int m, int n, ScalarType dtype, str fidelity, int kb, int whole", &token_gram);
    kernel("slice_gram(Tensor g, Tensor z, int p, int q, int r, str fidelity, int kb, int whole", &slice_gram);
    kernel("diagonals(Tensor tiles, float scale", &diagonals);
    kernel("lokr_fused(Tensor g, Tensor x, Tensor w1, Tensor w, bool turned, ScalarType? dtype, str fidelity, int rows, int half, int suppliers", &lokr_fused);
    kernel("precise_attention_bwd(Tensor g, Tensor q, Tensor k, Tensor v, Tensor? mask, float? scale, bool both, bool full, bool check, str fidelity, int[] sizes, int[] cores, int rounds", &precise_attention_bwd);
    kernel("ordinary_attention_bwd(Tensor g, Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, Tensor? mask, float? scale, str fidelity, int heads, int? tokens, int[] sizes, int[] cores, int rounds", &ordinary_attention_bwd);
    m.def("rings(int cores, int columns, int rows) -> int[]", &rings);
    m.def("card() -> (str chip, int columns, int rows, int budget)", [] { const auto c = open_card(); return std::tuple<std::string, int64_t, int64_t, int64_t>(c.chip, c.columns, c.rows, c.budget); });
    m.def("refused_fidelity(str kernels, str fidelity) -> str", &refused_fidelity);
    m.def("stats() -> str", [] { return stats(); });
    m.def("reset_stats() -> ()", [] { reset_stats(); });
}
