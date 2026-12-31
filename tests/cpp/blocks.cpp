// The block of the element-wise formulas only says how many tiles move at once. Every call has to end, whatever the block, and give the bits of the automatic one.   tests/cpp/run.sh sim|card blocks
// A block of 1 made gated_add and modulate wait forever: the kernel asks for up to 7 tiles of an input at once, and its buffer held 4.
// lora_up_bwd has a block too, the rows of tiles it works on at once. With B stored as [N, R] a block above 4 gave wrong values of dB, and is refused now.
// blocks N FORMULA WAY BLOCK runs only the element-wise calls of shape N (from 0) with that formula, way and block.
#include "card.hpp"

using namespace p150a;
using namespace test;

namespace {
    constexpr auto bf = Format::bf16;
    const std::vector<uint32_t> blocks = {1, 2, 3, 4, 7, 8, 16};

    struct Size {
        uint32_t rows, columns;  // of values
        std::string why;
        bool slow = false;  // on the simulator only the formulas with a vector run on it (a quarter of a minute); the others take a minute more there and run on the card
    };
    // On 110 cores a core gets tiles / 110 tiles, rounded up for the first ones, and at least 4 as long as there are that many.
    const std::vector<Size> sizes = {
        {32, 32, "one tile"},
        {96, 64, "6 tiles, 3 on a core: fewer than the kernel takes at once"},
        {320, 1760, "550 tiles, 5 on a core in columns of 10: more than a buffer of 4 holds"},
        {544, 3616, "1921 tiles, 17 or 18 on a core in columns of 17: the buffers wrap, and a core starts in the middle of a column", true},
    };
    const std::vector<Size> real = {{4160, 6144, "24960 tiles, 227 on a core: a training step at 1024x1024 with 6144 values a token"}, {4128, 3072, "12384 tiles, 113 on a core: the same with 3072 values a token"}};

    Mat random(size_t n, std::mt19937& g) {
        Mat m(n);
        for (auto& v : m) v = (int(g() % 2001) - 1000) / 250.0;
        return m;
    }

    std::vector<ttnn::Tensor> call(Elementwise f, const std::vector<ttnn::Tensor>& in, const std::vector<ttnn::Tensor>& vectors, bool first, bool second, uint32_t way, uint32_t block) {
        ElementwiseRequest r{f, {}, {}, first, second, way, block};
        for (const auto& t : in) r.inputs.push_back(info_of(t));
        for (const auto& t : vectors) r.vectors.push_back(info_of(t));
        std::vector<ttnn::Tensor> all = in;
        all.insert(all.end(), vectors.begin(), vectors.end());
        return run(*plan(r, card_of(in.at(0))), all);
    }

    struct Only {
        int size = -1, formula = -1, way = -1, block = -1;
    };

    void shape(const Size& s, int index, const Only& only, bool simulator) {
        if (only.size >= 0 && only.size != index) return;
        std::mt19937 g(11 + index);
        const p150a::Shape whole_shape = {1, s.rows, s.columns}, vector_shape = {1, 1, s.columns};
        const size_t n = size_t{s.rows} * s.columns;
        const std::vector<ttnn::Tensor> x = {up(random(n, g), whole_shape, false), up(random(n, g), whole_shape, false), up(random(n, g), whole_shape, false)};
        const std::vector<ttnn::Tensor> v = {up(random(s.columns, g), vector_shape, false), up(random(s.columns, g), vector_shape, false)};
        std::cout << "shape " << index << ": " << s.rows << " x " << s.columns << ", " << s.why << std::endl;
        for (uint32_t f = 0; f < elementwise_names.size(); ++f) {
            if (only.formula >= 0 && only.formula != int(f)) continue;
            const auto formula = Elementwise(f);
            const bool row = formula == Elementwise::gated_add || formula == Elementwise::modulate, two = formula == Elementwise::swiglu_bwd || formula == Elementwise::gate_bwd;
            if (simulator && s.slow && !row && only.size < 0) continue;
            const uint32_t inputs = row ? (formula == Elementwise::gated_add ? 2 : 1) : (two ? 3 : 2), vectors = row ? 3 - inputs : 0;
            const std::vector<ttnn::Tensor> in(x.begin(), x.begin() + inputs), vec(v.begin(), v.begin() + vectors);
            for (uint32_t way = 0; way < 2; ++way) {
                if (only.way >= 0 && only.way != int(way)) continue;
                for (const auto& [first, second] : two ? std::vector<std::pair<bool, bool>>{{true, true}, {true, false}, {false, true}} : std::vector<std::pair<bool, bool>>{{true, true}}) {
                    std::vector<std::vector<uint32_t>> want;
                    for (const auto& t : call(formula, in, vec, first, second, way, 0)) want.push_back(bits_of(t));
                    for (const uint32_t block : blocks) {
                        if (only.block >= 0 && only.block != int(block)) continue;
                        const std::string name = std::string(elementwise_names[f]) + " way " + std::to_string(way) + (two ? std::string(" outputs ") + (first ? "1" : "") + (second ? "2" : "") : "") + " block " + std::to_string(block);
                        std::cout << "start " << name << std::endl;  // the last line of a call that never ends
                        const auto out = call(formula, in, vec, first, second, way, block);
                        size_t wrong = 0, filled = 0;
                        bool same = out.size() == want.size();
                        for (size_t i = 0; same && i < out.size(); ++i) {
                            const auto got = bits_of(out[i]);
                            same = got.size() == want[i].size();
                            for (size_t j = 0; same && j < got.size(); ++j) wrong += got[j] != want[i][j], filled += got[j] != 0;
                        }
                        check(name, same && filled && !wrong, std::to_string(wrong) + " values differ from the automatic block");
                    }
                }
            }
        }
    }

    // Whole numbers, so that every block gives the exact answer
    void lora() {
        const uint32_t tokens = 640, n = 352, rank = 32;
        const Mat g = whole(tokens * n, 2), h = whole(tokens * rank, 2), b = whole(n * rank, 1);
        const auto G = up(g, {1, tokens, n}, false), H = up(h, {1, tokens, rank}, true);
        const Mat want_dh = mul(g, b, tokens, n, rank), want_db = mul(turn(g, tokens, n), h, n, tokens, rank);
        for (const bool turned : {false, true}) {  // B as [R, N], and as PyTorch stores it, [N, R]
            const Matrix B = turned ? Matrix{up(b, {n, rank}, true), true} : Matrix{up(turn(b, n, rank), {rank, n}, true)};
            for (const uint32_t block : blocks) {
                const std::string name = std::string("lora_up_bwd with B ") + (turned ? "[N, R]" : "[R, N]") + ", block " + std::to_string(block);
                std::cout << "start " << name << std::endl;
                if (turned && block > 4) {  // the kernel turns a block of dY in one half of the DST register, which holds 4 tiles
                    refused<Unsupported>(name, [&] { lora_up_bwd(G, H, B, Fidelity::HiFi4, block); }, "at most 4");
                    continue;
                }
                const auto back = lora_up_bwd(G, H, B, Fidelity::HiFi4, block);
                exact(name + ": dh", back.at(0), want_dh), exact(name + ": dB", back.at(1), turned ? want_db : turn(want_db, n, rank));
            }
        }
    }
}  // namespace

int main(int argc, char** argv) {
    Only only;
    if (argc == 5) only = {std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4])};
    if (!test::open()) return 2;
    const bool simulator = std::getenv("TT_METAL_SIMULATOR");
    int index = 0;
    for (const auto& s : sizes) shape(s, index++, only, simulator);
    if (!simulator) for (const auto& s : real) shape(s, index++, only, simulator);  // too slow for the simulator
    if (only.size < 0) lora();
    device.reset();  // before the static objects of TT-Metal go away
    return test::finish();
}
