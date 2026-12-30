"""The DSL version of norm_rotate, from before its C++ port. Only card_norm_rotate_dsl.py and cpu_norm_rotate.py use it, for comparison. It needs Kohaku-TT.

RMS norm of a query or key and its rotary embedding in one device kernel each way (p150a_tiles::norm_rotate, p150a_tiles::norm_rotate_bwd).

out = R(bf16(x * r * w)) with r = 1 / sqrt(mean(x^2) + eps) over the 128 values of a head, and R(y) = y*cos + S(y)*sin (S swaps the two halves, see rotate.py).
A head is 4 tiles wide and a tile row of a head needs nothing from any other one, so one core can take it through all the steps. The kernels read tile i and write tile i:
in (.., L, heads*128) tile order that is head by head within a tile row, so nothing is reshuffled.
The stock path takes three programs each way (restack, norm, rotate) and reads the rotary tables once per head. The tables are the same for every head: here each core
keeps the few table rows it needs, and they come as halves, (L, 64) each: cos = [c, c], sin = [-s, s].

Every step rounds exactly like the stock one. What decides the bits:
- the sum of squares runs over the columns in order in two chains (even and odd columns) that are added at the end, with fused multiply-adds, on the transposed tiles
- the norm is rounded to bf16 before the rotation, ties away from zero like the packer
- the row sum of the backward adds column vectors from the right, then lanes at distance 4, 2, 1
The stock norm shares a row between several cores when there are fewer rows than cores and then sums in another order, so tiny inputs may differ in the last digit.
Results below about 1e-34 may differ too: there the stock rotation can round the wrong way."""
import torch

from p150a_kernels.runtime import launch as core

D = 128
plain = lambda t: t if t.is_contiguous() and t.storage_offset() == 0 else t.clone(memory_format=torch.contiguous_format)
_OPS = {}

_COMMON = """
#ifdef TRISC_MATH
#include "ckernel_sfpu_sqrt.h"
namespace nr {
constexpr uint32_t group(uint32_t r) { return (r >> 2) * 16 + (r & 3) * 2; }   // 4 rows
constexpr uint32_t column(uint32_t c) { return (c & 1) + (c >> 1) * 8; }        // the even or odd columns of a face
sfpi_inline sfpi::vFloat to_bf16(sfpi::vFloat v) { return sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest); }
sfpi_inline sfpi::vFloat fused(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) { return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), 0); }
// a + b where a is a product that has to be rounded first
sfpi_inline sfpi::vFloat plus(sfpi::vFloat a, sfpi::vFloat b) { return fused(sfpi::vFloat(1.0f), a, b); }
// The 32 lanes of v hold one value per column (as after a transpose of the first row). Writes that row to `rows` groups of 4 equal rows.
sfpi_inline void spread(sfpi::vFloat v, uint32_t at, uint32_t rows) {
    sfpi::vFloat a = v, b = v, c = v, d = v, e = v, f = v, g = v, h = v;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
#pragma GCC unroll 8
    for (uint32_t r = 0; r < rows; r++) {
        sfpi::dst_reg[at + group(r) + column(0)] = a;
        sfpi::dst_reg[at + group(r) + column(1)] = b;
        sfpi::dst_reg[at + group(r) + column(2)] = c;
        sfpi::dst_reg[at + group(r) + column(3)] = d;
    }
}
template <uint32_t T, uint32_t I, uint32_t J>
inline void squares() {
    constexpr uint32_t at = T * 64 + I * 32 + J * 4;
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, at);
    TTI_SFPLOAD(p_sfpu::LREG1, 0, ADDR_MOD_7, at + 2);
    TTI_SFPLOAD(p_sfpu::LREG2, 0, ADDR_MOD_7, at + 16);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, at + 18);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG6, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::LREG6, p_sfpu::LREG6, 0);
    TTI_SFPNOP;
}
template <uint32_t T>
inline void squares_of_tile() {
    squares<T, 0, 0>(); squares<T, 0, 1>(); squares<T, 0, 2>(); squares<T, 0, 3>();
    squares<T, 1, 0>(); squares<T, 1, 1>(); squares<T, 1, 2>(); squares<T, 1, 3>();
}
}  // namespace nr
#endif
"""

_FN = {
    # slots 0 to 3: the transposed tiles of a head. Leaves the sum of squares per row in the first vector of slot 0
    "nr_sum": """
inline void nr_sum(uint32_t, uint32_t, uint32_t) {
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    nr::squares_of_tile<0>();
    nr::squares_of_tile<1>();
    nr::squares_of_tile<2>();
    nr::squares_of_tile<3>();
    TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG5, 0, ADDR_MOD_7, 0);
    TTI_SFPNOP;
}""",
    # slot 0: every row becomes r of the 32 rows. Unpacked transposed, every column is r of its row
    "nr_root": """
inline void nr_root(uint32_t, uint32_t, uint32_t) {
    sfpi::vFloat v = sfpi::dst_reg[0];
    v = v * sfpi::vFloat(NR_INV_W);
    v = nr::plus(v, sfpi::vFloat(NR_EPS));
    v = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(v);
    nr::spread(v, 0, 8);
}""",
    # slots 0 and 1: the weight tiles of the two halves (first row). Slot 2: both, 4 equal rows each
    "nr_weight": """
inline void nr_weight(uint32_t, uint32_t, uint32_t) {
    for (uint32_t t = 0; t < 2; t++) {
        sfpi::vFloat a = sfpi::dst_reg[t * 32 + nr::column(0)], b = sfpi::dst_reg[t * 32 + nr::column(1)];
        sfpi::vFloat c = sfpi::dst_reg[t * 32 + nr::column(2)], d = sfpi::dst_reg[t * 32 + nr::column(3)];
        sfpi::vFloat e = a, f = b, g = c, h = d;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);  // a: the 32 columns of the first row
        nr::spread(a, 64 + nr::group(t), 1);
    }
}""",
    # slots 0 and 1: x of the two halves, 2: r, 3: weight. x -> bf16(x * r * w)
    "nr_scale": """
inline void nr_scale(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; g++) {
        const sfpi::vFloat r = sfpi::dst_reg[64 + nr::group(g)];
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; c++) {
#pragma GCC unroll 2
            for (uint32_t t = 0; t < 2; t++) {
                sfpi::vFloat v = sfpi::dst_reg[t * 32 + nr::group(g) + nr::column(c)];
                v = v * r;
                v = v * sfpi::dst_reg[96 + nr::group(t) + nr::column(c)];
                sfpi::dst_reg[t * 32 + nr::group(g) + nr::column(c)] = nr::to_bf16(v);
            }
        }
    }
}""",
    # slots 0 and 1: the two halves, 2: cos, 3: sin. (a, b) -> (a cos - b sin, b cos + a sin), or with -sin in the backward and then rounded to bf16
    "nr_turn": """
inline void nr_turn(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; i++) {
        const sfpi::vFloat a = sfpi::dst_reg[i], b = sfpi::dst_reg[32 + i];
        const sfpi::vFloat c = sfpi::dst_reg[64 + i], s = sfpi::dst_reg[96 + i];
        sfpi::vFloat ac = a * c, bs = b * s, bc = b * c, as = a * s;
        if constexpr (NR_BACK) {
            sfpi::dst_reg[i] = nr::to_bf16(nr::plus(ac, bs));
            sfpi::dst_reg[32 + i] = nr::to_bf16(nr::plus(bc, -as));
        } else {
            sfpi::dst_reg[i] = nr::plus(ac, -bs);
            sfpi::dst_reg[32 + i] = nr::plus(bc, as);
        }
    }
}""",
    # slots 0 and 1: the gradient of the norm, 2: r, 3: weight. d -> d * w * r
    "nr_grad": """
inline void nr_grad(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; g++) {
        const sfpi::vFloat r = sfpi::dst_reg[64 + nr::group(g)];
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; c++) {
#pragma GCC unroll 2
            for (uint32_t t = 0; t < 2; t++) {
                sfpi::vFloat v = sfpi::dst_reg[t * 32 + nr::group(g) + nr::column(c)];
                v = v * sfpi::dst_reg[96 + nr::group(t) + nr::column(c)];
                sfpi::dst_reg[t * 32 + nr::group(g) + nr::column(c)] = v * r;
            }
        }
    }
}""",
    "nr_zero": """
inline void nr_zero(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; i++) {
        sfpi::dst_reg[96 + i] = 0.0f;
    }
}""",
    # slot 0: d * w * r, 1: x, 2: r, 3: running sum. sum += slot 0 * (x * r)
    "nr_dot": """
inline void nr_dot(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; g++) {
        const sfpi::vFloat r = sfpi::dst_reg[64 + nr::group(g)];
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t at = nr::group(g) + nr::column(c);
            sfpi::vFloat v = sfpi::dst_reg[32 + at];
            v = v * r;
            sfpi::dst_reg[96 + at] = nr::fused(sfpi::dst_reg[at], v, sfpi::dst_reg[96 + at]);
        }
    }
}""",
    # slot 3: the sums per column -> their row sum / 128, next to r in slot 2
    "nr_row": """
inline void nr_row(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; g++) {
        sfpi::vFloat a = sfpi::dst_reg[96 + nr::group(g) + nr::column(2)];
        a = a + sfpi::dst_reg[96 + nr::group(g) + nr::column(3)];
        a = sfpi::vFloat(sfpi::dst_reg[96 + nr::group(g) + nr::column(1)]) + a;
        a = sfpi::vFloat(sfpi::dst_reg[96 + nr::group(g) + nr::column(0)]) + a;
        sfpi::vFloat t = sfpi::subvec_shflror1(a);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        a = a + t;
        t = sfpi::subvec_shflror1(a);
        t = sfpi::subvec_shflror1(t);
        a = a + t;
        t = sfpi::subvec_shflror1(a);
        a = a + t;
        sfpi::dst_reg[64 + nr::group(g) + nr::column(1)] = a * sfpi::vFloat(NR_INV_W);
    }
}""",
    # slot 0: d * w * r, 1: x, 2: r and the row sums. slot 0 - (x * r) * sum
    "nr_last": """
inline void nr_last(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; g++) {
        const sfpi::vFloat r = sfpi::dst_reg[64 + nr::group(g)], b = sfpi::dst_reg[64 + nr::group(g) + nr::column(1)];
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t at = nr::group(g) + nr::column(c);
            sfpi::vFloat v = sfpi::dst_reg[32 + at];
            v = v * r;
            v = v * b;
            sfpi::dst_reg[at] = nr::plus(-v, sfpi::dst_reg[at]);
        }
    }
}""",
}


def table_rows(groups, heads, cores):
    """The most table rows one core can touch: its share of the groups, starting anywhere within a row of heads."""
    share = -(-groups // cores)
    return min((share + heads - 2) // heads + 1, groups // heads)


def template(back, ring=3):
    """One group = the 4 tiles of a head in a tile row. Halves are handled in pairs (tile k and tile k + 2)."""
    from kohakutt.dsl import metal as km

    common = km.CppFn("nr_common", _COMMON)
    fn = {n: km.SfpuFn(n, f"#ifdef TRISC_MATH{code}\n#endif\n") for n, code in _FN.items()}

    @km.program("p150a_norm_rotate_bwd" if back else "p150a_norm_rotate")
    def program(p, x: km.TensorRef, d: km.TensorRef, weight: km.TensorRef, cos: km.TensorRef, sin: km.TensorRef, out: km.Out, eps: km.Static, rows: km.Static):
        start, count = p.split(p.runtime("groups"), min_per_core=1)
        heads, table_rows = p.runtime("heads"), p.runtime("table_rows")
        cb_x = p.cb(0, like=x, pages=4 * ring, name="x")
        cb_d = p.cb(1, like=d, pages=4 * ring if back else 1, name="d")
        cb_c, cb_s = p.cb(2, like=cos, pages=2 * rows, name="cos"), p.cb(3, like=sin, pages=2 * rows, name="sin")
        cb_w = p.cb(4, like=weight, pages=4, name="weight")
        cb_r, cb_wc = p.cb(5, like=cos, pages=1, name="root"), p.cb(6, like=cos, pages=2, name="weight2")
        cb_g, cb_b = p.cb(7, like=cos, pages=4 if back else 1, name="grad"), p.cb(8, like=cos, pages=1, name="state")
        cb_out = p.cb(16, like=out, pages=4 * ring, name="out")

        @p.dm0
        def reader(k):
            ws = cb_w.reserve(4)
            for j in range(4):
                k.read(weight.page(j), ws[j])
            k.reads_done()
            cb_w.push(4)
            cs, ss = cb_c.reserve(2 * rows), cb_s.reserve(2 * rows)
            for r in range(rows):
                row = k.let("row", km.min(start // heads + r, table_rows - 1))  # a core may need fewer rows than it has room for
                for j in range(2):
                    k.read(cos.page(row * 2 + j), cs[2 * r + j])
                    k.read(sin.page(row * 2 + j), ss[2 * r + j])
            k.reads_done()
            cb_c.push(2 * rows)
            cb_s.push(2 * rows)
            for i in k.range(count):
                t = k.let("t", start + i)
                xs = cb_x.reserve(4)
                if back:
                    ds = cb_d.reserve(4)
                for j in range(4):
                    k.read(x.page(t * 4 + j), xs[j])
                    if back:
                        k.read(d.page(t * 4 + j), ds[j])
                k.reads_done()
                cb_x.push(4)
                if back:
                    cb_d.push(4)

        wide = [cb_c, cb_s, cb_r, cb_wc, *([cb_g, cb_b] if back else []), *([cb_w] if weight.dtype == "float32" else [])]

        @p.compute(fp32_dest=True, unpack_fp32=wide)
        def compute(c):
            c.macro("NR_EPS", f"{float(eps).hex()}f")
            c.macro("NR_INV_W", f"{(1.0 / D).hex()}f")
            c.macro("NR_BACK", "true" if back else "false")
            c.helper(common)
            c.startup(cb_x, None, cb_out)

            def load(cb, *pairs, how="copy"):
                c.srca_format(cb)
                c.init(how, cb)
                for index, slot in pairs:
                    (c.copy if how == "copy" else c.transpose)(cb, index, slot)

            def run(name):
                c.sfpu(fn[name], 0, 1, 0, mode="none")

            c.init("rsqrt")  # the constants of the root; the other functions need no setup of their own
            cb_w.wait(4)
            cb_wc.reserve(2)
            for k in range(2):
                with c.registers():
                    load(cb_w, (k, 0), (k + 2, 1))
                    run("nr_weight")
                    c.pack_format(cb_wc)
                    c.pack(2, cb_wc, at=k)
            cb_wc.push(2)
            cb_w.pop(4)
            cb_wc.wait(2)
            cb_c.wait(2 * rows)
            cb_s.wait(2 * rows)
            for i in c.range(count):
                at = c.let("at", ((start + i) // heads - start // heads) * 2)
                turn = lambda k: (at + k).bounded(0, 2 * rows)
                cb_x.wait(4)
                with c.registers():
                    load(cb_x, *((j, j) for j in range(4)), how="transpose")
                    run("nr_sum")
                    run("nr_root")
                    cb_r.reserve(1)
                    c.pack_format(cb_r)
                    c.pack(0, cb_r)
                cb_r.push(1)
                cb_r.wait(1)
                if not back:
                    cb_out.reserve(4)
                    for k in range(2):
                        with c.registers():
                            load(cb_x, (k, 0), (k + 2, 1))
                            load(cb_r, (0, 2), how="transpose")
                            load(cb_wc, (k, 3))
                            run("nr_scale")
                            load(cb_c, (turn(k), 2))
                            load(cb_s, (turn(k), 3))
                            run("nr_turn")
                            c.pack_format(cb_out)
                            c.pack(0, cb_out, at=k)
                            c.pack(1, cb_out, at=k + 2)
                    cb_out.push(4)
                else:
                    cb_d.wait(4)
                    cb_g.reserve(4)
                    for k in range(2):
                        with c.registers():
                            load(cb_d, (k, 0), (k + 2, 1))
                            load(cb_c, (turn(k), 2))
                            load(cb_s, (turn(k), 3))
                            run("nr_turn")
                            load(cb_r, (0, 2), how="transpose")
                            load(cb_wc, (k, 3))
                            run("nr_grad")
                            c.pack_format(cb_g)
                            c.pack(0, cb_g, at=k)
                            c.pack(1, cb_g, at=k + 2)
                    cb_g.push(4)
                    cb_d.pop(4)
                    cb_g.wait(4)
                    with c.registers():
                        run("nr_zero")
                        load(cb_r, (0, 2), how="transpose")
                        for j in range(4):
                            load(cb_g, (j, 0))
                            load(cb_x, (j, 1))
                            run("nr_dot")
                        run("nr_row")
                        cb_b.reserve(1)
                        c.pack_format(cb_b)
                        c.pack(2, cb_b)
                    cb_b.push(1)
                    cb_b.wait(1)
                    for j in range(4):
                        with c.registers():
                            load(cb_g, (j, 0))
                            load(cb_x, (j, 1))
                            load(cb_b, (0, 2))
                            run("nr_last")
                            cb_out.reserve(1)
                            c.pack_format(cb_out)
                            c.pack(0, cb_out)
                        cb_out.push(1)
                    cb_b.pop(1)
                    cb_g.pop(4)
                cb_r.pop(1)
                cb_x.pop(4)
            cb_c.pop(2 * rows)
            cb_s.pop(2 * rows)
            cb_wc.pop(2)

        @p.dm1
        def writer(k):
            for i in k.range(count):
                t = k.let("t", (start + i) * 4)
                cb_out.wait(4)
                for j in range(4):
                    k.write(cb_out, out.page(t + j), j)
                k.flushed()
                cb_out.pop(4)
            k.writes_done()

    return program


def _op(back):
    if back in _OPS:
        return _OPS[back]
    import kohakutt.kernels as kk
    from kohakutt.dsl import metal as km

    def launch(x, d, weight, cos, sin, eps):
        groups, heads = kk.tile_count(x) // 4, x.shape[-1] // D
        cols, lines = kk.grid()
        return km.Call(inputs={"x": x, "d": d, "weight": weight, "cos": cos, "sin": sin}, outputs={"out": (list(x.shape), x.dtype)}, static={"eps": eps, "rows": table_rows(groups, heads, cols * lines)},
                       runtime={"groups": groups, "heads": heads, "table_rows": groups // heads})

    name = "norm_rotate_bwd" if back else "norm_rotate"
    launch.__name__ = name
    _OPS[back] = km.op(f"p150a_tiles::{name}(Tensor x, Tensor d, Tensor weight, Tensor cos, Tensor sin, float eps) -> Tensor", template(back))(launch).op
    return _OPS[back]


def norm_rotate(x, weight, cos, sin, eps):
    x = plain(x)
    return _op(False)(x, x, plain(weight), cos, sin, eps)


def norm_rotate_bwd(d, x, weight, cos, sin, eps):
    return _op(True)(plain(x), plain(d), plain(weight), cos, sin, eps)
