"""The middle of an accurate attention backward in one device kernel (p150a_tiles::softmax_bwd).

From the scores S = Q K^T and T = dO V^T (both fp32, [.., L, W]) it makes P = softmax(S * scale + drop) and dS = P * (T - rowsum(P * T)) * scale.
The row sum comes from the very P and T that are subtracted afterwards. The fused attention backward takes it from the stored output, which is rounded to bf16, and for a query
that looks almost only at one token the difference T - rowsum then drowns in that rounding.

The stock path takes eight programs and writes six L x W tables to DRAM. Here a core holds one tile row of S and T in L1 and goes over it three times: maximum, sums, result.
All steps run on the vector unit in fp32, also the sums over the columns (the matrix unit would read its inputs with fewer digits).

One register tile keeps the values per row of the three passes. A tile has 8 groups of 4 rows with 4 vectors each (even and odd columns of the left and right half), so
each group has room for the maximum, the sum of e, the sum of e*T and one spare. drop (0 or a large negative number per column) is stored in the same compact way:
one tile holds 8 column tiles, see compact()."""
import torch

from ... import registry

_OP = None

_SFPU = """
#ifdef TRISC_MATH
namespace sb {
constexpr uint32_t group(uint32_t r) { return (r >> 2) * 16 + (r & 3) * 2; }
constexpr uint32_t column(uint32_t c) { return (c & 1) + (c >> 1) * 8; }
sfpi_inline sfpi::vFloat rotate(sfpi::vFloat v) { return sfpi::vFloat(sfpi::subvec_shflror1(v)); }
// Every lane gets the sum (maximum) of the 8 lanes of its row.
template <bool MAX>
sfpi_inline sfpi::vFloat join(sfpi::vFloat a, sfpi::vFloat b) {
    if constexpr (MAX) {
        v_if (b > a) { a = b; }
        v_endif;
        return a;
    } else {
        return a + b;
    }
}
template <bool MAX>
sfpi_inline sfpi::vFloat spread(sfpi::vFloat v) {
    sfpi::vFloat t = rotate(v);
    v = join<MAX>(v, t);
    t = rotate(rotate(v));
    v = join<MAX>(v, t);
    t = rotate(rotate(rotate(rotate(v))));
    return join<MAX>(v, t);
}
template <bool DROP>
sfpi_inline sfpi::vFloat score(uint32_t s, uint32_t r, uint32_t c, uint32_t drop, uint32_t at) {
    sfpi::vFloat v = sfpi::dst_reg[s * 32 + group(r) + column(c)];
    v = v * sfpi::vFloat(SCALE);
    if constexpr (DROP) {
        sfpi::vFloat m = sfpi::dst_reg[drop * 32 + group(at) + column(c)];
        v = v + m;
    }
    return v;
}
}  // namespace sb
#endif
"""

_START = """
#ifdef TRISC_MATH
inline void sb_start(uint32_t state, uint32_t, uint32_t) {
    for (uint32_t r = 0; r < 8; r++) {
        sfpi::dst_reg[state * 32 + sb::group(r)] = sfpi::vFloat(-3.0e38f);
        sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(1)] = sfpi::vFloat(0.0f);
        sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(2)] = sfpi::vFloat(0.0f);
        sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(3)] = sfpi::vFloat(0.0f);
    }
}
#endif
"""

_MAX = """
#ifdef TRISC_MATH
inline void sb_max(uint32_t s, uint32_t state, uint32_t, uint32_t drop, uint32_t at) {
#pragma GCC unroll 8
    for (uint32_t r = 0; r < 8; r++) {
        sfpi::vFloat m = sfpi::dst_reg[state * 32 + sb::group(r)];
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; c++) {
            sfpi::vFloat v = sb::score<HAS_DROP>(s, r, c, drop, at);
            m = sb::join<true>(m, v);
        }
        sfpi::dst_reg[state * 32 + sb::group(r)] = m;
    }
}
inline void sb_max_end(uint32_t state, uint32_t, uint32_t) {
    for (uint32_t r = 0; r < 8; r++) {
        sfpi::vFloat m = sfpi::dst_reg[state * 32 + sb::group(r)];
        sfpi::dst_reg[state * 32 + sb::group(r)] = sb::spread<true>(m);
    }
}
#endif
"""

_SUM = """
#ifdef TRISC_MATH
inline void sb_sum(uint32_t s, uint32_t t, uint32_t, uint32_t state, uint32_t drop, uint32_t at) {
#pragma GCC unroll 8
    for (uint32_t r = 0; r < 8; r++) {
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; c++) {
            sfpi::vFloat e = sb::score<HAS_DROP>(s, r, c, drop, at);
            sfpi::vFloat m = sfpi::dst_reg[state * 32 + sb::group(r)];
            e = ckernel::sfpu::_sfpu_exp_accurate_<true>(e - m);
            sfpi::vFloat z = sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(1)];
            sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(1)] = z + e;
            sfpi::vFloat n = sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(2)];
            sfpi::vFloat g = sfpi::dst_reg[t * 32 + sb::group(r) + sb::column(c)];
            sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(2)] = n + e * g;
        }
    }
}
// sum of e -> its reciprocal, sum of e*T -> the row sum of P*T
inline void sb_sum_end(uint32_t state, uint32_t, uint32_t) {
    for (uint32_t r = 0; r < 8; r++) {
        sfpi::vFloat z = sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(1)];
        z = sb::spread<false>(z);
        z = ckernel::sfpu::sfpu_reciprocal<false>(z);
        sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(1)] = z;
        sfpi::vFloat n = sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(2)];
        n = sb::spread<false>(n);
        z = sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(1)];
        sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(2)] = n * z;
    }
}
#endif
"""

_LAST = """
#ifdef TRISC_MATH
inline void sb_last(uint32_t s, uint32_t t, uint32_t, uint32_t state, uint32_t drop, uint32_t at) {
#pragma GCC unroll 8
    for (uint32_t r = 0; r < 8; r++) {
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; c++) {
            sfpi::vFloat e = sb::score<HAS_DROP>(s, r, c, drop, at);
            sfpi::vFloat m = sfpi::dst_reg[state * 32 + sb::group(r)];
            e = ckernel::sfpu::_sfpu_exp_accurate_<true>(e - m);
            sfpi::vFloat z = sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(1)];
            e = e * z;
            sfpi::dst_reg[s * 32 + sb::group(r) + sb::column(c)] = e;
            sfpi::vFloat g = sfpi::dst_reg[t * 32 + sb::group(r) + sb::column(c)];
            sfpi::vFloat d = sfpi::dst_reg[state * 32 + sb::group(r) + sb::column(2)];
            g = g - d;
            g = e * g;
            sfpi::dst_reg[t * 32 + sb::group(r) + sb::column(c)] = g * sfpi::vFloat(SCALE);
        }
    }
}
#endif
"""


def read_block(width):
    """Pages read before waiting for them: 5 to 13, whichever leaves the smallest rest, the largest of those. At least 2: with a single page the DSL check of the last pass fails."""
    return max(width, 2) if width < 5 else min(range(5, min(width, 13) + 1), key=lambda b: (-width % b, -b))


RING = 4  # pages of each output buffer


def pages(width, masked):
    """fp32 tiles in L1 for a row of `width` column tiles."""
    block = read_block(width)
    return 2 * -(-width // block) * block + (width + 7) // 8 * masked + 1 + 2 * RING


def template(ring=RING):
    from kohakutt.dsl import metal as km

    helper = km.CppFn("sb_common", _SFPU)
    start, top, total, last = (km.SfpuFn(n, code) for n, code in (("sb_start", _START), ("sb_max", _MAX), ("sb_sum", _SUM), ("sb_last", _LAST)))
    top_end, total_end = km.SfpuFn("sb_max_end", ""), km.SfpuFn("sb_sum_end", "")

    @km.program("p150a_softmax_bwd")
    def program(p, s: km.TensorRef, t: km.TensorRef, drop: km.TensorRef, prob: km.Out, grad: km.Out, scale: km.Static, masked: km.Static, width: km.Static):
        first, count = p.split(p.runtime("rows"), min_per_core=1)
        n_drop = (width + 7) // 8
        block = read_block(width)
        padded = -(-width // block) * block
        cb_s, cb_t = p.cb(0, like=s, pages=padded, name="s"), p.cb(1, like=t, pages=padded, name="t")
        cb_d = p.cb(2, like=drop, pages=n_drop if masked else 1, name="drop")
        cb_state = p.cb(3, like=s, pages=1, name="state")
        cb_p, cb_g = p.cb(16, like=prob, pages=ring, name="prob"), p.cb(17, like=grad, pages=ring, name="grad")

        @p.dm0
        def reader(k):
            if masked:
                ds = cb_d.reserve(n_drop)
                for j in k.range(n_drop):
                    k.read(drop.page(j), ds[j])
                k.reads_done()
                cb_d.push(n_drop)
            for r in k.range(count):
                for b in k.range(padded // block):
                    ss, ts = cb_s.reserve(block), cb_t.reserve(block)
                    for j in k.range(block):
                        page = k.let("page", (first + r) * width + km.min(b * block + j, width - 1))  # places past the row repeat its last tile and are not used
                        k.read(s.page(page), ss[j])
                        k.read(t.page(page), ts[j])
                    k.reads_done()
                    cb_s.push(block)
                    cb_t.push(block)

        @p.compute(fp32_dest=True, unpack_fp32=[cb_s, cb_t, cb_state, *([cb_d] if masked else [])])
        def compute(c):
            c.macro("SCALE", f"{float(scale).hex()}f")
            c.macro("HAS_DROP", "true" if masked else "false")
            c.helper(helper)
            c.startup(cb_s, cb_t, cb_p)
            if masked:
                cb_d.wait(n_drop)

            # All inputs are fp32, and unpacking and the vector unit keep their own setup, so each is set once. "silu" sets the constant of the reciprocal
            c.init("copy", cb_s)
            c.init("silu")
            load = c.copy

            for _ in c.range(count):
                cb_s.wait(padded)
                cb_t.wait(padded)
                with c.registers():
                    c.sfpu(start, 2, 2, 2, mode="none")
                    for j in c.range(width):
                        load(cb_s, j, 0)
                        if masked:
                            load(cb_d, (j // 8).bounded(0, n_drop), 3)
                        c.sfpu(top, 0, 2, 2, mode="none", args=(3, j % 8))
                    c.sfpu(top_end, 2, 2, 2, mode="none")
                    for j in c.range(width):
                        load(cb_s, j, 0)
                        load(cb_t, j, 1)
                        if masked:
                            load(cb_d, (j // 8).bounded(0, n_drop), 3)
                        c.sfpu(total, 0, 1, 0, mode="none", args=(2, 3, j % 8))
                    c.sfpu(total_end, 2, 2, 2, mode="none")
                    cb_state.reserve(1)
                    c.pack(2, cb_state, at=0)
                cb_state.push(1)
                cb_state.wait(1)
                for j in c.range(width):
                    with c.registers():
                        load(cb_s, 0, 0)
                        load(cb_t, 0, 1)
                        load(cb_state, 0, 2)
                        if masked:
                            load(cb_d, (j // 8).bounded(0, n_drop), 3)
                        c.sfpu(last, 0, 1, 0, mode="none", args=(2, 3, j % 8))
                        cb_p.reserve(1)
                        c.pack(0, cb_p)
                        cb_g.reserve(1)
                        c.pack(1, cb_g)
                    cb_p.push(1)
                    cb_g.push(1)
                    cb_s.pop(1)
                    cb_t.pop(1)
                if padded > width:
                    for _ in c.range(padded - width):
                        cb_s.pop(1)
                        cb_t.pop(1)
                cb_state.pop(1)
            if masked:
                cb_d.pop(n_drop)

        @p.dm1
        def writer(k):
            for r in k.range(count):
                for j in k.range(width):
                    cb_p.wait(1)
                    cb_g.wait(1)
                    page = k.let("page", (first + r) * width + j)
                    k.write(cb_p, prob.page(page), 0)
                    k.write(cb_g, grad.page(page), 0)
                    k.flushed()
                    cb_p.pop(1)
                    cb_g.pop(1)
            k.writes_done()

    return program


def _op():
    global _OP
    if _OP is None:
        registry.require("kohakutt")
        import kohakutt.kernels as kk
        from kohakutt.dsl import metal as km

        @km.op("p150a_tiles::softmax_bwd(Tensor s, Tensor t, Tensor drop, float scale, bool masked) -> (Tensor, Tensor)", template())
        def launch(s, t, drop, scale, masked):
            width = s.shape[-1] // 32
            return km.Call(inputs={"s": s, "t": t, "drop": drop}, outputs={"prob": (list(s.shape), s.dtype), "grad": (list(s.shape), s.dtype)},
                           runtime={"rows": kk.tile_count(s) // width}, static={"scale": scale, "masked": masked, "width": width})

        _OP = launch.op
    return _OP


def compact(drop):
    """(L,) values per column -> [L / 8, 32], the layout described at the top: the 32 values of a column tile stand in 4 equal rows. L is a multiple of 32."""
    n = drop.numel() // 32
    rows = drop.reshape(n, 1, 32).expand(n, 4, 32).reshape(n * 4, 32)
    return rows.contiguous()


def softmax_bwd(s, t, scale, drop=None):
    """(P, dS). drop: compact() of the values added to the scores."""
    masked = drop is not None
    return _op()(s, t, drop if masked else s, scale, masked)
