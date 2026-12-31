# Forward and backward

English | [한국어](forward-backward.ko.md)

The kernels compute values. They do not know what a gradient belongs to. In Python the gradients are connected in `python/p150a_kernels/autograd/`. A training in C++ connects them itself, and the tables below say how: which call computes a gradient, what has to be kept from the forward, and which sizes work.

The names are the functions of `cpp/include/p150a/run.hpp`. `requests.hpp` describes every argument.

- `d` is the gradient of the output, with the shape and the format of the output unless the table says otherwise.
- `T` is a number of rows that is a multiple of 32. `[.., T, K]` can have any dimensions in front.
- `{W, true}` is a `Matrix` that is stored transposed. PyTorch stores the weight of a linear layer like this, as `[N, K]`.
- A weight that is trained is among the tensors to keep, too.
- The tables leave out the fidelity. Every matrix, LoRA and LoKr kernel needs one, and a call without it is refused. Pass the one of the operation whose bits you want to match, for example HiFi2.

## Matrix products and adapters

| Forward | Backward | Keep |
|---|---|---|
| **Linear, W frozen.** `y = x W^T`, x `[.., M, K]`, W `[N, K]`: `tile_map_gemm({x}, {W, true})` gives `[.., M, N]` | dx `[.., M, K]` = `tile_map_gemm({d}, {W})` | W |
| **LoRA down.** `h = x A^T`, A fp32 `[R, K]`: `tile_map_gemm({x}, {A, true})` with `out` fp32 gives `[.., M, R]` | adapter part of dx = `tile_map_gemm({dh}, {A})`. dA `[R, K]` = `token_gram(dh, x, R, K)` | x, A |
| **LoRA up with the base product.** `y = x W^T + h B^T`, B fp32 `[N, R]`: `sum_gemm({{x, {W, true}, bf16}, {h, {B, true}, fp32}})` with `out` bf16 | `lora_up_bwd(d, h, {B, true})` gives dh `[.., T, R]` and dB `[N, R]`, fp32. All of dx in one program: `sum_gemm({{d, {W}}, {dh, {A}, bf16}})` | h, A, B, W |
| **LoKr, S ≥ R.** `mm_mix(x, w, w1, Q, sizes)` with `save_z` gives y `[.., T, P * R]` and Z `[T/32, Q * 32, R]`. The base output can be passed as `addend` | dx and dw2: `lokr_fused(d, x, w1, w)`. dw1: `diagonals(slice_gram(d, Z, P, Q, R), scale)`, see below | x, w1, w2, Z |
| **LoKr, S < R.** Z `[T/32, P * 32, S]` = `mix(x, w1)` with the slices `flat`, then y = `mm_mix(Z, w, none, P, sizes)` | dx and V `[T/32, P * 32, S]`: `mm_mix(d, w', w1, P, shape of x)` with `flip` and `save_z`. dw1: `diagonals(slice_gram(V, x, P, Q, S), scale)`. dw2 `[R, S]`: `token_gram(d, Z, R, S)` | x, w1, w2, Z |

LoKr is `y = x kron(w1, w2)^T` with x `[.., T, Q * S]`, w1 fp32 `[P, Q]` and w2 fp32 `[R, S]`. `w` is w2 transposed: `{w2, true}` for a w2 stored as `[R, S]`. `w'` is the other direction, `{w2}`.

| Kernel | Sizes in the forward | Sizes in the backward |
|---|---|---|
| Linear | K a multiple of 32 | N a multiple of 32, because N is the K of that product |
| LoRA down | K a multiple of 32 | R, K and the rows a multiple of 32 |
| LoRA up | K and R a multiple of 32. All weights of a sum are stored in the same direction | N and the rows a multiple of 32, R from 1 to 256. Larger ranks, multiples of 32, take `lora_up_bwd_separate`: two programs, and dB always comes back as `[R, N]` |
| LoKr | S, R and the rows a multiple of 32, P and Q up to 16 | the same |

A size can work in the forward and not in the backward. `[64, 64] x [64, 33]` is one: in its backward 33 would be K.

A layout that fits into L1 has to exist as well. `plan()` answers that without a card.

## Attention

The forward is the one of the framework. Both kernels return dq, dk and dv.

| Backward | Takes | Keep |
|---|---|---|
| `ordinary_attention_bwd`: one lap, bf16 | g, q, k, v and the output of the forward in bf16, `lse` in fp32, the fidelity of the forward, scale, mask | q, k, v, output, `lse` |
| `precise_attention_bwd`: two laps, fp32, always HiFi4 | g, q, k, v in fp32, scale, mask | q, k, v |

- Shapes: q and g `[H, L, D]`, k and v `[KV, L, D]`, H a multiple of KV, D a multiple of 32, L at least 65. L does not have to be a multiple of 32.
- With the heads of a token side by side (`joined`, ordinary only) the tensors are `[1, N, H * D]` and not `[N, H, D]`. N is the number of tokens rounded up to 32, and k has as many heads as q.
- The mask is not a bool. It is bf16 `[1, L]`: 0 for a key that may be looked at, -1e30 for one that may not. Every query sees the same keys. A mask that differs between the queries (causal) is not possible.
- `lse[h, i]` is the logarithm of the sum over j of `exp(scale * q_i k_j)`, without the masked keys. It and the output have to come from the same forward in the same fidelity. Nothing can check that.
- If the attention of your framework does not return `lse`, use the precise kernel. It computes the scores again in fp32 and HiFi4. So its gradients are not bit-identical to those of a forward in bf16.
- If the mask hides every key, both kernels give 0 for all gradients, also when `lse` or the output of the forward is NaN.

## Other layers

All tensors are bf16 unless the table says otherwise. A vector is `(1, .., 1, C)`.

| Forward | Backward | Keep |
|---|---|---|
| `silu(x)`: the framework | `elementwise(silu_bwd, {d, x})` | x |
| `silu(u) v`: `elementwise(swiglu, {u, v})` | `elementwise(swiglu_bwd, {d, u, v})` gives du, dv | u, v |
| `y sigmoid(z)`: `elementwise(gate, {y, z})` | `elementwise(gate_bwd, {d, y, z})` gives dy, dz | y, z |
| `h + a z`, a vector: `elementwise(gated_add, {h, z}, {a})` | dh = d. `scale_bwd(d, z, a, false)` gives dz and da | z, a |
| `a n + b`, a and b vectors: `elementwise(modulate, {n}, {a, b})` | `scale_bwd(d, n, a, true)` gives dn, da and db. db has the shape of a | n, a, shape of b |
| SiTU, `[.., M, 2C]` to `[.., M, C]`: `situ(x, up, gate)` | `situ_bwd(d, x, up, gate)` | x |
| RMS norm and rotary embedding of a query or key: `norm_rotate(x, weight, cos, sin, eps)` | `norm_rotate_bwd(d, x, weight, cos, sin, eps)`. There is no gradient for the weight, it has to be frozen | x, weight, tables |
| Rotary embedding: `rotate(x, cos, sin, sizes)` | `rotate(d, cos, sin', shape of x)`. sin' is sin with the two halves of its 128 columns swapped | tables |
| Tiles into another shape: `retile(x, sizes, format)` | `retile(d, shape of x, format of x)` | nothing |
| `y + e`, e fp32: `add_cast(y, e)` | dy = d. de = d in fp32: `retile(d, shape of e, fp32)` | nothing |

| Kernel | Sizes |
|---|---|
| `silu_bwd`, `swiglu`, `gate` and their backwards | any with at least two dimensions |
| `gated_add` | any with at least two dimensions |
| `modulate` | rows a multiple of 32 |
| `scale_bwd` | one matrix, `[1, .., T, C]`. So `[2, 256, 2048]` works in `modulate` and not in its backward |
| `situ` | 2C a multiple of 64 |
| `norm_rotate` | one sequence, `[1, .., T, heads * 128]`. Weight `[128]` in bf16 or fp32, tables fp32 `[T, 64]`: the first half of cos and the second half of sin |
| `rotate` | heads of 128 values. Tables fp32 `[rows, 128]`, a row for every 128 values of x |
| `retile`, `add_cast` | the last two dimensions multiples of 32 |

## Rules

- **dw1 of LoKr.** `slice_gram` returns `[P * 32, Q * 32]`. dw1`[p, q]` is the sum of the diagonal of tile (p, q), and `diagonals` computes it. Its last digits are not those of PyTorch, where stock matrix products add the diagonal.
- **Adapter scale** (alpha / rank). Multiply one weight with it, B or w1, before you pass it to the kernel, and do it nowhere else. The kernel then returns the gradient for the scaled weight. Multiply that one once more to get the gradient of the weight itself: `diagonals` does it for w1 if you give it the scale, for B it is `ttnn::multiply(dB, scale)`. dh, dA, dw2 and dx already contain the scale. PyTorch does this by itself, C++ does not. The scale is computed from the real rank: alpha / 17 for rank 17, also after it was filled up to 32.
- **Ranks that are not a multiple of 32.** Fill A and B up with zeros to the next multiple, and cut the gradients back. Write the zeros: the hidden part of a tile can hold anything. `lora_up_bwd` takes every rank up to 256 as it is.
- **Direction.** dB and dw2 of `lokr_fused` come back in the direction in which the weight was passed. `token_gram(a, b)` returns `a^T b`. Another direction adds in another order, so in HiFi2 the last digits differ. All weights of one `sum_gemm` or `multi_gemm` have to be stored in the same direction. With PyTorch's storage the forward of LoRA has all of them transposed and the backward none.
- **Rounding.** To get the bits of a stock operation, round where it rounds. The base product of LoRA is rounded to bf16 before the adapter is added (`round` of a `Summand`). `norm_rotate` rounds between the norm and the rotation. The number of tiles that are added before a sum is rounded (`kb`) counts as well.
- **Block.** The requests of `elementwise` and `lora_up_bwd` have a `block`: the tiles a core works on at once (rows of tiles in `lora_up_bwd`), 0 for automatic. Every block of `elementwise` gives the same bits. In `lora_up_bwd` it changes the last digits of dB, and with a B stored as `[N, R]` (`{B, true}`) it is at most 4.
- **Gradients that are added.** If several layers read the same x, add their gradients in the order of the framework. Another order changes the last digits.

`tests/cpp/layers.cpp` computes whole LoRA and LoKr layers in this way, forward and backward, and compares every value with the exact answer.
