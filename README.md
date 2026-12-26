# p150a-kernels

English | [한국어](README.ko.md)

Kernels that speed up LoRA and LoKr training on the Tenstorrent **p150a** (Blackhole). They run on top of Kohaku-TT, a PyTorch backend, and fuse calculations that repeat in transformer training into single device programs, which removes format conversions and DRAM round trips.

- **No loss of precision.** Most kernels return exactly the same bits as the stock operations. The exceptions are listed below.
- **Off by default.** A kernel only runs where you call it.
- Host code and device kernels are written in C++. The kernels marked "no build needed" use the Python kernel DSL of Kohaku-TT instead. There is no model code in this repository.

Design: [docs/architecture.md](docs/architecture.md)

## Training step

Median time of one training step on one p150a with 110 cores and batch 1, version 0.3.0, 2026-12-26. Settings differ between models, so compare only within a table.

- **Stock operations** and **With the kernels**: one image, both measured in turns.
- **500-step training**: median of a real training with the kernels, over all its images and captions, with a check of the gradients for `inf` in every step. \* 2,500 steps instead of 500.
- Pauses to cool the card are not counted. With the kernels the card lowers its clock: [clock and power](docs/results.md#clock-and-power).

**Test environment**

| Item | Value |
|---|---|
| Card | one p150a, 110 cores (11 x 10), batch 1 |
| Card firmware / driver | 19.15.0 / tt-kmd 2.11.0 |
| Clock and power | not changed by us. Full clock 1,350 MHz, average board power limit 300 W |
| Fan | **held low on purpose to keep it quiet**, 55% to 70% (about 3,400 rpm) |
| Host | AMD Ryzen 7 9700X, 32 GB RAM, Ubuntu 24.04 |
| Software | `kohakutt` 0.1.0 (TT-Metal v0.81.1), PyTorch 2.15.0, Python 3.13 |

A warm chip runs at a lower clock, so the same training can be faster with better cooling. MOSS-Image LoRA rank 32 at 1024x1024 took 1.55 s at 60 to 64 °C and 1.63 s at 76 to 80 °C.

### Krea 2

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | Speedup | 500-step training |
|---|---|---|---|---:|---:|---:|---:|
| Krea 2 | LoRA | rank 32 | 1024x1024 | 4.893 s | 3.494 s | 1.40x | 3.471 s |
| Krea 2 | LoRA | rank 32 | 512x512 | 1.324 s | 0.991 s | 1.34x | 1.015 s |
| Krea 2 | LoKr | factor 8 | 1024x1024 | 7.309 s | 4.377 s | 1.67x | 4.358 s |
| Krea 2 | LoKr | factor 8 | 512x512 | 2.043 s | 1.202 s | 1.70x | 1.226 s |
| Krea 2 | LoKr | factor 16 | 1024x1024 | 9.478 s | 4.567 s | 2.08x | - |
| Krea 2 | LoKr | factor 16 | 512x512 | 2.651 s | 1.288 s | 2.06x | - |
| Krea 2 | LoKr | factor 4 | 512x512 | 2.307 s | 1.627 s | 1.42x | - |

Memory, accuracy, and why some attention blocks run in HiFi4: [docs/models/krea2.md](docs/models/krea2.md)

### MOSS-Image

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | Speedup | 500-step training |
|---|---|---|---|---:|---:|---:|---:|
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 6.247 s | 1.631 s | 3.83x | 1.656 s |
| MOSS-Image | LoRA | rank 32 | 512x512 | 1.630 s | 0.368 s | 4.43x | 0.392 s \* |
| MOSS-Image | LoKr | factor 8 | 1024x1024 | 9.035 s | 2.026 s | 4.46x | 2.057 s |
| MOSS-Image | LoKr | factor 8 | 512x512 | 2.929 s | 0.471 s | 6.22x | 0.489 s \* |
| MOSS-Image | LoKr | factor 16 | 1024x1024 | 11.528 s | 1.942 s | 5.94x | 1.973 s |
| MOSS-Image | LoKr | factor 16 | 512x512 | 3.950 s | 0.454 s | 8.70x | 0.472 s \* |

This includes less recomputation on the model side. What saved how much, memory and accuracy: [docs/models/moss.md](docs/models/moss.md)

## Kernels

Times per kernel: [docs/results.md](docs/results.md)

| | Function | What it does | Compared with the stock operations |
|---|---|---|---|
| **Matrix multiplication** | `tile_map_gemm(xs, w)` | Concatenation, head merging and tile permutation inside the matrix multiplication, without copies. Input, weight and output formats can differ | Bit-identical |
|  | `sum_gemm([(x, w), ...])` | A sum of matrix multiplications in one program (base + LoRA) | Bit-identical |
|  | `multi_gemm(x, [w, ...])` | Several multiplications that share one input | Bit-identical when the K blocks match |
| **LoRA** | `lora.lora_up_bwd(g, h, b)` | dH and dB of the LoRA up projection in one program | Differs in the last digits |
|  | `autograd.lora.Down` | LoRA down projection and its gradients straight from a bf16 input, without an fp32 copy | Bit-identical |
| **LoKr** | `autograd.lokr.LoKrTile` | LoKr forward and backward without stacking, unstacking or format conversion | Output and dX bit-identical, dW1 and dW2 differ in the last digits |
|  | `LoKrTile` with `mcast=True` | dX and dW2 in one program. The intermediate never goes to DRAM | dX bit-identical to `LoKrTile` without it |
|  | `LoKrTile` with `base=` | Adds the output of the base layer in the last stage of LoKr | Bit-identical |
| **Element-wise** | `ops.elementwise.silu_bwd(g, x)` | SiLU backward in one program | Bit-identical |
|  | `gated_add(h, g, z)` | `h + g * z` | Bit-identical |
|  | `gated_add(h, g, z, way=1)` | The same with the sum rounded once, to nearest even. The stock sum rounds twice and away from zero, which adds up over the layers of a deep model | Not bit-identical. Same bits as the sum on a CPU |
|  | `gate(y, z)`, `gate_bwd` | `y * sigmoid(z)` and its gradients | Bit-identical |
|  | `swiglu(u, v)`, `swiglu_bwd` | `silu(u) * v` and both gradients | Bit-identical |
|  | `modulate(n, a, b)` | `a * n + b` | Bit-identical |
|  | `scale_bwd(d, z, a, shift)`, or `gated_add` and `modulate` with `bwd=True` | Backward of `gated_add` and `modulate` in one program: `d * a`, the sum of `d * z` and the sum of `d` over the tokens | Bit-identical |
|  | `situ(x, up, gate)`, `situ_bwd` | SiTU, `(B tanh(g/B) sigmoid(g)) * (A tanh(h/A))` with h and g in the two halves of x, and its gradient. fp32 inside, no build needed | Bit-identical |
| **Attention** | `ops.attention.attention_backward(grad, q, k, v, keys=, chunk=)` | dq, dk and dv in fp32 for layers whose queries look almost only at one token, where the usual fused backward is too inaccurate. Softmax, row sums and dS run in one program, no build needed | Not bit-identical. On real inputs the worst error fell from 30% to 0.6% |
|  | `ops.attention.split_heads`, `join_heads` | `[1, L, H*D]` <-> `[H, L, D]` by whole tiles, for any token count | Bit-identical |
|  | `ops.norm.norm_rotate(x, w, cos, sin)`, `norm_rotate_bwd` | RMSNorm over each head of 128 values and the rotary embedding of a query or key, in one program each way, no build needed | Bit-identical, except for inputs with fewer rows of heads than cores and for values below 1e-34 |
| **Tiles (no build needed)** | `retile.stack`, `retile.unstack` | Stacks the slices of the last axis (and back) and converts bf16 <-> fp32 in one step | Bit-identical |
|  | `addcast.add(y, d)` | bf16 + fp32 -> bf16 in one step, for adding an adapter output to the base output | Rounds once instead of twice, so the last digit can differ |
|  | `rotate.rotate(x, cos, sin, shape)` | Rotary position embedding (half-split) in one program instead of six | Bit-identical |
| **Checkpointing** | `autograd.kept` | Keeps forward outputs so that checkpoint recomputation skips the matrix multiplication. Uses more memory | Bit-identical |

The LoKr kernels check a new size by themselves. The first time a size is met (w1, w2 and token count), it is compared once with the stock operations on random values, which takes 1 to 10 seconds, and the result is stored in `~/.cache/p150a_kernels/`. y and dX must have the same bits even before rounding to bf16, and the errors of dW1 and dW2 against fp64 must not exceed those of the stock operations. If the stock block does not fit in L1, the error decides instead of the bits. `mcast=True` and `base=` only take effect where they are faster. Sizes for models of width 3072, 3840, 4096, 4608 and 6144 with factor 4, 8 and 16 are already in `configs/lokr/`. If a side of w1 is over 16 or a side of w2 is not a multiple of 32, or if a size does not pass, `Unsupported` is raised and the caller should run the stock operation. Some token counts do not fit in L1 with the stock operation: `autograd.lokr_sizes.stock_piece` returns how many tokens it can take at once. `P150A_LOKR_SIZES=known` turns the check off.

Some functions need no new device code: they get faster by calling existing operations differently.

| Function | What it does | Compared with the stock operations |
|---|---|---|
| `ops.rms_norm(x, w, eps)` | RMSNorm straight from bf16, without the copy to fp32 | Output bit-identical, dX differs in the last digits |
| `ops.permute(x, order)` | Last-axis permutation as a product with a permutation matrix | Bit-identical (except values below 1e-36) |
| `autograd.lora.SumUpDown` | One LoRA layer: base dX and adapter dX in one program | Bit-identical |
| `autograd.lokr.LoKrLinear` | One LoKr layer: the same | About one element in a million differs in the last digits |
| `lora_down(x, a, wide=True)` | Spreads the rows of a narrow product over all cores | Bit-identical |
| `LoKrTile` with `drop_z=True` | Skips writing an intermediate that the first checkpointed forward throws away | Bit-identical |
| `autograd.cut.DropHead` | Backward of a slice that drops leading tokens | Bit-identical |

Where the last digits differ, the error against an fp64 reference is the same as for the stock operations (slightly smaller for `addcast`). Apart from `addcast`, only the order of summation changes.

## Requirements
- One p150a, Linux, x86-64
- `kohakutt` 0.1.0 (TT-Metal v0.81.1) and PyTorch 2.15
- `g++` with C++20

Other versions are untested. Reading bfp8 weights without unpacking them only works with the `kohakutt` build it was verified on. With any other build such inputs are refused.

## Build and test
```bash
export P150A_PYTHON=/path/to/venv/bin/python   # the Python that has kohakutt
tools/fetch_headers.sh                         # once, downloads the TT-Metal headers
tools/build.sh
tests/run.sh cpu                               # no card needed, a few seconds
tests/run.sh card                              # on the card, a few minutes
```
There is no install step. Point `PYTHONPATH` at `<repository>/python`.
```bash
export PYTHONPATH=$PWD/python
$P150A_PYTHON -m p150a_kernels doctor                 # environment, core grid, library
$P150A_PYTHON -m p150a_kernels selftest --mode strict
$P150A_PYTHON -m p150a_kernels bench --compare reference,strict --repeats 3
```

## Usage
```python
import p150a_kernels as pk

y = pk.sum_gemm([(x, w), (h, b)])                 # x @ w + h @ b
h = pk.tile_map_gemm(x, a.t(), out_dtype=a.dtype) # an fp32 result straight from a bf16 x
```
The examples show how to use the kernels in a layer.
- [examples/lora_linear.py](examples/lora_linear.py): a LoRA linear layer, compared with the stock operations bit by bit and timed
- [examples/lokr_linear.py](examples/lokr_linear.py): a LoKr adapter term, compared with fp64 on the CPU

`tile_map_gemm`, `sum_gemm` and `multi_gemm` take a `mode`.

| `mode` | Behaviour |
|---|---|
| `reference` | Uses the stock operations |
| `strict` | Uses the kernel only and raises if it cannot |
| `auto` | Compares the bits once per shape and uses the kernel only if they match |

Inputs a kernel cannot handle are refused with `Unsupported` before anything reaches the card. Fall back to the stock operation in that case.

## Recommended setting: `KTT_NORM_DYNAMIC=0`
`F.rms_norm` of `kohakutt` 0.1.0 sometimes returns one wrong tile row (32 rows) without raising an error. We reproduced it with PyTorch and `kohakutt` alone, so it can happen without this package too. Inputs in bf16, which `ops.rms_norm` uses, hit it more often than fp32. We have not seen it with `KTT_NORM_DYNAMIC=0`:

| Input | Default | `KTT_NORM_DYNAMIC=0` |
|---|---:|---:|
| bf16 | 90 wrong of 7,025 | 0 of 74,380 |
| fp32 | 3 wrong of 8,500 | 0 of 8,505 |

A training run gave bit-identical losses and weights with and without the setting, at the same speed. We do not know the cause. Set the variable before `kohakutt` is imported, and check the loss for `inf` during training.

## Limits
- Verified on the p150a only. The core grid and the free L1 are read from the device, but the element-wise kernels reproduce the rounding of this card. Run the tests first on any other card.
- The default layout uses 110 cores (11 x 10). Tuned plans for 120 cores are included, but the runtime they need is not.
- Run one program at a time on the card. Stopping a running program with `SIGKILL` can leave the card in need of a reset.
- **Settings covered so far.** Measured with LoRA rank 32 and alpha equal to the rank, LoKr with a full w2 (scale 1), and HiFi2. Version 0.3.2 adds other adapter scales. For LoRA pass `autograd.lora.scaled(B, alpha / rank)` as B. For LoKr pass `scale=` to `forward_lokr` and `replay_lokr`: the factor to apply inside, or `1` if your code already multiplies their output. If `layer.scale` is not 1 and `scale=` is missing, they raise `ValueError`. Up to 0.3.1 they ignored `layer.scale` without a message. A scale other than 1 costs one small product per layer and pass, up to 4% of a 512x512 LoRA step. For LoRA ranks too large for `lora_up_bwd`, the layers `UpAdd`, `SumUp` and `SumUpDown` now use two programs, or the stock operations if those do not fit either. `lora_up_bwd` itself still raises `Unsupported` for them. Ranks other than 32 are still slower. `lora_up_bwd` and the LoKr kernels run in HiFi2 even if `KTT_FIDELITY` or `kohakutt.numerics` asks for more. So do `tile_map_gemm`, `sum_gemm` and `multi_gemm`, unless you pass `fidelity=`. Support is planned.
- **Unexplained stops.** On 2026-12-26 the card stopped responding twice during Krea 2 LoKr training at 512x512, in steps 19 and 20 (`device timeout in fetch queue wait`). Each time it needed a reset. We do not know the cause: kernels of this package and stock operations were both running at that point. We could not reproduce it. With the kernels of version 0.3.0 the same settings, photos and seed passed 66 runs of 30 steps, each in a new process and all with bit-identical losses. These include three runs right after the four 1024x1024 trainings that came before the first stop, and three right after a card reset. While reviewing the code we found that `lokr_fused` was the only one of our multicasts that did not wait for the data to leave the core before sending the signal. Version 0.3.1 adds this wait (`noc_async_writes_flushed`), as the other kernels already do. Results are bit-identical and step times stay within 0.5%. With the change, ten more runs also passed. This does not show that the missing wait caused the stops. Save checkpoints regularly.

## License
Apache License 2.0. Parts are adapted from the matrix multiplication kernel of Kohaku-TT, see [NOTICE](NOTICE). This is not an official Tenstorrent or Kohaku-TT project.
