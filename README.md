# p150a-kernels

English | [한국어](README.ko.md)

Kernels that speed up LoRA and LoKr training on the Tenstorrent **p150a** (Blackhole). They fuse calculations that repeat in transformer training into single device programs, which removes format conversions and DRAM round trips.

- **Shorter training steps.** A step of Krea 2 is 1.3 to 2.1 times as fast as with the stock operations, a step of MOSS-Image 4.1 to 8.9 times. The values of MOSS-Image include less recomputation on the model side. See [Training step](#training-step).
- **Two ways to use them.** From Python on top of Kohaku-TT, a PyTorch backend, with the gradients connected. Or from C++ with TT-NN alone, without Kohaku-TT, torch or Python. See [Usage](#usage).
- **No loss of precision.** Most kernels return exactly the same bits as the stock operations. The exceptions are listed [below](#kernels).
- **Off by default.** A kernel only runs where you call it.

Host code and device kernels are written in C++. There is no model code in this repository.

**Please update from version 0.3.2 or earlier.** Those versions can, in rare cases, stop the card during LoKr training. If your code passes `block=` to a kernel, update from 0.6.0 as well. See [Limits](#limits).

| Page | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Design, use without Kohaku-TT, porting to another card |
| [docs/forward-backward.md](docs/forward-backward.md) | Which call computes which gradient, and which sizes work |
| [docs/results.md](docs/results.md) | Time and accuracy of each kernel |
| [docs/models/krea2.md](docs/models/krea2.md), [docs/models/moss.md](docs/models/moss.md) | Step times, memory and accuracy per model |

## Training step

Median time of one training step on one p150a with 110 cores and batch 1. Settings differ between models, so compare only within a table.

- **Stock operations** and **With the kernels**: one image, measured with version 0.4.0. In the settings that we measured again with later versions, the step times differ by less than 1% ([details](docs/results.md#versions-behind-the-training-tables)).
- With Krea 2 the stock column already uses the tile kernels `retile`, `addcast` and `rotate` of this package, and with MOSS-Image LoKr it uses `retile`. The speedups leave out what these save.
- **Real training**: a real training with the kernels over all its images and captions, with a check of the gradients for `inf` in every step. "-" means that it did not fit: it ran out of memory in step 4.
- Pauses to cool the card are not counted.

### Krea 2

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | Speedup | Real training |
|---|---|---|---|---:|---:|---:|---:|
| Krea 2 | LoRA | rank 32 | 1024x1024 | 4.893 s | 3.479 s | 1.41x | 3.443 s (200 steps) |
| Krea 2 | LoRA | rank 32 | 512x512 | 1.324 s | 0.998 s | 1.33x | 1.015 s (500 steps) |
| Krea 2 | LoKr | factor 8 | 1024x1024 | 7.309 s | 4.350 s | 1.68x | 4.298 s (500 steps) |
| Krea 2 | LoKr | factor 8 | 512x512 | 2.043 s | 1.202 s | 1.70x | 1.219 s (1,750 steps) |
| Krea 2 | LoKr | factor 16 | 1024x1024 | 9.478 s | 4.514 s | 2.10x | 4.447 s (200 steps) |
| Krea 2 | LoKr | factor 16 | 512x512 | 2.651 s | 1.280 s | 2.07x | 1.293 s (500 steps) |
| Krea 2 | LoKr | factor 4 | 512x512 | 2.307 s | 1.613 s \* | 1.43x | - |

\* Measured on 2026-12-31 with version 0.6.0.

Other LoRA ranks, memory, accuracy, and why some attention blocks run in HiFi4: [docs/models/krea2.md](docs/models/krea2.md)

### MOSS-Image

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | Speedup | Real training |
|---|---|---|---|---:|---:|---:|---:|
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 6.247 s | 1.537 s | 4.07x | 1.572 s (500 steps) |
| MOSS-Image | LoRA | rank 32 | 512x512 | 1.630 s | 0.361 s | 4.52x | 0.386 s (2,500 steps) |
| MOSS-Image | LoKr | factor 8 | 1024x1024 | 9.035 s | 1.942 s | 4.65x | 1.964 s (200 steps) |
| MOSS-Image | LoKr | factor 8 | 512x512 | 2.930 s | 0.463 s | 6.32x | 0.478 s (2,500 steps) |
| MOSS-Image | LoKr | factor 16 | 1024x1024 | 11.528 s | 1.854 s | 6.22x | 1.882 s (200 steps) |
| MOSS-Image | LoKr | factor 16 | 512x512 | 3.950 s | 0.446 s | 8.85x | 0.458 s (500 steps) |

This includes less recomputation on the model side. What saved how much, other LoRA ranks, memory and accuracy: [docs/models/moss.md](docs/models/moss.md)

### Test environment

| Item | Value |
|---|---|
| Card | one p150a, 110 cores (11 x 10), batch 1 |
| Card firmware / driver | 19.15.0 / tt-kmd 2.11.0 |
| Clock and power | not changed by us. Full clock 1,350 MHz, average board power limit 300 W |
| Fan | **held low on purpose to keep it quiet**, 55% to 70% (about 3,400 rpm) |
| Host | AMD Ryzen 7 9700X, 32 GB RAM, Ubuntu 24.04 |
| Software | `kohakutt` 0.1.0 (TT-Metal v0.81.1), PyTorch 2.15.0, Python 3.13 |

A warm chip runs at a lower clock, so the same training can be faster with better cooling. With version 0.3.0, MOSS-Image LoRA rank 32 at 1024x1024 took 1.55 s at 60 to 64 °C and 1.63 s at 76 to 80 °C. With the kernels the card lowers its clock: [clock and power](docs/results.md#clock-and-power).

## Requirements

| | Python with Kohaku-TT | C++ with TT-NN alone |
|---|---|---|
| Card and system | one p150a, Linux, x86-64 | the same. The official packages are for Ubuntu 24.04 |
| Software | `kohakutt` 0.1.0 (contains TT-Metal v0.81.1), PyTorch 2.15 | TT-Metal v0.81.1 with TT-NN, Open MPI and hwloc |
| Compiler | `g++` with C++20 | `g++` with C++20 |

Other versions are untested. Reading bfp8 weights without unpacking them from Python only works with the `kohakutt` build it was verified on. With any other build such inputs are refused.

## Usage

### Python with Kohaku-TT

```bash
export P150A_PYTHON=/path/to/venv/bin/python   # the Python that has kohakutt
tools/fetch_headers.sh                         # once, downloads the TT-Metal headers
tools/build.sh
export PYTHONPATH=$PWD/python                  # there is no install step
$P150A_PYTHON -m p150a_kernels doctor          # environment, core grid, library
```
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

### C++ with TT-NN alone

```bash
tools/fetch_headers.sh                         # once, headers for the build
TT=$(tools/fetch_tt_metal.sh)                  # once, unpacks the official packages of TT-Metal into ~/.cache (185.5 MB)
tools/install.sh "$TT" /path/to/p150a          # include/p150a/ and lib/ for your project
```
A LoRA layer, forward and backward:
```cpp
#include <p150a/run.hpp>
using namespace p150a;

// y = x W^T + (x A^T) B^T   x, W and d in bf16, A and B in fp32, all on the card. d is the gradient of y
const auto f = Fidelity::HiFi2;
auto h = tile_map_gemm({x}, {A, true}, {.fidelity = f, .out = Format::fp32});
auto y = sum_gemm({{x, {W, true}, Format::bf16}, {h, {B, true}}}, {.fidelity = f, .out = Format::bf16});
auto up = lora_up_bwd(d, h, {B, true}, f);  // the gradients of h and B
```
- The kernels compute values. Your code connects the gradients: [docs/forward-backward.md](docs/forward-backward.md) has the calls for every layer.
- A size that a kernel cannot take throws `p150a::Unsupported`, a wrong call throws `p150a::BadCall`.
- [tests/cpp/consumer/](tests/cpp/consumer) is a complete project that is built outside this repository, with the command that compiles it. Compiler options, libraries and one setting for Open MPI: [docs/architecture.md](docs/architecture.md#without-kohaku-tt).

### Tests

```bash
tests/run.sh cpu                               # no card needed, less than a minute
tests/run.sh cpp                               # the C++ library on Tenstorrent's simulator, no card needed
tests/run.sh card                              # on the card, a few minutes
```
`tests/run.sh` needs the Python with `kohakutt`. `cpp` also runs without it if `P150A_TT_METAL` names the folder that `tools/fetch_tt_metal.sh` prints. GitHub runs `cpu` and `cpp` after every push (`.github/workflows/tests.yml`). Every test has a time limit, 10 minutes on the simulator and 1 to 5 minutes on the card, so a call that does not end cannot hold up the rest. `$P150A_PYTHON -m p150a_kernels selftest --mode strict` quickly checks the matrix multiplications and the LoRA and LoKr kernels on the card, and `bench --compare reference,strict --repeats 3` times the same small cases. A kernel can be slower than the stock operations there, as `lora_up_bwd` is. The times at real layer sizes are in [docs/results.md](docs/results.md).

## Kernels

Times per kernel: [docs/results.md](docs/results.md). The table has the names of the Python package. In C++ every kernel is a function of [run.hpp](cpp/include/p150a/run.hpp).

| | Function | What it does | Compared with the stock operations |
|---|---|---|---|
| **Matrix multiplication** | `tile_map_gemm(xs, w)` | Concatenation, head merging and tile permutation inside the matrix multiplication, without copies. Input, weight and output formats can differ | Bit-identical for bf16 inputs. For fp32 inputs only when the K blocks match, which `mode="auto"` checks |
|  | `sum_gemm([(x, w), ...])` | A sum of matrix multiplications in one program (base + LoRA) | Bit-identical for two bf16 products. With an fp32 product or more than two, the sum is rounded once instead of after every step |
|  | `multi_gemm(x, [w, ...])` | Several multiplications that share one input | Bit-identical when the K blocks match |
| **LoRA** | `lora.lora_up_bwd(g, h, b)` | dH and dB of the LoRA up projection in one program | Differs in the last digits |
|  | `lora.lora_up_bwd_separate(g, h, b)` | The same in two programs, for ranks and widths that do not fit in one | dH bit-identical when the K blocks match. dB always runs in HiFi4 |
|  | `autograd.lora.Down` | LoRA down projection and its gradients straight from a bf16 input, without an fp32 copy | Bit-identical |
| **LoKr** | `autograd.lokr.LoKrTile` | LoKr forward and backward without stacking, unstacking or format conversion | Output and dX bit-identical in HiFi2, dW1 and dW2 differ in the last digits |
|  | `LoKrTile` with `mcast=True` | dX and dW2 in one program. The intermediate never goes to DRAM | dX bit-identical to `LoKrTile` without it |
|  | `LoKrTile` with `base=` | Adds the output of the base layer in the last stage of LoKr | Bit-identical |
|  | `ops.diagonals(tiles, scale)` | dW1 from the result of `slice_gram`: the sum of the diagonal of every tile, times the adapter scale. For training code in C++. The Python layers use stock operations here | Differs in the last digits |
| **Element-wise** | `ops.elementwise.silu_bwd(g, x)` | SiLU backward in one program | Bit-identical |
|  | `gated_add(h, g, z)` | `h + g * z` | Bit-identical |
|  | `gated_add(h, g, z, way=1)` | The same with the sum rounded once, to nearest even. The stock sum rounds twice and away from zero, which adds up over the layers of a deep model | Not bit-identical. Same bits as the sum on a CPU |
|  | `gate(y, z)`, `gate_bwd` | `y * sigmoid(z)` and its gradients | Bit-identical |
|  | `swiglu(u, v)`, `swiglu_bwd` | `silu(u) * v` and both gradients | Bit-identical |
|  | `modulate(n, a, b)` | `a * n + b` | Bit-identical |
|  | `scale_bwd(d, z, a, shift)`, or `gated_add` and `modulate` with `bwd=True` | Backward of `gated_add` and `modulate` in one program: `d * a`, the sum of `d * z` and the sum of `d` over the tokens | Bit-identical |
|  | `situ(x, up, gate)`, `situ_bwd` | SiTU, `(B tanh(g/B) sigmoid(g)) * (A tanh(h/A))` with h and g in the two halves of x, and its gradient. fp32 inside | Bit-identical |
| **Attention** | `ops.attention.attention_backward(grad, q, k, v, keys=)` | dq, dk and dv in fp32 for layers whose queries look almost only at one token, where the usual fused backward is too inaccurate. One program on rings of cores, always in HiFi4. Needs 65 tokens or more | Not bit-identical. On 26 real inputs at 1024x1024 the worst error fell from 33% to 0.8% |
|  | `ops.attention_ring.ordinary(grad, q, k, v, out, lse)` | Backward of an ordinary attention layer on rings of cores, in the fidelity of its forward | Not bit-identical. On real inputs the errors of dq and dk were smaller than with the stock backward, and that of dv up to 0.07 percentage points larger |
|  | `ops.attention.split_heads`, `join_heads` | `[1, L, H*D]` <-> `[H, L, D]` by whole tiles, for any token count | Bit-identical |
|  | `ops.norm.norm_rotate(x, w, cos, sin)`, `norm_rotate_bwd` | RMSNorm over each head of 128 values and the rotary embedding of a query or key, in one program each way | Bit-identical, except for inputs with fewer rows of heads than cores and for values below 1e-34 |
| **Tiles** | `retile.stack`, `retile.unstack` | Stacks the slices of the last axis (and back) and converts bf16 <-> fp32 in one step | Bit-identical |
|  | `addcast.add(y, d)` | bf16 + fp32 -> bf16 in one step, for adding an adapter output to the base output | Rounds once instead of twice, so the last digit can differ |
|  | `rotate.rotate(x, cos, sin, shape)` | Rotary position embedding (half-split) in one program instead of six | Bit-identical |
| **Checkpointing** | `autograd.kept` | Keeps forward outputs so that checkpoint recomputation skips the matrix multiplication. Uses more memory | Bit-identical |

**LoKr sizes.** The Python package checks a new LoKr size by itself. The first time a size is met, it is compared once with the stock operations on random values, which takes 1 to 10 seconds, and the result is stored in `~/.cache/p150a_kernels/`. The sizes for models of width 3072, 3840, 4096, 4608 and 6144 with factor 4, 8 and 16 come with the package. A size that does not pass raises `Unsupported`, and the caller should run the stock operation. The rules: [docs/architecture.md](docs/architecture.md#check-of-lokr-sizes).

### Functions without new device code

These get faster by calling existing operations differently.

| Function | What it does | Compared with the stock operations |
|---|---|---|
| `ops.rms_norm(x, w, eps)` | RMSNorm straight from bf16, without the copy to fp32 | Output bit-identical, dX differs in the last digits |
| `ops.permute(x, order)` | Last-axis permutation as a product with a permutation matrix | Bit-identical (except values below 1e-36) |
| `autograd.lora.SumUpDown` | One LoRA layer: base dX and adapter dX in one program | Bit-identical |
| `autograd.lokr.LoKrLinear` | One LoKr layer: the same | About one element in a million differs in the last digits |
| `lora_down(x, a, wide=True)` | Spreads the rows of a narrow product over all cores | Bit-identical |
| `autograd.lora.whole_tiles(weight, dim)` | Pads A or B with zeros if the rank is not a multiple of 32, and cuts the gradient back to the rank | The parameter and the saved file keep their size |
| `LoKrTile` with `drop_z=True` | Skips writing an intermediate that the first checkpointed forward throws away | Bit-identical |
| `autograd.cut.DropHead` | Backward of a slice that drops leading tokens | Bit-identical |

Where the last digits differ, the error against an fp64 reference is the same as for the stock operations (slightly smaller for `addcast`). Apart from `addcast`, only the order of summation changes.

## Settings
- **LoRA rank.** Tested with rank 8, 16, 32, 64, 96 and 128. The layers `UpAdd`, `SumUp` and `SumUpDown` compute the backward of B in one program if it fits in L1, in two if it does not, and with the stock operations if neither fits. `autograd.lora.sum_layout` finds the layout of the summed forward. If the rank is not a multiple of 32, pass A and B through `autograd.lora.whole_tiles(weight, dim)` first. In 1,404 comparisons with fp64 the errors of the output, dX, dA and dB were at most 1.02 times those of the stock operations. Step times: [Krea 2](docs/models/krea2.md#other-lora-ranks), [MOSS-Image](docs/models/moss.md#other-lora-ranks).
- **Adapter scale.** For LoRA pass `autograd.lora.scaled(B, alpha / rank)` as B. For LoKr pass `scale=` to `forward_lokr` and `replay_lokr`: the factor to apply inside, or `1` if your code already multiplies their output. If `layer.scale` is not 1 and `scale=` is missing, they raise `ValueError`. A scale other than 1 costs one small product per layer and pass, up to 4% of a 512x512 LoRA step.
- **Fidelity.** The matrix, LoRA and LoKr kernels follow `KTT_FIDELITY` and `kohakutt.numerics`, as the stock operations do. The default is HiFi2. A `fidelity=` argument takes precedence. A backward uses the setting at the place where `backward()` is called, not the one around the forward. In C++ every call names its fidelity. In a fidelity that the tests do not cover, the kernels raise `Unsupported`, and the caller should run the stock operation. Errors and step times: [docs/results.md](docs/results.md#fidelity).
- **Attention backward on rings.** `attention_backward` always uses the rings. With 64 tokens or fewer it raises `Unsupported`, because a ring has at least 3 cores with 32 tokens each, and the caller should run the stock operations. `attention_ring.ordinary` only runs where you call it. The setting `P150A_ATTENTION=ring` of earlier versions has no effect any more.
- **Block.** The element-wise functions and `lora_up_bwd` take `block=`, the number of tiles a core works on at once (rows of tiles in `lora_up_bwd`). Without it the kernel chooses, and that is what all tables here were measured with. In the element-wise functions every block returns the same bits. In `lora_up_bwd` the block changes the last digits of dB. There it can be at most 4 when B is stored as `[N, R]`, as PyTorch stores it, and a larger one raises `Unsupported`.

| Kernels | Tested fidelities |
|---|---|
| Matrix multiplication | HiFi2, HiFi3, HiFi4 |
| LoRA, LoKr | HiFi2, HiFi4 |
| `attention_ring.ordinary` | HiFi2, HiFi3 |
| `attention_backward` | always HiFi4 |

## With Kohaku-TT, set `KTT_NORM_DYNAMIC=0`
`F.rms_norm` of `kohakutt` 0.1.0 sometimes returns one wrong tile row (32 rows) without raising an error. We reproduced it with PyTorch and `kohakutt` alone, so it can happen without this package too. Inputs in bf16, which `ops.rms_norm` uses, hit it more often than fp32. We have not seen it with `KTT_NORM_DYNAMIC=0`:

| Input | Default | `KTT_NORM_DYNAMIC=0` |
|---|---:|---:|
| bf16 | 90 wrong of 7,025 | 0 of 74,380 |
| fp32 | 3 wrong of 8,500 | 0 of 8,505 |

- Set the variable before `kohakutt` is imported, for training and for generating pictures. `tests/run.sh card` sets it too.
- In a training run that did not hit the error, the losses, the weights and the speed were the same with and without the setting.
- Without the setting, one Krea 2 picture drawn five times came out with other bits twice. With it, three times gave the same bits.
- We do not know the cause. Check the loss for `inf` during training.

## Limits
- Verified on the p150a only. The core grid is read from the device, but the element-wise kernels reproduce the rounding of this card. Run the tests first on any other card.
- The default layout uses 110 cores (11 x 10). Tuned plans for 120 cores are included, but the runtime they need is not.
- Run one program at a time on the card. Stopping a running program with `SIGKILL` can leave the card in need of a reset.
- **Not measured.** Training to the end in HiFi4 (we ran 5 to 16 steps, with Krea 2 LoKr factor 8 and MOSS-Image LoRA rank 32), training to the end with a LoRA rank other than 32, and the attention rings, the new ranks and the higher fidelities on 120 cores. LoKr was only measured with a full w2.
- **With TT-NN alone.** At the sizes of 1024x1024 training (4160 tokens, widths up to 16384), 41 calls of 13 kernels (all but `diagonals`) gave the same bits as through Kohaku-TT, in about the same time per call or less. This was with the TT-NN that comes with `kohakutt`. The training of a whole model is not tested. All training tables here were measured from Python with Kohaku-TT.
- **Image quality.** We compared images from trainings with two seeds. Trainings differ a lot from one another, and we saw no consistent difference caused by the kernels.
- **`block=` up to version 0.6.0.** `gated_add` and `modulate` with `block=1` do not end once a core has 5 or more tiles of a column, and `lora_up_bwd` with B stored as `[N, R]` and a block above 4 can return a wrong dB. Version 0.6.1 fixes the first and refuses the second. Calls without `block=` are not affected, and nothing in this package passes one. We found both on the simulator and did not run the broken calls on the card.
- **Card stops up to version 0.3.2.** The card can stop responding during LoKr training (`device timeout in fetch queue wait`) and then needs a reset. The likely cause is a documented hardware bug of Blackhole, but this is not proven. Version 0.4.0 follows the rules that avoid it, and the fixed kernel ran 1,401,000 calls without a stop ([details](docs/architecture.md#multicasts)). Save checkpoints regularly.

## License
Apache License 2.0. Parts are adapted from Kohaku-TT and TT-Metalium, see [NOTICE](NOTICE). This is not an official Tenstorrent or Kohaku-TT project.
