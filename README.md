# p150a-kernels

English | [한국어](README.ko.md)

Kernels that speed up LoRA and LoKr training on the Tenstorrent **p150a** (Blackhole). They run on top of Kohaku-TT, a PyTorch backend, and fuse calculations that repeat in transformer training into single device programs, which removes format conversions and DRAM round trips.

- **No loss of precision.** Most kernels return exactly the same bits as the stock operations. The exceptions are listed below.
- **Off by default.** A kernel only runs where you call it.
- Host code and device kernels are written in C++. There is no model code in this repository.

**Please update from version 0.3.2 or earlier.** Those versions can, in rare cases, stop the card during LoKr training. See [Limits](#limits).

Design: [docs/architecture.md](docs/architecture.md). Which call computes which gradient: [docs/forward-backward.md](docs/forward-backward.md)

## Training step

Median time of one training step on one p150a with 110 cores and batch 1. Settings differ between models, so compare only within a table.

- **Stock operations** and **With the kernels**: one image. The stock operations were measured on 2026-12-26 and the kernels on 2026-12-27 with version 0.4.0. Nothing that the stock operations use changed in between.
- **With the kernels** includes the [attention backward on rings](docs/results.md#attention-backward-on-rings).
- **Real training**: median of a real training with the kernels, over all its images and captions, with a check of the gradients for `inf` in every step. "-" means that the training did not fit: Krea 2 LoKr factor 4 ran out of memory in step 4. MOSS-Image LoRA and Krea 2 LoKr factor 8 are from version 0.4.0, the others from version 0.6.0 (2026-12-31). We trained the four settings of version 0.4.0 again with version 0.6.0, and over the same steps the step time changed by less than 1%.
- The multicasts were fixed after these measurements ([Limits](#limits)). We measured six of the settings again, and their step times changed by less than 1%.
- Versions 0.4.1 and 0.4.2 keep the layouts that these trainings use, so we did not measure the steps again. Version 0.4.3 changes one of them: a step of Krea 2 with LoKr factor 8 at 1024 takes about 15 ms less than in the table (44 steps with one image, old and new in turns).
- Version 0.5.0 was compared with 0.4.3 in 20 steps at 1024x1024, both with the rings. MOSS-Image LoRA and Krea 2 LoKr factor 8 gave bit-identical losses and weights. In Krea 2 LoRA the losses differ by up to 0.2%, because one sum is now rounded once instead of twice. We did not measure the step times of the table again.
- Version 0.6.0 gives bit-identical losses to 0.5.0 in the first 20 steps of three trainings at 1024x1024 (MOSS-Image LoRA, Krea 2 LoRA and LoKr factor 8). At 512x512 every loss equals that of 0.4.0: Krea 2 LoKr factor 8 over 1,250 steps and MOSS-Image LoRA over 2,500 steps.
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

A warm chip runs at a lower clock, so the same training can be faster with better cooling. With version 0.3.0, MOSS-Image LoRA rank 32 at 1024x1024 took 1.55 s at 60 to 64 °C and 1.63 s at 76 to 80 °C.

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

## Kernels

Times per kernel: [docs/results.md](docs/results.md)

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

The LoKr kernels check a new size by themselves. The first time a size is met (w1, w2, token count and fidelity), it is compared once with the stock operations on random values, which takes 1 to 10 seconds, and the result is stored in `~/.cache/p150a_kernels/`. It is used again only with the same backend, TT-Metal version, chip and kernels. y and dX must have the same bits even before rounding to bf16, and the errors of dW1 and dW2 against fp64 may be at most 2% above those of the stock operations. If the stock block does not fit in L1, or in HiFi4, where the bits differ, the error decides instead. `mcast=True` and `base=` only take effect where they are faster. Sizes for models of width 3072, 3840, 4096, 4608 and 6144 with factor 4, 8 and 16 are already in `configs/lokr/`. If a side of w1 is over 16 or a side of w2 is not a multiple of 32, or if a size does not pass, `Unsupported` is raised and the caller should run the stock operation. Some token counts do not fit in L1 with the stock operation: `autograd.lokr_sizes.stock_piece` returns how many tokens it can take at once. `P150A_LOKR_SIZES=known` turns the check off.

Some functions need no new device code: they get faster by calling existing operations differently.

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

## Settings
- **LoRA rank.** Tested with rank 8, 16, 32, 64, 96 and 128. The layers `UpAdd`, `SumUp` and `SumUpDown` compute the backward of B in one program if it fits in L1, in two if it does not, and with the stock operations if neither fits. `autograd.lora.sum_layout` finds the layout of the summed forward. If the rank is not a multiple of 32, pass A and B through `autograd.lora.whole_tiles(weight, dim)` first. In 1,404 comparisons with fp64 the errors of the output, dX, dA and dB were at most 1.02 times those of the stock operations. Step times: [Krea 2](docs/models/krea2.md#other-lora-ranks), [MOSS-Image](docs/models/moss.md#other-lora-ranks).
- **Adapter scale.** For LoRA pass `autograd.lora.scaled(B, alpha / rank)` as B. For LoKr pass `scale=` to `forward_lokr` and `replay_lokr`: the factor to apply inside, or `1` if your code already multiplies their output. If `layer.scale` is not 1 and `scale=` is missing, they raise `ValueError`. A scale other than 1 costs one small product per layer and pass, up to 4% of a 512x512 LoRA step.
- **Fidelity.** The matrix, LoRA and LoKr kernels follow `KTT_FIDELITY` and `kohakutt.numerics`, as the stock operations do. The default is HiFi2. A `fidelity=` argument takes precedence. A backward uses the setting at the place where `backward()` is called, not the one around the forward. In a fidelity that the tests do not cover, the kernels raise `Unsupported`, and the caller should run the stock operation. Errors and step times: [docs/results.md](docs/results.md#fidelity).
- **Attention backward on rings.** `attention_backward` always uses the rings. With 64 tokens or fewer it raises `Unsupported`, because a ring has at least 3 cores with 32 tokens each, and the caller should run the stock operations. The setting `P150A_ATTENTION=ring` of earlier versions is no longer needed and has no effect. `attention_ring.ordinary` only runs where you call it.

| Kernels | Tested fidelities |
|---|---|
| Matrix multiplication | HiFi2, HiFi3, HiFi4 |
| LoRA, LoKr | HiFi2, HiFi4 |
| `attention_ring.ordinary` | HiFi2, HiFi3 |
| `attention_backward` | always HiFi4 |

## Recommended setting: `KTT_NORM_DYNAMIC=0`
`F.rms_norm` of `kohakutt` 0.1.0 sometimes returns one wrong tile row (32 rows) without raising an error. We reproduced it with PyTorch and `kohakutt` alone, so it can happen without this package too. Inputs in bf16, which `ops.rms_norm` uses, hit it more often than fp32. We have not seen it with `KTT_NORM_DYNAMIC=0`:

| Input | Default | `KTT_NORM_DYNAMIC=0` |
|---|---:|---:|
| bf16 | 90 wrong of 7,025 | 0 of 74,380 |
| fp32 | 3 wrong of 8,500 | 0 of 8,505 |

A training run gave bit-identical losses and weights with and without the setting, at the same speed. It also changes generated pictures a little: without the setting, one Krea 2 picture drawn five times came out with other bits twice, and with it three times with the same bits. We do not know the cause. Set the variable before `kohakutt` is imported, and check the loss for `inf` during training. `tests/run.sh card` sets it too. The card tests up to version 0.4.2 do not, so their `norm_rotate` can fail once in a while because the stock result it compares with is wrong. Run them with `KTT_NORM_DYNAMIC=0 tests/run.sh card`.

## Limits
- Verified on the p150a only. The core grid is read from the device, but the element-wise kernels reproduce the rounding of this card. Run the tests first on any other card.
- The default layout uses 110 cores (11 x 10). Tuned plans for 120 cores are included, but the runtime they need is not.
- Run one program at a time on the card. Stopping a running program with `SIGKILL` can leave the card in need of a reset.
- **Not measured.** Training to the end in HiFi4 (we ran 5 to 16 steps, with Krea 2 LoKr factor 8 and MOSS-Image LoRA rank 32), training to the end with a LoRA rank other than 32, and the attention rings, the new ranks and the higher fidelities on 120 cores. LoKr was only measured with a full w2.
- **Image quality.** We compared images from trainings with two seeds. Trainings differ a lot from one another, and we saw no consistent difference caused by the kernels.
- **Card stops up to version 0.3.2.** The card can stop responding during LoKr training (`device timeout in fetch queue wait`) and then needs a reset. We saw this three times in Krea 2 LoKr training at 512x512, in steps 19, 20 and 747. The third time we read the state of the cores: all of them were in `lokr_fused`, and three of its multicasts were stuck. The likely cause is a documented hardware bug of Blackhole with multicasts that reserve their path, but this is not proven. Version 0.4.0 follows the rules that avoid the bug ([details](docs/architecture.md#multicasts)). In a test that only repeats this backward, the old kernel stopped once in about 197,000 calls, and the fixed one ran 1,401,000 calls without a stop. As the old kernel stopped only once, there is still a chance of about 12% that this was luck (calculated). Save checkpoints regularly.

## License
Apache License 2.0. Parts are adapted from Kohaku-TT and TT-Metalium, see [NOTICE](NOTICE). This is not an official Tenstorrent or Kohaku-TT project.
