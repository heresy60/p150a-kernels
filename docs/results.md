# Results

English | [한국어](results.ko.md)

As of 2026-12-25. One p150a, 110 cores, `kohakutt` 0.1.0, batch 1, LoRA rank 32, LoKr factor 8, bfp8 base weights. Model: Krea 2 (28 transformer blocks). Before = the same training script with stock operations.

## Training step

| Case | Before | After | Change | Speedup |
|---|---:|---:|---:|---:|
| LoRA 1024x1024 | 4.893 s | 3.680 s | -24.8% | 1.33x |
| LoRA 512x512 | 1.323 s | 0.990 s | -25.1% | 1.34x |
| LoKr 1024x1024 | 7.301 s | 4.608 s | -36.9% | 1.58x |
| LoKr 512x512 | 2.042 s | 1.276 s | -37.5% | 1.60x |

Median of 30 steps (before: 10) after 6 warm-up steps. After = all kernels that apply and the functions without new device code, with `KTT_NORM_DYNAMIC=0`. The card lowers its clock when it gets hot, which changes the step time by 1 to 2%.

Peak card memory in the same setup: LoRA 23.78 GiB and LoKr 25.39 GiB at 1024x1024, LoRA 19.24 GiB and LoKr 22.27 GiB at 512x512, out of 31.58 GiB.

## LoKr factor

One training step with the kernels off and on. Same model and settings as above.

| Factor | Resolution | Before | After | Change |
|---|---|---:|---:|---:|
| 4 | 512x512 | 2.306 s | 1.693 s | -26.6% |
| 8 | 512x512 | 2.042 s | 1.276 s | -37.5% |
| 8 | 1024x1024 | 7.301 s | 4.608 s | -36.9% |
| 16 | 512x512 | 2.653 s | 1.367 s | -48.5% |
| 16 | 1024x1024 | 9.662 s | 4.802 s | -50.3% |

- Factor 4 and 16 are medians or means of 5 to 13 steps from short runs. Factor 4 was run with every block checkpointed, and was not measured at 1024x1024.
- At 1024x1024 the stock operations do not fit in L1 with factor 16 and were run in pieces.
- Factor 16 is not faster than factor 8 yet, although it needs less arithmetic: with a larger w1 less L1 is left, so kernel 13 reads the upstream gradient from DRAM more often.
- LoKr sizes used by models of width 3072, 3840, 4096, 4608 and 6144 were tested on random values with factor 4, 8 and 16 at 1088 and 4160 tokens (108 cases). All pass the rules in the README. Forward plus backward of one adapter layer takes 37% to 91% less time than with the stock operations.

## Kernels on their own

4160 tokens, ms per call.

| No. | Operation | Before | After | Change |
|---|---|---:|---:|---:|
| 16 | x @ W, head merge + 6144 -> 6144 | 1.628 | 1.398 | -14.1% |
| 1 | base + LoRA up, 6144 -> 6144 | 2.237 | 1.725 | -22.9% |
| 19 | two outputs, 6144 -> 1536 + 1536 | 1.119 | 0.775 | -30.8% |
| 3 + 13 | LoKr forward + backward, 6144 -> 6144 | 10.941 | 2.685 | -75.5% |
| 3 + 13 | LoKr forward + backward, 6144 -> 1536 | 6.816 | 1.107 | -83.8% |
| 3 | LoKr forward + backward, 6144 -> 16384 | 14.589 | 5.655 | -61.2% |
| 3 | LoKr forward + backward, 16384 -> 6144 | 14.215 | 5.082 | -64.2% |
| 5 | LoRA up backward (dH, dB), N 6144 | 1.330 | 0.300 | -77.4% |
| 5 | LoRA up backward (dH, dB), N 16384 | 3.482 | 0.488 | -86.0% |
| 29 | LoRA down forward + backward, 6144 -> 32 | 1.870 | 0.700 | -62.6% |
| 29 | LoRA down forward + backward, 16384 -> 32 | 5.010 | 2.060 | -58.9% |
| 21 | LoKr + base output, 768 x 2048 factor | 2.365 | 1.598 | -32.4% |
| silu | SiLU backward, width 16384 | 5.832 | 1.585 | -72.8% |
| 23a | h + g \* z | 0.691 | 0.445 | -35.6% |
| 23b | y \* sigmoid(z), backward | 1.892 | 0.728 | -61.5% |
| 23c | silu(u) \* v, forward | 1.592 | 1.032 | -35.2% |
| 23c | silu(u) \* v, backward | 8.308 | 2.137 | -74.3% |
| 23d | a \* n + b | 0.734 | 0.377 | -48.6% |
| 23e | backward of h + g \* z | 0.852 | 0.520 | -39.0% |
| 23e | backward of a \* n + b | 0.980 | 0.523 | -46.6% |

Small inputs (around 100 tokens) can be slower than the stock operations.

### Functions without new device code

4160 tokens, ms per call. The README says what each function does.

| Function | Before | After | Change |
|---|---:|---:|---:|
| `ops.rms_norm(x, w, eps)` | 1.29 | 0.35 | -72.9% |
| `ops.permute(x, order)` | 1.35 | 0.30 | -77.8% |
| `autograd.lora.SumUpDown` | 4.94 | 3.87 | -21.7% |
| `autograd.lokr.LoKrLinear` | 4.47 | 3.82 | -14.5% |
| `lora_down(x, a, wide=True)` | 1.06 | 0.62 | -41.5% |
| `LoKrTile` with `drop_z=True` | 1.11 | 0.72 | -35.1% |
| `autograd.cut.DropHead` | 28.8 | 0.3 | -99.0% |

## Accuracy

Relative L2 error of the adapter gradients against an fp32 CPU reference, median / P95 over 112 layers. Each transformer block is run on its own with the same input, weights and upstream gradient.

| Gradient | CPU, bf16 | Card, stock operations | Card, kernels |
|---|---:|---:|---:|
| LoRA up (B) | 0.84% / 1.52% | 1.52% / 2.42% | 1.52% / 2.43% |
| LoRA down (A) | 0.82% / 1.48% | 1.68% / 2.54% | 1.70% / 2.54% |
| LoKr W2 | 0.85% / 1.49% | 1.85% / 2.69% | 1.85% / 2.65% |
| LoKr W1 | 0.86% / 1.63% | 2.09% / 2.88% | 2.09% / 2.99% |

The smallest cosine similarity with the kernels is 0.99925. Parts of the model that need extra precision handling keep the stock operations and are not in this table. The bit-identical kernels in the README table add no error at all. The table was measured without the functions that need no new device code. With them the medians change by less than 0.01 percentage points.

Raw samples: [data/training_steps.json](data/training_steps.json), [data/kernels.json](data/kernels.json)
