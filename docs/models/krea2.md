# Krea 2

English | [한국어](krea2.ko.md)

As of 2026-12-25. One p150a, 110 cores, `kohakutt` 0.1.0, batch 1, LoRA rank 32, LoKr factor 8, bfp8 base weights, 28 transformer blocks. Before = the same training script with stock operations.

## Training step

| Case | Before | After | Change | Speedup |
|---|---:|---:|---:|---:|
| LoRA 1024x1024 | 4.893 s | 3.680 s | -24.8% | 1.33x |
| LoRA 512x512 | 1.323 s | 0.990 s | -25.1% | 1.34x |
| LoKr 1024x1024 | 7.301 s | 4.608 s | -36.9% | 1.58x |
| LoKr 512x512 | 2.042 s | 1.276 s | -37.5% | 1.60x |

Median of 30 steps (before: 10) after 6 warm-up steps. After = all kernels that apply and the functions without new device code, with `KTT_NORM_DYNAMIC=0`. The card lowers its clock when it gets hot, which changes the step time by 1 to 2%.

## Card memory

Peak during a step with the kernels, same setup as above. The card has 31.58 GiB.

| Case | Peak | Free | Used |
|---|---:|---:|---:|
| LoRA 1024x1024 | 23.78 GiB | 7.80 GiB | 75% |
| LoRA 512x512 | 19.24 GiB | 12.34 GiB | 61% |
| LoKr 1024x1024 | 25.39 GiB | 6.19 GiB | 80% |
| LoKr 512x512 | 22.27 GiB | 9.31 GiB | 71% |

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
- Factor 16 is not faster than factor 8 yet, although it needs less arithmetic: with a larger w1 less L1 is left, so the fused backward (`mcast=True`) reads the upstream gradient from DRAM more often.

## Accuracy

Relative L2 error of the adapter gradients against an fp32 CPU reference, median / P95 over 112 layers. Each transformer block is run on its own with the same input, weights and upstream gradient.

| Gradient | CPU, bf16 | Card, stock operations | Card, kernels |
|---|---:|---:|---:|
| LoRA up (B) | 0.84% / 1.52% | 1.52% / 2.42% | 1.52% / 2.43% |
| LoRA down (A) | 0.82% / 1.48% | 1.68% / 2.54% | 1.70% / 2.54% |
| LoKr W2 | 0.85% / 1.49% | 1.85% / 2.69% | 1.85% / 2.65% |
| LoKr W1 | 0.86% / 1.63% | 2.09% / 2.88% | 2.09% / 2.99% |

The smallest cosine similarity with the kernels is 0.99925. Parts of the model that need extra precision handling keep the stock operations and are not in this table. The bit-identical kernels in the README table add no error at all. The table was measured without the functions that need no new device code. With them the medians change by less than 0.01 percentage points.

Raw samples: [../data/krea2_steps.json](../data/krea2_steps.json)
