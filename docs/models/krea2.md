# Krea 2

English | [한국어](krea2.ko.md)

As of 2026-12-25. One p150a, 110 cores, `kohakutt` 0.1.0, batch 1, LoRA rank 32, LoKr factor 8, bfp8 base weights, 28 transformer blocks. Before = the same training script without the C++ kernels and without the functions that need no new device code. The Python tile kernels (`retile`, `addcast`, `rotate`) are on in both columns.

## Training step

| Case | Before | After | Change | Speedup |
|---|---:|---:|---:|---:|
| LoRA 1024x1024 | 4.893 s | 3.469 s | -29.1% | 1.41x |
| LoRA 512x512 | 1.323 s | 1.028 s | -22.3% | 1.29x |
| LoKr 1024x1024 | 7.301 s | 4.454 s | -39.0% | 1.64x |
| LoKr 512x512 | 2.042 s | 1.264 s | -38.1% | 1.62x |

Median of 30 steps (before: 10) after 6 warm-up steps. After = all kernels that apply and the functions without new device code, with `KTT_NORM_DYNAMIC=0`, and the attention in HiFi4 as described [below](#attention-in-hifi4). The card lowers its clock when it gets hot, which changes the step time by 1 to 2%.

## Card memory

Peak during a step with the kernels, same setup as above. The card has 31.58 GiB.

| Case | Peak | Free | Used |
|---|---:|---:|---:|
| LoRA 1024x1024 | 23.73 GiB | 7.85 GiB | 75% |
| LoRA 512x512 | 19.22 GiB | 12.36 GiB | 61% |
| LoKr 1024x1024 | 25.34 GiB | 6.24 GiB | 80% |
| LoKr 512x512 | 22.25 GiB | 9.33 GiB | 70% |

## LoKr factor

One training step with the kernels off and on. Same model and settings as above.

| Factor | Resolution | Before | After | Change |
|---|---|---:|---:|---:|
| 4 | 512x512 | 2.306 s | 1.693 s | -26.6% |
| 8 | 512x512 | 2.042 s | 1.264 s | -38.1% |
| 8 | 1024x1024 | 7.301 s | 4.454 s | -39.0% |
| 16 | 512x512 | 2.653 s | 1.367 s | -48.5% |
| 16 | 1024x1024 | 9.662 s | 4.802 s | -50.3% |

- Factor 4 and 16 are medians or means of 5 to 13 steps from short runs. Factor 4 was run with every block checkpointed, and was not measured at 1024x1024.
- The factor 8 rows include `attention_backward` and the attention in HiFi4, which were added later. The rows of factor 4 and 16 do not, so their times cannot be compared directly.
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

The smallest cosine similarity with the kernels is 0.99925. Two parts of the model are not in this table: one block whose attention backward uses fp32 formulas (now `attention_backward`), and the text layers, which keep the stock operations. The bit-identical kernels in the README table add no error at all. The table was measured in HiFi2 and without the functions that need no new device code. With them the medians change by less than 0.01 percentage points.

## Attention in HiFi4

The matrix unit drops low digits in HiFi2, the default of the stock attention. In most blocks this costs one or two percent. In one block it costs far more: its largest attention score before the softmax is about 350, against 35 to 38 in the two blocks we compared it with. The gradient with respect to the scores is then the small difference of two large and nearly equal terms, so the lost digits turn into a large error of dq and dk, and of the `to_q` and `to_k` adapter gradients. The stock operations are affected in the same way as the kernels.

Running the attention of these blocks in HiFi4 fixes it. **Forward and backward have to be switched together:** with only one of them in HiFi4, dv was wrong by up to 100%.

```python
with kohakutt.numerics(fidelity="HiFi4"):   # around the forward call and around the backward call
    ...
```

This is a setting of the training script, not a kernel of this repository, and it is off unless the script turns it on.

Relative L2 error of the adapter gradients, median / P95 / worst, for the 104 layers (13 blocks) that are not in the table above. Three training images at 512x512, fp32 CPU reference, randomly initialised adapters.

| Gradient | CPU, bf16 | Card, stock operations | Kernels | Kernels, three blocks in HiFi4 | Kernels, all blocks in HiFi4 |
|---|---:|---:|---:|---:|---:|
| LoRA up (B) | 0.68 / 1.14 / 2.2% | 1.36 / 2.34 / 70.6% | 1.36 / 2.35 / 71.3% | 1.35 / 2.18 / 3.9% | 1.25 / 1.58 / 3.9% |
| LoRA down (A) | 0.67 / 1.15 / 2.1% | 1.54 / 2.60 / 73.3% | 1.54 / 2.63 / 73.8% | 1.52 / 2.36 / 4.1% | 1.41 / 1.71 / 4.1% |
| LoKr W2 | 0.70 / 1.17 / 2.3% | 1.71 / 2.59 / 31.2% | 1.71 / 2.58 / 32.0% | 1.66 / 2.40 / 3.6% | 1.52 / 1.83 / 3.6% |
| LoKr W1 | 0.71 / 1.30 / 2.6% | 1.92 / 2.91 / 31.7% | 1.92 / 2.86 / 32.8% | 1.89 / 2.69 / 3.7% | 1.75 / 2.19 / 3.7% |

Added time per step, measured by switching it on and off within one run (36 steps):

| Resolution | HiFi4 in | LoRA | LoKr |
|---|---|---:|---:|
| 512x512 | all blocks but one | +0.01 s | +0.01 s |
| 1024x1024 | all blocks but one | about +0.2 s | +0.20 s |
| 1024x1024 | three blocks | below the noise (0.03 s) | +0.03 s |

The step times at the top of this page use all blocks but one at 512x512 and three blocks at 1024x1024. The one left out is the block that uses `attention_backward`. Peak memory does not change.

Not known yet: whether this improves the trained images, and the adapter gradients at 1024x1024. There only the attention gradients were measured, on one step with all blocks but one in HiFi4: the worst dq error went from 8.5% to 1.7%.

Raw samples: [../data/krea2_steps.json](../data/krea2_steps.json)
