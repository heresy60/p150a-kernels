# Krea 2

English | [한국어](krea2.ko.md)

As of 2026-12-31, version 0.6.0. One p150a, 110 cores, `kohakutt` 0.1.0, batch 1, bfp8 base weights, 28 transformer blocks.

**Stock operations** means the same training script with only the tile kernels `retile`, `addcast` and `rotate` of this package, and without its other kernels and the functions that need no new device code. So the speedup leaves out what these three save. They were Python kernels when the table was measured and are C++ since version 0.5.0, with the same bits and, in the trainings where we compared them, the same step times.

## Training step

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

- **Stock operations** and **With the kernels**: one image with 64 text tokens, two runs of each in turns. Medians of 10 and 30 steps, without the first 6 steps of every run. The stock operations are from 2026-12-26, the kernels from 2026-12-27 with version 0.4.0, before the multicasts were fixed. With the fix, four of these settings (rank 32 and factor 8) changed by less than 1%.
- **Real training**: 26 images, each caption padded only to its own multiple of 32 tokens, gradients checked for `inf` in every step. "-" means that it did not fit: factor 4 ran out of memory in step 4 ([why](#card-memory)). Factor 8 is from version 0.4.0, the others are from version 0.6.0 (2026-12-31).
- With the kernels = all kernels that apply, the functions without new device code, the attention in HiFi4 as described [below](#attention-in-hifi4), `gated_add` with `way=1`, the time embedding and modulation values computed in HiFi4, and `attention_backward` on rings. `KTT_NORM_DYNAMIC=0` in all columns.
- With the kernels of 0.3.0 the card ran at 1,140 to 1,340 MHz instead of 1,350 MHz, which cost part of the gain: [clock and power](../results.md#clock-and-power).
- Factor 4 was run with every block checkpointed, and was not measured at 1024x1024.
- At 1024x1024 the stock operations do not fit in L1 with factor 16 and were run in pieces.
- Factor 16 is not faster than factor 8, although it needs less arithmetic: with a larger w1 less L1 is left, so the fused backward (`mcast=True`) reads the upstream gradient from DRAM more often.

## Other LoRA ranks

Median step on one image, one run each, 2026-12-27, without the attention rings. With 0.3.2 the LoRA layers of ranks other than 32 ran the stock operations. Rank 32 used the same kernels in both columns, so its difference shows the noise.

| Model | Method | Rank | Resolution | 0.3.2 | 0.4.0 | Change | Peak memory, 0.3.2 | Peak memory, 0.4.0 |
|---|---|---|---|---:|---:|---:|---:|---:|
| Krea 2 | LoRA | rank 8 | 512x512 | 1.089 s | 1.035 s | -5.0% | 18.8 GiB | 19.2 GiB |
| Krea 2 | LoRA | rank 16 | 512x512 | 1.085 s | 1.030 s | -5.1% | 18.8 GiB | 19.2 GiB |
| Krea 2 | LoRA | rank 32 | 512x512 | 0.981 s | 0.999 s | +1.8% | 19.1 GiB | 19.1 GiB |
| Krea 2 | LoRA | rank 64 | 512x512 | 1.064 s | 0.940 s | -11.7% | 20.1 GiB | 20.5 GiB |
| Krea 2 | LoRA | rank 96 | 512x512 | 1.094 s | 0.964 s | -11.8% | 21.5 GiB | 21.9 GiB |
| Krea 2 | LoRA | rank 128 | 512x512 | 1.118 s | 0.998 s | -10.7% | 22.9 GiB | 23.3 GiB |
| Krea 2 | LoRA | rank 8 | 1024x1024 | 3.959 s | 3.520 s | -11.1% | 22.2 GiB | 23.4 GiB |
| Krea 2 | LoRA | rank 16 | 1024x1024 | 3.944 s | 3.524 s | -10.6% | 22.2 GiB | 23.4 GiB |
| Krea 2 | LoRA | rank 32 | 1024x1024 | 3.501 s | 3.501 s | +0.0% | 23.3 GiB | 23.3 GiB |
| Krea 2 | LoRA | rank 64 | 1024x1024 | 3.928 s | 3.729 s | -5.1% | 24.1 GiB | 24.7 GiB |
| Krea 2 | LoRA | rank 96 | 1024x1024 | 4.016 s | 3.685 s | -8.2% | 25.8 GiB | 26.1 GiB |
| Krea 2 | LoRA | rank 128 | 1024x1024 | 4.045 s | 3.785 s | -6.4% | 27.6 GiB | 27.6 GiB |

We have not trained to the end with a rank other than 32.

## Card memory

Peak during a step. The card has 31.58 GiB.

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | With the kernels, longest caption | Free |
|---|---|---|---|---:|---:|---:|---:|
| Krea 2 | LoRA | rank 32 | 1024x1024 | 24.15 GiB | 23.31 GiB | 26.12 GiB | 5.46 GiB |
| Krea 2 | LoRA | rank 32 | 512x512 | 20.72 GiB | 19.07 GiB | 20.46 GiB | 10.86 GiB |
| Krea 2 | LoKr | factor 8 | 1024x1024 | 26.05 GiB | 24.95 GiB | 27.57 GiB | 4.01 GiB |
| Krea 2 | LoKr | factor 8 | 512x512 | 24.31 GiB | 22.10 GiB | 23.87 GiB | 7.71 GiB |
| Krea 2 | LoKr | factor 16 | 1024x1024 | 24.13 GiB | 23.46 GiB | 26.26 GiB | 5.32 GiB |
| Krea 2 | LoKr | factor 16 | 512x512 | 22.95 GiB | 20.69 GiB | 22.55 GiB | 8.63 GiB |
| Krea 2 | LoKr | factor 4 | 512x512 | 30.01 GiB | 29.25 GiB | - | 2.33 GiB |

The first two columns are the same image with 64 text tokens. The longest caption of our training images has 96. Free is counted from the highest value of the row. The LoRA value for the longest caption at 1024x1024 was measured on 2026-12-30, in one pass over 26 images, the others in the step with the longest caption of a real training.

Factor 4 trains 801 million values, factor 8 200 million and factor 16 50 million. Each value needs a weight, a gradient and two AdamW states in fp32. That is 11.94 GiB with factor 4, 2.98 GiB with factor 8 and 0.75 GiB with factor 16 (calculated). With one image factor 4 leaves 2.33 GiB free. Our 26 images need more than that: they have longer captions and four shapes (two image sizes, each with 64 and 96 text tokens), and the card keeps the programs of every shape.

## Accuracy

Relative L2 error of the adapter gradients against an fp32 CPU reference, median / P95 over 112 layers. Each transformer block is run on its own with the same input, weights and upstream gradient.

| Gradient | CPU, bf16 | Card, stock operations | Card, kernels |
|---|---:|---:|---:|
| LoRA up (B) | 0.84% / 1.52% | 1.52% / 2.42% | 1.52% / 2.43% |
| LoRA down (A) | 0.82% / 1.48% | 1.68% / 2.54% | 1.70% / 2.54% |
| LoKr W2 | 0.85% / 1.49% | 1.85% / 2.69% | 1.85% / 2.65% |
| LoKr W1 | 0.86% / 1.63% | 2.09% / 2.88% | 2.09% / 2.99% |

The smallest cosine similarity with the kernels is 0.99925. Two parts of the model are not in this table: the text layers, which keep the stock operations, and one block that now uses `attention_backward`. Its attention backward was built from stock operations in fp32 when the table was measured ([its accuracy](../results.md#accuracy-of-attention_backward)). The kernels that are bit-identical according to the README add no error at all. The table was measured in HiFi2 and without the functions that need no new device code. With them the medians change by less than 0.01 percentage points.

The tables on this page are older than `gated_add` with `way=1` and the modulation values in HiFi4. We checked these two on the whole model (LoRA rank 32, 512x512, 26 images, CPU fp32 reference). The median error of the adapter gradients fell from 7.1% to 5.9% in the last 7 blocks and from 7.4% to 6.4% in the 7 blocks before them. In the earlier blocks the error varies too much between images (5% to over 200%) to tell: it fell in 11 of the 26 images.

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
