# MOSS-Image

English | [한국어](moss.ko.md)

As of 2026-12-26, version 0.3.0. MOSS-Image-Base, one p150a, 110 cores, `kohakutt` 0.1.0, batch 1, LoRA or LoKr with a full-size W2, on 246 layers in 41 blocks, base weights in bf16, 42 transformer blocks. Stock operations = the same model code with the stock operations and every block checkpointed.

## Training step

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | Speedup | 500-step training |
|---|---|---|---|---:|---:|---:|---:|
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 6.247 s | 1.631 s | 3.83x | 1.656 s |
| MOSS-Image | LoRA | rank 32 | 512x512 | 1.630 s | 0.368 s | 4.43x | 0.392 s \* |
| MOSS-Image | LoKr | factor 8 | 1024x1024 | 9.035 s | 2.026 s | 4.46x | 2.057 s |
| MOSS-Image | LoKr | factor 8 | 512x512 | 2.929 s | 0.471 s | 6.22x | 0.489 s \* |
| MOSS-Image | LoKr | factor 16 | 1024x1024 | 11.528 s | 1.942 s | 5.94x | 1.973 s |
| MOSS-Image | LoKr | factor 16 | 512x512 | 3.950 s | 0.454 s | 8.70x | 0.472 s \* |

- **Stock operations** and **With the kernels**: one image, measured in turns within one run. Medians of 10 and 30 steps. Forward, backward, optimizer and reading the loss are included.
- **500-step training**: median without the first 10 steps, 20 images, gradients checked for `inf` in every step. \* 2,500 steps on the same day.
- `KTT_NORM_DYNAMIC=0` in all columns. LoKr with the stock operations = the fastest way we found with them, including the Python tile kernel `retile`.
- With the kernels the card lowers its clock: [clock and power](../results.md#clock-and-power). LoRA at 1024x1024 takes 1.505 s in the first step at 1,350 MHz and 1.63 to 1.64 s once the chip is close to 80 °C and runs at about 1,200 MHz.

## Where the time went

"After" contains changes on the model side as well as the kernels of this repository. LoRA rank 32 at 1024x1024 on 2026-12-25, added one by one from the top, all in one run:

| Added | Step | Saved |
|---|---:|---:|
| Stock operations | 6.221 s | |
| Norm and rotary embedding of q and k in tile order (`retile`, `rotate`), attention by sequence lengths | 4.980 s | 1.241 s |
| LoRA kernels (`sum_gemm`, `lora_down`, `lora_up_bwd`) with `gated_add` and `modulate` | 3.961 s | 1.019 s |
| Head rearrangement of the protected blocks with `retile` | 3.586 s | 0.375 s |
| Attention output, first residual and activation output kept instead of recomputed | 3.046 s | 0.540 s |
| Activation (SiTU) in one program each way (`situ`, `situ_bwd`) | 1.903 s | 1.143 s |
| 10 blocks without checkpointing | 1.925 s | -0.022 s |

- The last row is within the noise (single steps from 1.89 to 2.00 s).

Added after that, for the same case. Each row was measured in turns against the version before it. The rows come from different runs, so the times do not continue from row to row:

| Added | Before | After | Saved |
|---|---:|---:|---:|
| Output of the first feed-forward layer kept instead of recomputed (39 blocks), in place of the 10 blocks without checkpointing | 1.853 s | 1.823 s | 0.030 s |
| Norm and rotary embedding of q and k in one program each way (`norm_rotate`) | 1.788 s | 1.673 s | 0.115 s |
| Blocks that protect the precision of their attention are not recomputed | 1.749 s | 1.676 s | 0.073 s |
| q, k and v kept instead of recomputed (20 blocks) | | | 0.032 s |
| `situ` and `situ_bwd` with fewer instructions | 1.601 s | 1.573 s | 0.028 s |

- The kernels need a token count that is a multiple of 32. Captions of this model have any length, so empty tokens are appended and separated by the list of sequence lengths: real tokens never see them.
- Some blocks protect the precision of their attention with fp32 formulas. Their backward now uses `attention_backward`. Its error against fp64 is smaller than that of the formulas built from stock operations on all 20 training images we checked at 512x512 ([numbers](../results.md#accuracy-of-attention_backward)). We have not checked it at 1024x1024.

## Card memory

Peak during a step, one image with 64 text tokens. The card has 31.58 GiB.

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | Free |
|---|---|---|---|---:|---:|---:|
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 18.96 GiB | 25.10 GiB | 6.48 GiB |
| MOSS-Image | LoRA | rank 32 | 512x512 | 11.51 GiB | 15.80 GiB | 15.78 GiB |
| MOSS-Image | LoKr | factor 8 | 1024x1024 | 19.21 GiB | 25.04 GiB | 6.54 GiB |
| MOSS-Image | LoKr | factor 8 | 512x512 | 11.70 GiB | 18.80 GiB | 12.78 GiB |
| MOSS-Image | LoKr | factor 16 | 1024x1024 | 18.81 GiB | 24.62 GiB | 6.96 GiB |
| MOSS-Image | LoKr | factor 16 | 512x512 | 11.32 GiB | 18.24 GiB | 13.34 GiB |

The longest caption of our training images has 70 tokens and needs about 0.2 GiB more at 1024x1024 (calculated). `attention_backward` runs two heads at a time (`chunk=2`), which takes 1.5 GiB less at 1024x1024 than eight at a time, with the same bits and the same step time.

## Accuracy

Relative L2 error against a CPU fp32 reference at 512x512 with the real weights. Every block gets the reference input; the card gradient is chained from the last block to the first.

| Value | Card, stock operations | Card, after |
|---|---:|---:|
| Output of one block, median | 0.282% | 0.283% |
| LoRA gradients, blocks 0-21, median | 4.09% | 4.12% |
| LoRA gradients, blocks 22-41, median | 2.59% | 2.63% |

The table is for LoRA and was measured on 2026-12-25.

Since then the residual sums use `gated_add` with `way=1`, and the time embedding and modulation values are computed in HiFi4. Both remove errors that always point in the same direction and add up over the blocks. The next table is the whole model from end to end, without reference inputs: relative L2 error of the adapter gradients for a trained LoRA (rank 32) at 512x512, CPU fp32 reference. For each of the 26 images the median over the layers, then the median over the images.

| Gradients of | Card, stock operations | Card, with the kernels | CPU, bf16 |
|---|---:|---:|---:|
| Blocks 0-19 | 109.5% | 96.0% | 95.8% |
| Blocks 20-29 | 41.2% | 34.0% | 44.8% |
| Blocks 30-41 | 14.4% | 6.3% | 5.7% |

- In blocks 30 to 41 the error is smaller than with the stock operations in all 26 images.
- In the front blocks this model reacts strongly to tiny differences. A CPU with bf16 is off by as much, and the values differ a lot between images, so the first row does not show an improvement.
- For LoKr factor 8, three blocks were checked on their own against fp64 at 512x512: the output and adapter gradient errors are at the level of the stock operations. LoKr has not been checked on the whole model. LoKr factor 8 and 16 were trained for 2,500 steps at 512x512 and 500 steps at 1024x1024 without a wrong value (`inf` or `NaN`).

An earlier check of the same effect, from 2026-12-25: when the card runs from end to end, small forward differences of this model grow in blocks 22 to 27, and the gradients of the front blocks (0-21) match the reference less well. The stock operations behave the same way: over 28 runs with 0.1% noise on the input, the mean cosine similarity is 0.659 with the stock operations and 0.618 after. The first 14 runs gave 0.664 and 0.580, and 14 more with new noise gave 0.654 and 0.655.

Raw samples: [../data/moss_steps.json](../data/moss_steps.json)
