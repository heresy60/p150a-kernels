# MOSS-Image

English | [한국어](moss.ko.md)

As of 2026-12-31, version 0.6.0. MOSS-Image-Base, one p150a, 110 cores, `kohakutt` 0.1.0, batch 1, LoRA or LoKr with a full-size W2, on 246 layers in 41 blocks, base weights in bf16, 42 transformer blocks.

**Stock operations** means the same model code with the stock operations and every block checkpointed. With LoKr it also uses the tile kernel `retile` of this package, because that was the fastest way we found. So the LoKr speedups leave out what `retile` saves. It was a Python kernel when the table was measured and is C++ since version 0.5.0, with the same bits and, in the trainings where we compared them, the same step times.

## Training step

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | Speedup | Real training |
|---|---|---|---|---:|---:|---:|---:|
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 6.247 s | 1.537 s | 4.07x | 1.572 s (500 steps) |
| MOSS-Image | LoRA | rank 32 | 512x512 | 1.630 s | 0.361 s | 4.52x | 0.386 s (2,500 steps) |
| MOSS-Image | LoKr | factor 8 | 1024x1024 | 9.035 s | 1.942 s | 4.65x | 1.964 s (200 steps) |
| MOSS-Image | LoKr | factor 8 | 512x512 | 2.930 s | 0.463 s | 6.32x | 0.478 s (2,500 steps) |
| MOSS-Image | LoKr | factor 16 | 1024x1024 | 11.528 s | 1.854 s | 6.22x | 1.882 s (200 steps) |
| MOSS-Image | LoKr | factor 16 | 512x512 | 3.950 s | 0.446 s | 8.85x | 0.458 s (500 steps) |

- **Stock operations** and **With the kernels**: one image, measured in turns within one run. Medians of 10 and 30 steps. Forward, backward, optimizer and reading the loss are included. Measured before the multicasts were fixed. With the fix, LoRA rank 32 and LoKr factor 8 at 1024x1024 changed by less than 1%.
- **Real training**: 20 images, gradients checked for `inf` in every step. LoRA is from version 0.4.0, LoKr from version 0.6.0 (2026-12-31).
- With the kernels, `attention_backward` runs on rings. At 1024x1024, 40 other blocks also use `attention_ring.ordinary`. At 512x512 they do not, because it is 1 to 2 ms per step slower there.
- `KTT_NORM_DYNAMIC=0` in all columns.
- With the kernels the card lowers its clock: [clock and power](../results.md#clock-and-power). With version 0.3.0, LoRA at 1024x1024 took 1.505 s in the first step at 1,350 MHz and 1.63 to 1.64 s once the chip was close to 80 °C and ran at about 1,200 MHz.

## Where the time went

The gain comes from the kernels of this repository and from changes on the model side. LoRA rank 32 at 1024x1024 on 2026-12-25, added one by one from the top, all in one run:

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
| Attention backward on rings | 1.65 s | 1.57 s | 0.084 s |

- The kernels need a token count that is a multiple of 32. Captions of this model have any length, so empty tokens are appended and separated by the list of sequence lengths: real tokens never see them.
- Some blocks protect the precision of their attention with fp32 formulas. Their backward now uses `attention_backward`. At 1024x1024 its median and worst errors against fp64 over 26 images are smaller than those of the formulas built from stock operations ([numbers](../results.md#accuracy-of-attention_backward)).

## Other LoRA ranks

Median step on one image, one run each, 2026-12-27, without the attention rings. With 0.3.2 the LoRA layers of ranks other than 32 ran the stock operations. Rank 32 used the same kernels in both columns, so its difference shows the noise.

| Model | Method | Rank | Resolution | 0.3.2 | 0.4.0 | Change | Peak memory, 0.3.2 | Peak memory, 0.4.0 |
|---|---|---|---|---:|---:|---:|---:|---:|
| MOSS-Image | LoRA | rank 8 | 512x512 | 0.564 s | 0.436 s | -22.8% | 15.8 GiB | 16.1 GiB |
| MOSS-Image | LoRA | rank 16 | 512x512 | 0.562 s | 0.439 s | -21.9% | 15.8 GiB | 16.1 GiB |
| MOSS-Image | LoRA | rank 32 | 512x512 | 0.421 s | 0.412 s | -2.0% | 15.8 GiB | 15.8 GiB |
| MOSS-Image | LoRA | rank 64 | 512x512 | 0.526 s | 0.442 s | -16.0% | 16.7 GiB | 16.7 GiB |
| MOSS-Image | LoRA | rank 96 | 512x512 | 0.545 s | 0.458 s | -16.1% | 17.6 GiB | 17.6 GiB |
| MOSS-Image | LoRA | rank 128 | 512x512 | 0.568 s | 0.470 s | -17.2% | 18.5 GiB | 18.5 GiB |
| MOSS-Image | LoRA | rank 8 | 1024x1024 | 2.455 s | 1.653 s | -32.7% | 25.3 GiB | 25.3 GiB |
| MOSS-Image | LoRA | rank 16 | 1024x1024 | 2.442 s | 1.654 s | -32.3% | 25.3 GiB | 25.3 GiB |
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 1.628 s | 1.619 s | -0.5% | 25.3 GiB | 25.3 GiB |
| MOSS-Image | LoRA | rank 64 | 1024x1024 | 2.364 s | 1.742 s | -26.3% | 26.2 GiB | 26.2 GiB |
| MOSS-Image | LoRA | rank 96 | 1024x1024 | 2.431 s | 1.762 s | -27.5% | 27.0 GiB | 27.0 GiB |
| MOSS-Image | LoRA | rank 128 | 1024x1024 | 2.432 s | 1.930 s | -20.7% | 27.8 GiB | 27.8 GiB |

We have not trained to the end with a rank other than 32.

## Card memory

Peak during a step. The card has 31.58 GiB.

| Model | Method | Rank / factor | Resolution | Stock operations | With the kernels | With the kernels, longest caption | Free |
|---|---|---|---|---:|---:|---:|---:|
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 18.96 GiB | 25.10 GiB | 25.64 GiB | 5.94 GiB |
| MOSS-Image | LoRA | rank 32 | 512x512 | 11.51 GiB | 15.80 GiB | 16.05 GiB | 15.53 GiB |
| MOSS-Image | LoKr | factor 8 | 1024x1024 | 19.21 GiB | 24.84 GiB | 25.35 GiB | 6.23 GiB |
| MOSS-Image | LoKr | factor 8 | 512x512 | 11.70 GiB | 18.80 GiB | - | 12.78 GiB |
| MOSS-Image | LoKr | factor 16 | 1024x1024 | 18.81 GiB | 24.45 GiB | 24.94 GiB | 6.64 GiB |
| MOSS-Image | LoKr | factor 16 | 512x512 | 11.32 GiB | 18.24 GiB | 18.60 GiB | 12.98 GiB |

The first two columns are the same image with 64 text tokens. The longest caption of our training images has 70. Free is counted from the highest value of the row. "-" was not measured. The LoRA value for the longest caption at 1024x1024 is from a training with 26 images, the others from the trainings with 20 images in the table at the top. There LoRA peaked at 25.43 GiB at 1024x1024.

## Accuracy

Relative L2 error against a CPU fp32 reference at 512x512 with the real weights. Every block gets the reference input; the card gradient is chained from the last block to the first.

| Value | Card, stock operations | Card, with the kernels |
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

An earlier check of the same effect, from 2026-12-25: when the card runs from end to end, small forward differences of this model grow in blocks 22 to 27, and the gradients of the front blocks (0-21) match the reference less well. The stock operations behave the same way: over 28 runs with 0.1% noise on the input, the mean cosine similarity is 0.659 with the stock operations and 0.618 with the kernels. The first 14 runs gave 0.664 and 0.580, and 14 more with new noise gave 0.654 and 0.655. The two sets disagree, so this does not show a difference between the two.

Raw samples: [../data/moss_steps.json](../data/moss_steps.json)
