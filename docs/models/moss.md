# MOSS-Image

English | [한국어](moss.ko.md)

As of 2026-12-25. MOSS-Image-Base, one p150a, 110 cores, `kohakutt` 0.1.0, batch 1, LoRA rank 32 or LoKr with a full-size W2, on 246 layers in 41 blocks, base weights in bf16, 42 transformer blocks. "Before" is the same model code with the stock operations and every block checkpointed.

## Training step

| Case | Before | After | Change | Speedup |
|---|---:|---:|---:|---:|
| LoRA 1024x1024 | 6.248 s | 1.952 s | -68.8% | 3.20x |
| LoRA 512x512 | 1.630 s | 0.441 s | -72.9% | 3.70x |
| LoKr factor 8, 1024x1024 | 10.480 s | 2.533 s | -75.8% | 4.14x |
| LoKr factor 8, 512x512 | 3.309 s | 0.604 s | -81.7% | 5.48x |
| LoKr factor 16, 1024x1024 | 12.974 s | 2.574 s | -80.2% | 5.04x |
| LoKr factor 16, 512x512 | 4.430 s | 0.678 s | -84.7% | 6.53x |

Medians of 4 steps at 1024x1024 and 9 at 512x512 (before: 3 and 5). `KTT_NORM_DYNAMIC=0`. LoKr before = the fastest way we found with stock operations, including the Python tile kernel `retile`. Forward, backward, optimizer and reading the loss are included. The 1024x1024 rows were measured on a hot card, which lowers its clock: on a cooler card the same LoRA step took 1.79 s.

## Where the time went

"After" contains changes on the model side as well as the kernels of this repository. LoRA at 1024x1024, added one by one from the top, all in one run:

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
- The kernels need a token count that is a multiple of 32. Captions of this model have any length, so empty tokens are appended and separated by the list of sequence lengths: real tokens never see them.
- Some blocks protect the precision of their attention. Their formulas are unchanged, and the output and every gradient are bit-identical.

## Card memory

Peak during a training step. The card has 31.58 GiB.

| Case | Before | After | Free after | Used |
|---|---:|---:|---:|---:|
| LoRA 1024x1024 | 18.34 GiB | 26.48 GiB | 5.10 GiB | 84% |
| LoRA 512x512 | 11.33 GiB | 16.02 GiB | 15.56 GiB | 51% |
| LoKr factor 8, 1024x1024 | 18.60 GiB | 29.56 GiB | 2.02 GiB | 94% |
| LoKr factor 8, 512x512 | 11.46 GiB | 18.99 GiB | 12.59 GiB | 60% |
| LoKr factor 16, 1024x1024 | 18.19 GiB | 29.14 GiB | 2.44 GiB | 92% |
| LoKr factor 16, 512x512 | 11.10 GiB | 18.62 GiB | 12.96 GiB | 59% |

## Accuracy

Relative L2 error against a CPU fp32 reference at 512x512 with the real weights. Every block gets the reference input; the card gradient is chained from the last block to the first.

| Value | Card, stock operations | Card, after |
|---|---:|---:|
| Output of one block, median | 0.282% | 0.283% |
| LoRA gradients, blocks 0-21, median | 4.09% | 4.12% |
| LoRA gradients, blocks 22-41, median | 2.59% | 2.63% |

The table is for LoRA and was measured before `situ` was added, which is bit-identical. For LoKr factor 8, three blocks were checked on their own against fp64 at 512x512: the output and adapter gradient errors are at the level of the stock operations. No long LoKr training of this model has been run yet.

Without the reference inputs, when the card runs from end to end, small forward differences of this model grow in blocks 22 to 27, and the gradients of the front blocks (0-21) match the reference less well. The stock operations behave the same way: over 28 runs with 0.1% noise on the input, the mean cosine similarity is 0.659 with the stock operations and 0.618 after. The first 14 runs gave 0.664 and 0.580, and 14 more with new noise gave 0.654 and 0.655.

Raw samples: [../data/moss_steps.json](../data/moss_steps.json)
