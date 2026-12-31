# Results

English | [한국어](results.ko.md)

Training results per model:

- [Krea 2](models/krea2.md)
- [MOSS-Image](models/moss.md)

This page has the times of the kernels themselves, which depend on the layer sizes and not on the model. It also says [which version](#versions-behind-the-training-tables) each step time of the training tables is from. One p150a, 110 cores, `kohakutt` 0.1.0. The matrix multiplications and `LoKrTile` (without `base=`) were measured on 2026-12-28 with version 0.4.0. `gated_add`, `situ` and `norm_rotate` are from 2026-12-26 and the rest from 2026-12-25. Of those, `Down` and `LoKrTile` with `base=` also use the multicasts that changed in 0.4.0, and we did not measure them again.

`retile`, `addcast`, `rotate`, `situ` and `norm_rotate` were Python kernels when they were measured. Version 0.5.0 replaced them with C++. The bits are the same, and with 4160 tokens the times differ by less than 0.5%, except for `norm_rotate_bwd`, which takes about 5% less.

## Kernels on their own

4160 tokens, ms per call.

| Kernel | Operation | Before | After | Change |
|---|---|---:|---:|---:|
| `tile_map_gemm` | x @ W, head merge + 6144 -> 6144 | 1.633 | 1.438 | -11.9% |
| `sum_gemm` | base + LoRA up, 6144 -> 6144 | 2.235 | 1.634 | -26.9% |
| `multi_gemm` | two outputs, 6144 -> 1536 + 1536 | 1.107 | 0.781 | -29.4% |
| `lora_up_bwd` | LoRA up backward (dH, dB), N 6144 | 1.330 | 0.300 | -77.4% |
| `lora_up_bwd` | LoRA up backward (dH, dB), N 16384 | 3.482 | 0.488 | -86.0% |
| `Down` | LoRA down forward + backward, 6144 -> 32 | 1.870 | 0.700 | -62.6% |
| `Down` | LoRA down forward + backward, 16384 -> 32 | 5.010 | 2.060 | -58.9% |
| `LoKrTile`, `mcast=True` | LoKr forward + backward, 6144 -> 6144 | 10.957 | 2.578 | -76.5% |
| `LoKrTile`, `mcast=True` | LoKr forward + backward, 6144 -> 1536 | 6.825 | 1.080 | -84.2% |
| `LoKrTile` | LoKr forward + backward, 6144 -> 16384 | 14.566 | 5.456 | -62.5% |
| `LoKrTile` | LoKr forward + backward, 16384 -> 6144 | 14.217 | 4.990 | -64.9% |
| `LoKrTile`, `base=` | LoKr + base output, 768 x 2048 factor | 2.365 | 1.598 | -32.4% |
| `silu_bwd` | SiLU backward, width 16384 | 5.832 | 1.585 | -72.8% |
| `gated_add` | h + g \* z | 0.686 | 0.433 | -36.9% |
| `gated_add`, `way=1` | h + g \* z, rounded once | 0.686 | 0.464 | -32.4% |
| `gate_bwd` | y \* sigmoid(z), backward | 1.892 | 0.728 | -61.5% |
| `swiglu` | silu(u) \* v, forward | 1.592 | 1.032 | -35.2% |
| `swiglu_bwd` | silu(u) \* v, backward | 8.308 | 2.137 | -74.3% |
| `modulate` | a \* n + b | 0.734 | 0.377 | -48.6% |
| `scale_bwd` | backward of h + g \* z | 0.852 | 0.520 | -39.0% |
| `scale_bwd` | backward of a \* n + b | 0.980 | 0.523 | -46.6% |
| `situ` | SiTU, 16384 -> 8192, forward | 10.550 | 1.202 | -88.6% |
| `situ_bwd` | SiTU, backward | 23.302 | 1.380 | -94.1% |
| `attention_backward` | accurate backward, 24 heads x 128, 24 k/v heads | 137.300 | 26.500 | -80.7% |
| `attention_backward` | accurate backward, 48 heads x 128, 12 k/v heads | 237.900 | 51.900 | -78.2% |
| `retile.stack` | stack 6144 as 8 slices, bf16 -> fp32 | 1.438 | 0.398 | -72.3% |
| `retile.unstack` | unstack 8 slices, fp32 -> bf16 | 1.393 | 0.352 | -74.7% |
| `addcast.add` | bf16 + fp32, width 6144 | 0.689 | 0.474 | -31.2% |
| `addcast.add` | bf16 + fp32, width 16384 | 1.806 | 1.227 | -32.1% |
| `rotate.rotate` | rotary embedding, 48 heads x 128 | 3.942 | 0.738 | -81.3% |
| `norm_rotate` | RMSNorm + rotary embedding, 24 heads x 128 | 0.618 | 0.167 | -73.0% |
| `norm_rotate_bwd` | backward, 24 heads x 128 | 0.752 | 0.295 | -60.8% |
| `norm_rotate` | RMSNorm + rotary embedding, 48 heads x 128 | 1.215 | 0.352 | -71.0% |
| `norm_rotate_bwd` | backward, 48 heads x 128 | 1.476 | 0.535 | -63.8% |

Small inputs (around 100 tokens) can be slower than the stock operations.

### Accuracy of `attention_backward`

Relative error against fp64 in the block that uses it, on inputs from real training steps at 1024x1024 with 26 images. Each cell is dq / dk / dv.

| Model | Backward | Median | Worst image |
|---|---|---:|---:|
| Krea 2 | Formulas from stock operations | 0.607 / 1.229 / 1.329% | 1.122 / 33.011 / 25.409% |
| Krea 2 | `attention_backward` | 0.099 / 0.136 / 0.091% | 0.117 / 0.506 / 0.832% |
| MOSS-Image | Formulas from stock operations | 0.432 / 0.447 / 0.220% | 1.340 / 1.470 / 0.549% |
| MOSS-Image | `attention_backward` | 0.220 / 0.188 / 0.064% | 0.423 / 0.487 / 0.183% |

In the Krea 2 block the scores are in the thousands. There the fp32 matrix product alone is off by enough to change which token the softmax picks, so q and k are split into their leading 8 bits and the rest.

### Attention backward on rings

`ops.attention_ring` keeps the keys on rings of cores and moves packets of query rows around them. `attention_backward` always runs this way. For the token counts of our training images at 1024x1024 it takes 47.72 ms (3,936 tokens) and 54.57 ms (4,192 tokens) per call with Krea 2, and 26.66 ms (4,141 tokens) with MOSS-Image (2026-12-27).

`attention_ring.ordinary` replaces the stock backward of ordinary layers. With 24 heads and 4,141 tokens it takes 5.40 ms instead of 6.21 ms in HiFi2, and 6.47 ms instead of 7.14 ms in HiFi3. We compared its errors in four MOSS-Image layers with the same 26 images in HiFi2 (range of the medians over the layers):

| Backward | dq | dk | dv |
|---|---:|---:|---:|
| Stock | 1.785% to 3.414% | 1.045% to 3.067% | 0.706% to 0.789% |
| On rings | 1.173% to 2.082% | 0.894% to 1.301% | 0.710% to 0.794% |

- dq and dk got better in all four layers for all 26 images. dv got worse for most images, by at most 0.07 percentage points.
- On random values the result is different: there dq has 11% to 14% more error than with the stock backward in HiFi2.
- Compared with the `attention_backward` without rings that versions up to 0.4.3 used by default, the rings save 51 to 52 ms per training step at 1024x1024 with Krea 2 and 84 to 89 ms with MOSS-Image (30 steps, measured in turns). At 512x512 they save 2 to 9 ms.

### Fidelity

The kernels follow the fidelity setting of the stock operations. Relative error against fp64 on random values with 1088 tokens, stock operations -> kernels:

| Kernel | Rank / factor | Fidelity | Output | dX | dA or dW1 | dB or dW2 |
|---|---|---|---:|---:|---:|---:|
| LoRA | rank 16 | HiFi2 | 0.507% -> 0.507% | 0.481% -> 0.481% | 1.02% -> 1.02% | 0.815% -> 0.815% |
| LoRA | rank 32 | HiFi2 | 0.539% -> 0.539% | 0.507% -> 0.507% | 1.01% -> 1.01% | 0.810% -> 0.810% |
| LoRA | rank 64 | HiFi2 | 0.592% -> 0.592% | 0.555% -> 0.555% | 1.02% -> 1.02% | 0.812% -> 0.812% |
| LoRA | rank 16 | HiFi4 | 0.237% -> 0.237% | 0.243% -> 0.243% | 0.117% -> 0.117% | 0.152% -> 0.152% |
| LoRA | rank 32 | HiFi4 | 0.238% -> 0.238% | 0.244% -> 0.244% | 0.117% -> 0.117% | 0.153% -> 0.153% |
| LoRA | rank 64 | HiFi4 | 0.239% -> 0.239% | 0.246% -> 0.246% | 0.117% -> 0.117% | 0.152% -> 0.152% |
| LoKr, w2 768 x 768 | factor 8 | HiFi2 | 1.10% -> 1.10% | 1.30% -> 1.30% | 1.26% -> 1.26% | 1.22% -> 1.22% |
| LoKr, w2 384 x 1024 | factor 16 | HiFi2 | 1.04% -> 1.04% | 1.24% -> 1.24% | 1.36% -> 1.36% | 1.17% -> 1.17% |
| LoKr, w2 768 x 768 | factor 8 | HiFi4 | 0.282% -> 0.255% | 0.254% -> 0.228% | 0.193% -> 0.194% | 0.124% -> 0.087% |
| LoKr, w2 384 x 1024 | factor 16 | HiFi4 | 0.279% -> 0.252% | 0.251% -> 0.226% | 0.217% -> 0.218% | 0.117% -> 0.082% |

Step times with everything in the given fidelity, medians of steps 5 to 15, one run each, without the attention rings, 2026-12-27:

| Model | Method | Rank / factor | Resolution | HiFi2 | HiFi4 | Change |
|---|---|---|---|---:|---:|---:|
| Krea 2 | LoKr | factor 8 | 512x512 | 1.223 s | 1.566 s | +28% |
| Krea 2 | LoKr | factor 8 | 1024x1024 | 4.349 s | 6.116 s | +41% |
| MOSS-Image | LoRA | rank 32 | 512x512 | 0.427 s | 0.494 s | +16% |
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 1.652 s | 2.189 s | +33% |

- `KTT_FIDELITY` also changes the stock operations of the model, such as its base layers and its attention. So this is not the cost of the kernels alone.
- The first run in a new fidelity takes longer, because the LoKr sizes are checked again. For Krea 2 with factor 8 this took 35 s at 512x512 and 153 s at 1024x1024, once.
- We have not trained to the end in HiFi4, so we do not know whether it improves the trained images.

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

## LoKr sizes of other widths

LoKr sizes used by models of width 3072, 3840, 4096, 4608 and 6144 were tested again on random values with the kernels of 0.4.0, with factor 4, 8 and 16 at 1088 and 4160 tokens and four of them also at 4096 (110 cases). All pass [the rules](architecture.md#check-of-lokr-sizes). Forward plus backward of one adapter layer takes 38% to 92% less time than with the stock operations. During this test the process ended once with a segmentation fault, right after a stock operation had reported that it does not fit in L1. The card kept working, and the same size passed three times afterwards. The likely cause is the work queue of Kohaku-TT 0.1.0: after an operation fails, work that is already queued can still run without the missing result. This needs a program that catches such an error and goes on, as the check of a new LoKr size does.

Up to version 0.4.0 `lokr_fused` refused every R that is more than 12 tiles and not a multiple of 12 tiles. That affects 22 of the sizes above, all of width 3840, 4096 or 4608 with factor 4 or 8. Version 0.4.1 accepts them. The whole LoKr backward (dX, dW1 and dW2) then takes 12% to 70% less time than with separate programs for 21 of them, and 6% more for one (w1 8x8, w2 576x1536, 1088 tokens). dX is bit-identical and the error of dW2 against fp64 is the same. Since version 0.4.3 the stored choices use `lokr_fused` for those 21 sizes. Forward plus backward of one adapter layer then takes 10% to 36% less time at 1088 tokens and 29% to 59% less at 4160 tokens than with the choices stored before.

## Versions behind the training tables

The step times in the README and on the model pages come from several versions.

- **Stock operations** were measured on 2026-12-26 and **With the kernels** on 2026-12-27 with version 0.4.0, including the [attention backward on rings](#attention-backward-on-rings). Nothing that the stock operations use changed in between.
- **Real training**: MOSS-Image LoRA and Krea 2 LoKr factor 8 are from version 0.4.0, the others from version 0.6.0 (2026-12-31). We trained the four settings of version 0.4.0 again with version 0.6.0, and over the same steps the step time changed by less than 1%.
- The [multicasts](architecture.md#multicasts) were fixed after the measurements with one image. We measured six of the settings again, and their step times changed by less than 1%.
- Versions 0.4.1 and 0.4.2 keep the layouts that these trainings use, so we did not measure the steps again. Version 0.4.3 changes one of them: a step of Krea 2 with LoKr factor 8 at 1024 takes about 15 ms less than in the table (44 steps with one image, old and new in turns).
- Version 0.5.0 was compared with 0.4.3 in 20 steps at 1024x1024, both with the rings. MOSS-Image LoRA and Krea 2 LoKr factor 8 gave bit-identical losses and weights. In Krea 2 LoRA the losses differ by up to 0.2%, because one sum is now rounded once instead of twice. We did not measure the step times of the table again. That version also replaced the Python kernels `retile`, `addcast`, `rotate`, `situ` and `norm_rotate` with C++, which gives the same bits.
- Version 0.6.0 gives bit-identical losses to 0.5.0 in the first 20 steps of three trainings at 1024x1024 (MOSS-Image LoRA, Krea 2 LoRA and LoKr factor 8). At 512x512 every loss equals that of 0.4.0: Krea 2 LoKr factor 8 over 1,250 steps and MOSS-Image LoRA over 2,500 steps.
- Version 0.6.1 gives bit-identical losses and weights to 0.6.0 in the first 14 steps of the same three trainings at 1024x1024. The programs that training runs are the same, so we did not measure the step times of the table again.
- Version 0.6.2 gives bit-identical losses and weights to 0.6.1 in the first 20 steps of the same three trainings. The step times differed by less than 1%, which is within the scatter, so we did not measure the table again.

## Clock and power

Averages over 500-step trainings with the kernels of version 0.3.0, without the pauses and the first 90 seconds. Not measured again for 0.4.0.

| Model | Method | Rank / factor | Resolution | Board power | Clock |
|---|---|---|---|---:|---:|
| Krea 2 | LoRA | rank 32 | 1024x1024 | 285 W | 1,140 MHz |
| Krea 2 | LoRA | rank 32 | 512x512 | 288 W | 1,275 MHz |
| Krea 2 | LoKr | factor 8 | 1024x1024 | 286 W | 1,181 MHz |
| Krea 2 | LoKr | factor 8 | 512x512 | 290 W | 1,336 MHz |
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 292 W | 1,226 MHz |
| MOSS-Image | LoKr | factor 8 | 1024x1024 | 292 W | 1,269 MHz |
| MOSS-Image | LoKr | factor 16 | 1024x1024 | 292 W | 1,270 MHz |

The full clock is 1,350 MHz. With the stock operations the Krea 2 steps ran at 1,326 to 1,349 MHz.

The board power is nearly the same in all rows, just below the average limit of 300 W that the card reports, while the clock differs. So we think the firmware lowers the clock to stay under this limit. It does not say why it lowers the clock, so this is not confirmed.

A warmer chip gets a lower clock for the same work. The MOSS-Image LoRA step at 1024x1024 took 1.55 s at 60 to 64 °C (1,281 MHz) and 1.63 s at 76 to 80 °C (1,208 MHz), medians of a few steps. With a pause of 10 s after every step it stayed at 1.50 s (1,336 MHz). So the step times depend on the cooling.

Our fan runs at a quiet setting (55% to 70%, about 3,400 rpm), and the training pauses when the card reaches 84 °C and goes on at 82 °C. These pauses are not part of the step times.

Raw samples: [data/kernels.json](data/kernels.json)
