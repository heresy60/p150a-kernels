# Results

English | [한국어](results.ko.md)

Training results per model:

- [Krea 2](models/krea2.md)
- [MOSS-Image](models/moss.md)

This page has the times of the kernels themselves, which depend on the layer sizes and not on the model. One p150a, 110 cores, `kohakutt` 0.1.0. `LoKrTile` (without `base=`), `gated_add`, `situ` and `norm_rotate` were measured on 2026-12-26, the rest on 2026-12-25.

## Kernels on their own

4160 tokens, ms per call.

| Kernel | Operation | Before | After | Change |
|---|---|---:|---:|---:|
| `tile_map_gemm` | x @ W, head merge + 6144 -> 6144 | 1.628 | 1.398 | -14.1% |
| `sum_gemm` | base + LoRA up, 6144 -> 6144 | 2.237 | 1.725 | -22.9% |
| `multi_gemm` | two outputs, 6144 -> 1536 + 1536 | 1.119 | 0.775 | -30.8% |
| `lora_up_bwd` | LoRA up backward (dH, dB), N 6144 | 1.330 | 0.300 | -77.4% |
| `lora_up_bwd` | LoRA up backward (dH, dB), N 16384 | 3.482 | 0.488 | -86.0% |
| `Down` | LoRA down forward + backward, 6144 -> 32 | 1.870 | 0.700 | -62.6% |
| `Down` | LoRA down forward + backward, 16384 -> 32 | 5.010 | 2.060 | -58.9% |
| `LoKrTile`, `mcast=True` | LoKr forward + backward, 6144 -> 6144 | 10.960 | 2.533 | -76.9% |
| `LoKrTile`, `mcast=True` | LoKr forward + backward, 6144 -> 1536 | 6.800 | 1.068 | -84.3% |
| `LoKrTile` | LoKr forward + backward, 6144 -> 16384 | 14.546 | 5.446 | -62.6% |
| `LoKrTile` | LoKr forward + backward, 16384 -> 6144 | 14.211 | 5.004 | -64.8% |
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
| `attention_backward` | accurate backward, 24 heads x 128, 24 k/v heads | 137.900 | 71.200 | -48.4% |
| `attention_backward` | accurate backward, 48 heads x 128, 12 k/v heads | 239.300 | 134.800 | -43.7% |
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

Worst relative error against fp64 on inputs from real training steps of the blocks that use it. "Before" (left) is the same formula built from stock operations in fp32.

| Model | Method | Rank / factor | Resolution | Images | dq | dk | dv |
|---|---|---|---|---:|---:|---:|---:|
| Krea 2 | LoKr | factor 8 | 512x512 | 26 | 1.01% -> 0.26% | 30.3% -> 0.59% | 22.1% -> 0.31% |
| Krea 2 | LoRA | rank 32 | 512x512 | 26 | 0.72% -> 0.25% | 7.8% -> 0.37% | 7.8% -> 0.54% |
| Krea 2 | LoKr | factor 8 | 1024x1024 | 1 (6 steps) | 0.66% -> 0.26% | 23.1% -> 0.53% | 10.8% -> 0.17% |
| MOSS-Image | LoRA | rank 32 | 512x512 | 20 | 0.42% -> 0.25% | 1.03% -> 0.43% | 0.38% -> 0.14% |

In the Krea 2 block the scores are in the thousands. There the fp32 matrix product alone is off by enough to change which token the softmax picks, so q and k are split into their leading 8 bits and the rest. On the first MOSS-Image input we tried, dq was slightly worse (0.175% -> 0.189%). On the 20 training images in the table all 60 values got better, so the MOSS-Image results now use this function. For MOSS-Image we have not measured it at 1024x1024.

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

LoKr sizes used by models of width 3072, 3840, 4096, 4608 and 6144 were tested on random values with factor 4, 8 and 16 at 1088 and 4160 tokens (108 cases). All pass the rules in the README. Forward plus backward of one adapter layer takes 37% to 91% less time than with the stock operations.

## Clock and power

Averages over the 500-step trainings with the kernels, without the pauses and the first 90 seconds.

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
