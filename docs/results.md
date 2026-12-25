# Results

English | [한국어](results.ko.md)

Training results per model:

- [Krea 2](models/krea2.md)

This page has the times of the kernels themselves, which depend on the layer sizes and not on the model. As of 2026-12-25, one p150a, 110 cores, `kohakutt` 0.1.0.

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

## LoKr sizes of other widths

LoKr sizes used by models of width 3072, 3840, 4096, 4608 and 6144 were tested on random values with factor 4, 8 and 16 at 1088 and 4160 tokens (108 cases). All pass the rules in the README. Forward plus backward of one adapter layer takes 37% to 91% less time than with the stock operations.

Raw samples: [data/kernels.json](data/kernels.json)
