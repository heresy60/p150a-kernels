# 순전파와 역전파

[English](forward-backward.md) | 한국어

커널은 값만 계산합니다. 기울기가 무엇의 것인지는 모릅니다. 파이썬에서는 `python/p150a_kernels/autograd/`가 기울기를 이어 줍니다. C++로 학습하면 부르는 쪽이 직접 이어야 하고, 아래 표가 그 방법입니다. 어떤 호출이 기울기를 주는지, 순전파에서 무엇을 남겨야 하는지, 어떤 크기가 되는지를 적었습니다.

이름은 `cpp/include/p150a/run.hpp`의 함수입니다. 인자는 `requests.hpp`에 하나씩 설명되어 있습니다.

- `d`는 출력의 기울기입니다. 표에 따로 적지 않으면 출력과 모양, 형식이 같습니다.
- `T`는 32의 배수인 행의 수입니다. `[.., T, K]`는 앞에 다른 차원이 더 있어도 된다는 뜻입니다.
- `{W, true}`는 뒤집혀 저장된 `Matrix`입니다. PyTorch의 선형층 가중치 `[N, K]`가 이렇습니다.
- 학습하는 가중치도 남길 텐서에 넣었습니다.
- 표에는 정밀도(fidelity)를 적지 않았습니다. 행렬 곱, LoRA, LoKr 커널은 모두 정밀도를 받아야 하고, 없으면 거절합니다. 비트를 맞추려는 연산의 정밀도를 넘기면 됩니다. 예를 들면 HiFi2입니다.

## 행렬 곱과 어댑터

| 순전파 | 역전파 | 남길 것 |
|---|---|---|
| **선형층, W 고정.** `y = x W^T`, x `[.., M, K]`, W `[N, K]`: `tile_map_gemm({x}, {W, true})`가 `[.., M, N]`을 줍니다 | dx `[.., M, K]` = `tile_map_gemm({d}, {W})` | W |
| **LoRA 내려가기.** `h = x A^T`, A fp32 `[R, K]`: `out`을 fp32로 한 `tile_map_gemm({x}, {A, true})`가 `[.., M, R]`을 줍니다 | dx 가운데 어댑터의 몫 = `tile_map_gemm({dh}, {A})`. dA `[R, K]` = `token_gram(dh, x, R, K)` | x, A |
| **LoRA 올라가기와 본체 곱.** `y = x W^T + h B^T`, B fp32 `[N, R]`: `out`을 bf16으로 한 `sum_gemm({{x, {W, true}, bf16}, {h, {B, true}, fp32}})` | `lora_up_bwd(d, h, {B, true})`가 dh `[.., T, R]`과 dB `[N, R]`을 fp32로 줍니다. dx 전체를 한 번에: `sum_gemm({{d, {W}}, {dh, {A}, bf16}})` | h, A, B, W |
| **LoKr, S ≥ R.** `save_z`를 켠 `mm_mix(x, w, w1, Q, sizes)`가 y `[.., T, P * R]`과 Z `[T/32, Q * 32, R]`을 줍니다. 본체의 출력은 `addend`로 넘길 수 있습니다 | dx와 dw2: `lokr_fused(d, x, w1, w)`. dw1: `diagonals(slice_gram(d, Z, P, Q, R), 배율)`, 아래 규칙 참고 | x, w1, w2, Z |
| **LoKr, S < R.** Z `[T/32, P * 32, S]` = `mix(x, w1)`(조각은 `flat`), 그다음 y = `mm_mix(Z, w, 없음, P, sizes)` | dx와 V `[T/32, P * 32, S]`: `flip`과 `save_z`를 켠 `mm_mix(d, w', w1, P, x의 모양)`. dw1: `diagonals(slice_gram(V, x, P, Q, S), 배율)`. dw2 `[R, S]`: `token_gram(d, Z, R, S)` | x, w1, w2, Z |

LoKr은 `y = x kron(w1, w2)^T`이고 x는 `[.., T, Q * S]`, w1은 fp32 `[P, Q]`, w2는 fp32 `[R, S]`입니다. `w`는 w2를 뒤집은 것입니다. w2가 `[R, S]`로 저장되어 있으면 `{w2, true}`입니다. `w'`는 반대 방향인 `{w2}`입니다.

| 커널 | 순전파가 되는 크기 | 역전파가 되는 크기 |
|---|---|---|
| 선형층 | K가 32의 배수 | N이 32의 배수. 역전파의 곱에서는 N이 K가 되기 때문입니다 |
| LoRA 내려가기 | K가 32의 배수 | R, K, 행의 수가 32의 배수 |
| LoRA 올라가기 | K와 R이 32의 배수. 한 합에 들어가는 가중치는 모두 같은 방향으로 저장되어 있어야 합니다 | N과 행의 수가 32의 배수, R은 1에서 256까지. 더 큰 랭크는 32의 배수일 때 `lora_up_bwd_separate`로 계산합니다. 프로그램 두 개로 돌고, dB는 늘 `[R, N]`으로 나옵니다 |
| LoKr | S, R, 행의 수가 32의 배수, P와 Q는 16까지 | 같음 |

순전파는 되지만 역전파는 안 되는 크기가 있습니다. `[64, 64] x [64, 33]`이 그렇습니다. 역전파에서 33이 K가 됩니다.

L1에 들어가는 배치도 있어야 합니다. `plan()`이 카드 없이 알려 줍니다.

## 어텐션

순전파는 프레임워크의 것을 씁니다. 두 커널 모두 dq, dk, dv를 줍니다.

| 역전파 | 받는 것 | 남길 것 |
|---|---|---|
| `ordinary_attention_bwd`: 한 바퀴, bf16 | g, q, k, v와 순전파의 출력을 bf16으로, `lse`를 fp32로, 순전파의 정밀도, 배율, 가림 | q, k, v, 출력, `lse` |
| `precise_attention_bwd`: 두 바퀴, fp32, 항상 HiFi4 | g, q, k, v를 fp32로, 배율, 가림 | q, k, v |

- 모양: q와 g는 `[H, L, D]`, k와 v는 `[KV, L, D]`입니다. H는 KV의 배수, D는 32의 배수, L은 65 이상입니다. L은 32의 배수가 아니어도 됩니다.
- 한 토큰의 헤드를 나란히 붙여 둔 배치(`joined`, 한 바퀴만)는 `[N, H, D]`가 아니라 `[1, N, H * D]`로 넘깁니다. N은 토큰 수를 32의 배수로 올린 것이고, k의 헤드 수는 q와 같아야 합니다.
- 가림은 bool이 아닙니다. bf16 `[1, L]`이고, 볼 수 있는 키는 0, 볼 수 없는 키는 -1e30입니다. 모든 질의가 같은 키를 봅니다. 질의마다 다른 가림(causal)은 안 됩니다.
- `lse[h, i]`는 `exp(scale * q_i k_j)`를 j에 대해 더한 값의 로그이고, 가려진 키는 뺍니다. `lse`와 출력은 같은 정밀도로 돌린 같은 순전파에서 나와야 합니다. 이것은 아무도 검사해 줄 수 없습니다.
- 프레임워크의 어텐션이 `lse`를 주지 않으면 두 바퀴 커널을 씁니다. 점수를 fp32와 HiFi4로 다시 계산하므로, bf16 순전파의 기울기와 비트까지 같지는 않습니다.
- 가림이 모든 키를 가리면 두 커널 모두 기울기로 0을 줍니다. 순전파의 `lse`나 출력이 NaN이어도 그렇습니다.

## 나머지 층

표에 따로 적지 않으면 모든 텐서가 bf16입니다. 벡터는 `(1, .., 1, C)`입니다.

| 순전파 | 역전파 | 남길 것 |
|---|---|---|
| `silu(x)`: 프레임워크 | `elementwise(silu_bwd, {d, x})` | x |
| `silu(u) v`: `elementwise(swiglu, {u, v})` | `elementwise(swiglu_bwd, {d, u, v})`가 du, dv를 줍니다 | u, v |
| `y sigmoid(z)`: `elementwise(gate, {y, z})` | `elementwise(gate_bwd, {d, y, z})`가 dy, dz를 줍니다 | y, z |
| `h + a z`, a는 벡터: `elementwise(gated_add, {h, z}, {a})` | dh = d. `scale_bwd(d, z, a, false)`가 dz와 da를 줍니다 | z, a |
| `a n + b`, a와 b는 벡터: `elementwise(modulate, {n}, {a, b})` | `scale_bwd(d, n, a, true)`가 dn, da, db를 줍니다. db는 a의 모양으로 나옵니다 | n, a, b의 모양 |
| SiTU, `[.., M, 2C]`에서 `[.., M, C]`: `situ(x, up, gate)` | `situ_bwd(d, x, up, gate)` | x |
| 질의나 키의 RMS 정규화와 회전 임베딩: `norm_rotate(x, weight, cos, sin, eps)` | `norm_rotate_bwd(d, x, weight, cos, sin, eps)`. 가중치의 기울기는 없습니다. 고정된 가중치만 됩니다 | x, 가중치, 표 |
| 회전 임베딩: `rotate(x, cos, sin, sizes)` | `rotate(d, cos, sin', x의 모양)`. sin'는 sin의 128열을 반씩 바꾼 것입니다 | 표 |
| 타일을 다른 모양으로: `retile(x, sizes, format)` | `retile(d, x의 모양, x의 형식)` | 없음 |
| `y + e`, e는 fp32: `add_cast(y, e)` | dy = d. de는 d를 fp32로 바꾼 것: `retile(d, e의 모양, fp32)` | 없음 |

| 커널 | 되는 크기 |
|---|---|
| `silu_bwd`, `swiglu`, `gate`와 그 역전파 | 두 차원 이상이면 모두 |
| `gated_add` | 두 차원 이상이면 모두 |
| `modulate` | 행이 32의 배수 |
| `scale_bwd` | 행렬 하나, `[1, .., T, C]`. 그래서 `[2, 256, 2048]`은 `modulate`는 되고 그 역전파는 안 됩니다 |
| `situ` | 2C가 64의 배수 |
| `norm_rotate` | 시퀀스 하나, `[1, .., T, 헤드 수 * 128]`. 가중치는 `[128]` bf16이나 fp32, 표는 fp32 `[T, 64]`이고 cos의 앞 절반과 sin의 뒤 절반입니다 |
| `rotate` | 헤드는 128개 값. 표는 fp32 `[행, 128]`이고, x의 값 128개마다 한 행입니다 |
| `retile`, `add_cast` | 마지막 두 차원이 32의 배수 |

## 규칙

- **LoKr의 dw1.** `slice_gram`은 `[P * 32, Q * 32]`를 줍니다. dw1`[p, q]`는 타일 (p, q)의 대각선을 더한 값이고, `diagonals`가 이것을 계산합니다. PyTorch에서는 기본 행렬곱이 대각선을 더하므로 끝자리가 다릅니다.
- **어댑터의 배율**(alpha / 랭크). 가중치 하나(B나 w1)에 곱한 뒤 커널에 넘기고, 다른 곳에서는 곱하지 않습니다. 그러면 커널이 준 기울기는 곱한 뒤의 가중치에 대한 것입니다. 원래 가중치의 기울기를 얻으려면 그 기울기에 배율을 한 번 더 곱합니다. w1은 `diagonals`에 배율을 주면 되고, B는 `ttnn::multiply(dB, 배율)`입니다. dh, dA, dw2, dx에는 배율이 이미 들어 있습니다. PyTorch는 이것을 알아서 하지만 C++는 하지 않습니다. 배율은 원래 랭크로 계산합니다. 랭크 17을 32로 채워도 alpha / 17입니다.
- **32의 배수가 아닌 랭크.** A와 B를 다음 배수까지 0으로 채우고 기울기를 다시 자릅니다. 0은 직접 써야 합니다. 타일의 가려진 부분에는 무엇이든 들어 있을 수 있습니다. `lora_up_bwd`는 256까지의 랭크를 채우지 않고도 받습니다.
- **방향.** dB, `lokr_fused`의 dw2는 가중치를 넘긴 방향으로 나옵니다. `token_gram(a, b)`는 `a^T b`를 줍니다. 방향이 다르면 더하는 순서가 달라서 HiFi2에서는 끝자리가 달라집니다. `sum_gemm`이나 `multi_gemm` 하나에 들어가는 가중치는 모두 같은 방향으로 저장되어 있어야 합니다. PyTorch의 저장 방식이면 LoRA의 순전파는 모두 뒤집힌 것이고 역전파는 모두 그대로입니다.
- **반올림.** 기본 연산과 비트까지 같으려면 반올림하는 자리도 같아야 합니다. LoRA의 본체 곱은 어댑터를 더하기 전에 bf16으로 줄입니다(`Summand`의 `round`). `norm_rotate`는 정규화와 회전 사이에서 줄입니다. 반올림하기 전에 몇 타일을 더하는지(`kb`)도 값에 영향을 줍니다.
- **block.** `elementwise`와 `lora_up_bwd`의 요청에는 `block`이 있습니다. 코어가 한 번에 다루는 타일 수이고(`lora_up_bwd`에서는 타일 행 수), 0이면 자동입니다. `elementwise`는 어떤 block에서도 비트가 같습니다. `lora_up_bwd`는 block에 따라 dB의 끝자리가 달라지고, B가 `[N, R]`로 저장되어 있으면(`{B, true}`) 4까지만 받습니다.
- **더해지는 기울기.** 여러 층이 같은 x를 읽으면 프레임워크와 같은 순서로 더합니다. 순서가 다르면 끝자리가 달라집니다.

`tests/cpp/layers.cpp`가 LoRA와 LoKr 층 전체를 이 방법으로 순전파와 역전파까지 계산하고, 모든 값을 정확한 답과 비교합니다.
