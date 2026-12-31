# p150a-kernels

[English](README.md) | 한국어

Tenstorrent **p150a**(Blackhole)에서 LoRA와 LoKr 학습을 빠르게 하는 커널 모음입니다. Kohaku-TT(PyTorch 백엔드) 위에서 돌고, 트랜스포머 학습에서 반복되는 계산을 카드 프로그램 하나로 묶어 형식 변환과 메모리 왕복을 줄입니다.

- **정밀도를 낮추지 않습니다.** 대부분의 커널은 기본 연산과 결과가 비트까지 같습니다. 같지 않은 것은 아래 표에 적었습니다.
- **기본은 꺼져 있습니다.** 부르는 곳에서만 쓰입니다.
- 호스트 코드와 카드 커널은 C++로 새로 작성했습니다. 모델 코드는 들어 있지 않습니다.

**0.3.2까지의 버전을 쓰고 있다면 업데이트하세요.** LoKr 학습 중에 드물게 카드가 멈출 수 있습니다. [한계](#한계)에 적었습니다.

구조: [docs/architecture.ko.md](docs/architecture.ko.md). 어떤 호출이 어떤 기울기를 주는지: [docs/forward-backward.ko.md](docs/forward-backward.ko.md)

## 학습 1스텝

p150a 1장, 110코어, 배치 1에서 잰 학습 한 스텝의 중앙값입니다. 모델마다 설정이 다르므로 같은 표 안에서만 비교하세요.

- **기본 연산**과 **커널 적용**: 사진 한 장으로 쟀습니다. 기본 연산은 2026-12-26에, 커널은 2026-12-27에 버전 0.4.0으로 쟀습니다. 그사이 기본 연산이 쓰는 것은 바뀌지 않았습니다.
- **커널 적용**에는 [고리 방식의 어텐션 역전파](docs/results.ko.md#고리-방식의-어텐션-역전파)가 들어 있습니다.
- **실제 학습**: 커널을 켜고 실제로 학습한 중앙값입니다. 학습 사진과 설명글을 모두 쓰고, 스텝마다 기울기에 `inf`가 있는지 검사합니다. "-"는 메모리에 들어가지 않았다는 뜻입니다. Krea 2 LoKr factor 4는 네 번째 스텝에서 메모리가 모자랐습니다. MOSS-Image LoRA와 Krea 2 LoKr factor 8은 버전 0.4.0의 값이고 나머지는 버전 0.6.0의 값입니다(2026-12-31). 0.4.0의 네 설정은 0.6.0으로도 다시 학습했고, 같은 스텝끼리 비교한 스텝 시간의 차이는 1% 안입니다.
- 이 값을 잰 뒤에 멀티캐스트를 고쳤습니다([한계](#한계)). 설정 여섯 가지를 다시 쟀고 스텝 시간 차이는 1% 안입니다.
- 버전 0.4.1과 0.4.2는 이 학습들이 쓰는 배치를 바꾸지 않습니다. 그래서 스텝 시간을 다시 재지 않았습니다. 버전 0.4.3은 그중 하나를 바꿉니다. Krea 2의 LoKr factor 8, 1024 한 스텝이 표보다 약 15 ms 짧습니다(사진 한 장, 44스텝, 옛것과 새것을 번갈아 잼).
- 버전 0.5.0은 1024x1024에서 20스텝을 돌려 0.4.3과 비교했습니다(둘 다 고리를 켬). MOSS-Image LoRA와 Krea 2 LoKr factor 8은 손실과 가중치가 비트까지 같습니다. Krea 2 LoRA는 손실이 최대 0.2% 다릅니다. 합 하나를 두 번 반올림하던 것을 한 번만 하기 때문입니다. 표의 스텝 시간은 다시 재지 않았습니다.
- 버전 0.6.0은 1024x1024 학습 세 가지(MOSS-Image LoRA, Krea 2 LoRA와 LoKr factor 8)의 첫 20스텝에서 0.5.0과 손실이 비트까지 같습니다. 512x512에서는 모든 스텝의 손실이 0.4.0과 같습니다. Krea 2 LoKr factor 8은 1,250스텝, MOSS-Image LoRA는 2,500스텝입니다.
- 카드를 식히려고 쉰 시간은 넣지 않았습니다. 커널을 켜면 카드가 클럭을 낮춥니다: [클럭과 전력](docs/results.ko.md#클럭과-전력).

**측정 환경**

| 항목 | 값 |
|---|---|
| 카드 | p150a 1장, 110코어(11 x 10), 배치 1 |
| 카드 펌웨어 / 드라이버 | 19.15.0 / tt-kmd 2.11.0 |
| 클럭과 전력 | 따로 바꾸지 않음. 최고 클럭 1,350 MHz, 평균 보드 전력 제한 300 W |
| 팬 | **소음 때문에 일부러 낮게 제한**, 55\~70%(약 3,400 RPM) |
| 컴퓨터 | AMD Ryzen 7 9700X, RAM 32 GB, Ubuntu 24.04 |
| 소프트웨어 | `kohakutt` 0.1.0(TT-Metal v0.81.1), PyTorch 2.15.0, Python 3.13 |

칩이 뜨거우면 클럭이 내려가므로, 냉각이 더 좋으면 같은 학습이 더 빠를 수 있습니다. 버전 0.3.0에서 MOSS-Image LoRA rank 32 1024x1024는 60\~64도에서 1.55초, 76\~80도에서 1.63초였습니다.

### Krea 2

| 모델 | 방식 | rank/factor | 해상도 | 기본 연산 | 커널 적용 | 배속 | 실제 학습 |
|---|---|---|---|---:|---:|---:|---:|
| Krea 2 | LoRA | rank 32 | 1024x1024 | 4.893초 | 3.479초 | 1.41x | 3.443초(200스텝) |
| Krea 2 | LoRA | rank 32 | 512x512 | 1.324초 | 0.998초 | 1.33x | 1.015초(500스텝) |
| Krea 2 | LoKr | factor 8 | 1024x1024 | 7.309초 | 4.350초 | 1.68x | 4.298초(500스텝) |
| Krea 2 | LoKr | factor 8 | 512x512 | 2.043초 | 1.202초 | 1.70x | 1.219초(1,750스텝) |
| Krea 2 | LoKr | factor 16 | 1024x1024 | 9.478초 | 4.514초 | 2.10x | 4.447초(200스텝) |
| Krea 2 | LoKr | factor 16 | 512x512 | 2.651초 | 1.280초 | 2.07x | 1.293초(500스텝) |
| Krea 2 | LoKr | factor 4 | 512x512 | 2.307초 | 1.613초 \* | 1.43x | - |

\* 2026-12-31에 버전 0.6.0으로 쟀습니다.

다른 LoRA rank, 메모리, 정확도, 어텐션 일부를 HiFi4로 돌리는 까닭: [docs/models/krea2.ko.md](docs/models/krea2.ko.md)

### MOSS-Image

| 모델 | 방식 | rank/factor | 해상도 | 기본 연산 | 커널 적용 | 배속 | 실제 학습 |
|---|---|---|---|---:|---:|---:|---:|
| MOSS-Image | LoRA | rank 32 | 1024x1024 | 6.247초 | 1.537초 | 4.07x | 1.572초(500스텝) |
| MOSS-Image | LoRA | rank 32 | 512x512 | 1.630초 | 0.361초 | 4.52x | 0.386초(2,500스텝) |
| MOSS-Image | LoKr | factor 8 | 1024x1024 | 9.035초 | 1.942초 | 4.65x | 1.964초(200스텝) |
| MOSS-Image | LoKr | factor 8 | 512x512 | 2.930초 | 0.463초 | 6.32x | 0.478초(2,500스텝) |
| MOSS-Image | LoKr | factor 16 | 1024x1024 | 11.528초 | 1.854초 | 6.22x | 1.882초(200스텝) |
| MOSS-Image | LoKr | factor 16 | 512x512 | 3.950초 | 0.446초 | 8.85x | 0.458초(500스텝) |

모델 쪽에서 재계산을 줄인 것까지 들어 있습니다. 무엇이 얼마를 줄였는지, 다른 LoRA rank, 메모리, 정확도: [docs/models/moss.ko.md](docs/models/moss.ko.md)

## 커널

커널별 시간: [docs/results.ko.md](docs/results.ko.md)

| | 함수 | 하는 일 | 기본 연산과 비교 |
|---|---|---|---|
| **행렬곱** | `tile_map_gemm(xs, w)` | 입력 이어붙이기, head 합치기, 타일 순열을 복사 없이 행렬곱 안에서. 입력, 가중치, 출력의 형식을 따로 고를 수 있음 | bf16 입력은 비트 같음. fp32 입력은 K 블록이 같을 때만 같음(`mode="auto"`가 확인) |
|  | `sum_gemm([(x, w), ...])` | 여러 행렬곱의 합을 한 프로그램에서(본체 + LoRA) | bf16 곱 두 개는 비트 같음. fp32 곱이 있거나 세 개 이상이면 단계마다가 아니라 마지막에 한 번만 반올림 |
|  | `multi_gemm(x, [w, ...])` | 입력이 같은 행렬곱 여러 개를 한 번에 | K 블록이 같은 묶음만 비트 같음 |
| **LoRA** | `lora.lora_up_bwd(g, h, b)` | LoRA 상향 투영의 dH와 dB를 한 번에 | 끝자리 차이 |
|  | `lora.lora_up_bwd_separate(g, h, b)` | 같은 계산을 프로그램 둘로. 하나에 들어가지 않는 rank와 폭에 씀 | dH는 K 블록이 같으면 비트 같음. dB는 늘 HiFi4로 계산 |
|  | `autograd.lora.Down` | LoRA 하향 투영과 그 미분을 bf16 입력에서 바로(fp32 사본 없음) | 비트 같음 |
| **LoKr** | `autograd.lokr.LoKrTile` | LoKr의 순전파와 역전파. 쌓기, 풀기, 형식 변환이 없음 | 출력과 dX는 HiFi2에서 비트 같음, dW1과 dW2는 끝자리 차이 |
|  | `LoKrTile` + `mcast=True` | dX와 dW2를 한 프로그램에서. 중간값을 DRAM에 쓰지 않음 | dX가 이 옵션이 없을 때와 비트 같음 |
|  | `LoKrTile` + `base=` | LoKr 출력에 본체 출력까지 더하기 | 비트 같음 |
| **원소별 계산** | `ops.elementwise.silu_bwd(g, x)` | SiLU 역전파를 한 프로그램에서 | 비트 같음 |
|  | `gated_add(h, g, z)` | `h + g * z` | 비트 같음 |
|  | `gated_add(h, g, z, way=1)` | 같은 계산에서 합을 한 번만, 짝수 쪽으로 반올림. 기본 덧셈은 두 번, 0에서 먼 쪽으로 반올림해서 층이 많은 모델에서는 오차가 쌓임 | 비트는 다르다. CPU의 덧셈과 비트 같음 |
|  | `gate(y, z)`, `gate_bwd` | `y * sigmoid(z)`와 그 미분 | 비트 같음 |
|  | `swiglu(u, v)`, `swiglu_bwd` | `silu(u) * v`와 그 미분 둘 | 비트 같음 |
|  | `modulate(n, a, b)` | `a * n + b` | 비트 같음 |
|  | `scale_bwd(d, z, a, shift)`, 또는 `gated_add`와 `modulate`에 `bwd=True` | `gated_add`와 `modulate`의 역전파를 한 프로그램에서: `d * a`, `d * z`의 토큰 합, `d`의 토큰 합 | 비트 같음 |
|  | `situ(x, up, gate)`, `situ_bwd` | SiTU, `(B tanh(g/B) sigmoid(g)) * (A tanh(h/A))`와 그 미분. h와 g는 x의 앞뒤 절반. 중간 계산은 fp32 | 비트 같음 |
| **어텐션** | `ops.attention.attention_backward(grad, q, k, v, keys=)` | 질의가 거의 한 토큰만 보는 층을 위한 fp32 역전파(dq, dk, dv). 이런 층에서는 보통의 묶음 역전파가 너무 부정확하다. 코어 고리에서 프로그램 하나로, 늘 HiFi4로 계산. 65토큰부터 | 비트는 다르다. 1024x1024의 실제 입력 26개에서 최악 오차가 33%에서 0.8%로 줄었다 |
|  | `ops.attention_ring.ordinary(grad, q, k, v, out, lse)` | 보통 어텐션 층의 역전파를 코어 고리에서. 순전파와 같은 정밀도로 돎 | 비트는 다르다. 실제 입력에서 dq와 dk의 오차는 기본 역전파보다 작았고 dv는 최대 0.07%p 컸다 |
|  | `ops.attention.split_heads`, `join_heads` | `[1, L, H*D]` <-> `[H, L, D]`를 타일째로. 토큰 수는 아무 값이나 | 비트 같음 |
|  | `ops.norm.norm_rotate(x, w, cos, sin)`, `norm_rotate_bwd` | q나 k의 머리(값 128개)마다 하는 RMSNorm과 로터리 위치 임베딩을 방향마다 한 프로그램으로 | 비트 같음. 머리 줄 수가 코어보다 적은 입력과 1e-34보다 작은 값은 제외 |
| **타일** | `retile.stack`, `retile.unstack` | 마지막 축의 조각을 쌓고 푸는 일과 bf16 <-> fp32 변환을 한 번에 | 비트 같음 |
|  | `addcast.add(y, d)` | bf16 + fp32 -> bf16을 한 번에. 어댑터 출력을 본체 출력에 더할 때 | 두 번 하던 반올림을 한 번만 해서 끝자리가 다를 수 있음 |
|  | `rotate.rotate(x, cos, sin, shape)` | 로터리 위치 임베딩(half-split). 여섯 번 실행하던 것을 한 프로그램으로 | 비트 같음 |
| **체크포인트** | `autograd.kept` | 순전파 출력을 남겨 체크포인트 재계산에서 행렬곱을 건너뜀. 메모리를 더 씀 | 비트 같음 |

LoKr 커널은 처음 보는 크기를 스스로 확인합니다. 어떤 크기(w1, w2, 토큰 수, 정밀도)를 처음 만나면 임의 값으로 기본 연산과 한 번 비교하고(1\~10초), 결과를 `~/.cache/p150a_kernels/`에 저장합니다. 백엔드, TT-Metal 버전, 칩, 커널 중 하나라도 달라지면 다시 확인합니다. y와 dX는 bf16으로 반올림하기 전 값까지 비트가 같아야 하고, dW1과 dW2의 fp64 대비 오차는 기본 연산보다 2%까지만 클 수 있습니다. 기본 연산의 블록이 L1에 들어가지 않거나, 비트가 다른 HiFi4에서는 오차로 판정합니다. `mcast=True`와 `base=`는 더 빠른 크기에서만 씁니다. 폭 3072, 3840, 4096, 4608, 6144인 모델의 factor 4, 8, 16 크기는 `configs/lokr/`에 이미 들어 있습니다. w1의 한 변이 16을 넘거나 w2의 한 변이 32의 배수가 아니거나 확인을 통과하지 못하면 `Unsupported`로 거절하니, 호출한 쪽이 기본 연산으로 돌려야 합니다. 토큰 수에 따라서는 기본 연산이 L1에 들어가지 않습니다. 한 번에 몇 토큰까지 되는지는 `autograd.lokr_sizes.stock_piece`가 알려 줍니다. `P150A_LOKR_SIZES=known`은 이 확인을 끕니다.

새 카드 코드 없이 기존 연산을 다르게 불러 빨라지는 것도 있습니다.

| 함수 | 하는 일 | 기본 연산과 비교 |
|---|---|---|
| `ops.rms_norm(x, w, eps)` | RMSNorm에 bf16을 바로 넣기(fp32로 옮기는 단계를 없앰) | 출력은 비트 같음, dX는 끝자리 차이 |
| `ops.permute(x, order)` | 마지막 축의 순열을 순열 행렬과의 곱으로 | 비트 같음(1e-36보다 작은 값 제외) |
| `autograd.lora.SumUpDown` | LoRA 층 하나. 본체 dX와 어댑터 dX를 한 번에 | 비트 같음 |
| `autograd.lokr.LoKrLinear` | LoKr 층 하나. 위와 같음 | 백만 개에 하나꼴로 끝자리 차이 |
| `lora_down(x, a, wide=True)` | 폭이 좁은 곱의 행을 모든 코어에 나누기 | 비트 같음 |
| `autograd.lora.whole_tiles(weight, dim)` | rank가 32의 배수가 아닐 때 A나 B를 0으로 채우고 기울기를 원래 rank로 자르기 | 파라미터와 저장 파일의 크기는 그대로 |
| `LoKrTile`의 `drop_z=True` | 체크포인트의 첫 순전파에서 버려질 중간값을 쓰지 않기 | 비트 같음 |
| `autograd.cut.DropHead` | 앞쪽 토큰을 떼는 자르기의 역전파 | 비트 같음 |

끝자리 차이가 있는 커널은 fp64 정답과 비교한 오차가 기본 연산과 같습니다(`addcast`는 조금 더 작음). `addcast` 말고는 합치는 순서만 다릅니다.

## 필요한 것
- p150a 1장, Linux, x86-64
- `kohakutt` 0.1.0(TT-Metal v0.81.1), PyTorch 2.15
- `g++`(C++20)

다른 버전은 확인하지 않았습니다. bfp8 가중치를 풀지 않고 읽는 기능은 검증한 `kohakutt` 빌드에서만 켜지고, 아니면 입력을 거부합니다.

## 빌드와 시험
```bash
export P150A_PYTHON=/path/to/venv/bin/python   # kohakutt가 설치된 파이썬
tools/fetch_headers.sh                         # 처음 한 번. TT-Metal 헤더를 받음
tools/build.sh
tests/run.sh cpu                               # 카드 없이, 몇 초
tests/run.sh card                              # 카드, 몇 분
```
설치 과정은 따로 없습니다. `PYTHONPATH=<저장소>/python`을 주고 불러옵니다.
```bash
export PYTHONPATH=$PWD/python
$P150A_PYTHON -m p150a_kernels doctor                 # 환경, 코어 격자, 라이브러리
$P150A_PYTHON -m p150a_kernels selftest --mode strict
$P150A_PYTHON -m p150a_kernels bench --compare reference,strict --repeats 3
```

## 쓰는 법
```python
import p150a_kernels as pk

y = pk.sum_gemm([(x, w), (h, b)])                 # x @ w + h @ b
h = pk.tile_map_gemm(x, a.t(), out_dtype=a.dtype) # bf16 x에서 바로 fp32 결과
```
모델에 붙이는 방법은 예제를 보세요.
- [examples/lora_linear.py](examples/lora_linear.py): LoRA 선형층. 기본 연산과 비트와 시간을 비교
- [examples/lokr_linear.py](examples/lokr_linear.py): LoKr 어댑터 항. CPU fp64와 비교

`tile_map_gemm`, `sum_gemm`, `multi_gemm`에는 `mode`가 있습니다.

| `mode` | 동작 |
|---|---|
| `reference` | 기본 연산으로 계산 |
| `strict` | 전용 커널만. 못 하면 예외 |
| `auto` | 모양마다 처음 한 번 기본 연산과 비트를 비교해 같을 때만 전용 커널 |

못 하는 입력은 카드에 넣기 전에 `Unsupported`로 거부합니다. 이때는 기본 연산을 쓰면 됩니다.

## 설정
- **LoRA rank.** 8, 16, 32, 64, 96, 128에서 시험했습니다. `UpAdd`, `SumUp`, `SumUpDown` 층은 B 쪽 역전파를 L1에 들어가면 프로그램 하나로, 안 들어가면 둘로, 그래도 안 되면 기본 연산으로 계산합니다. 묶은 순전파의 배치는 `autograd.lora.sum_layout`이 찾습니다. rank가 32의 배수가 아니면 A와 B를 먼저 `autograd.lora.whole_tiles(weight, dim)`에 넣으세요. fp64와 비교한 1,404가지에서 출력, dX, dA, dB의 오차는 모두 기본 연산의 1.02배 이하였습니다. 스텝 시간: [Krea 2](docs/models/krea2.ko.md#다른-lora-rank), [MOSS-Image](docs/models/moss.ko.md#다른-lora-rank).
- **어댑터 배율.** LoRA는 B 자리에 `autograd.lora.scaled(B, alpha / rank)`를 넣으면 됩니다. LoKr은 `forward_lokr`와 `replay_lokr`에 `scale=`로 안에서 곱할 배율을 넘기세요. 그 출력에 이미 배율을 곱하는 코드라면 `1`을 넘기면 됩니다. `layer.scale`이 1이 아닌데 `scale=`이 없으면 `ValueError`가 납니다. 배율이 1이 아니면 층마다 작은 곱셈이 하나씩 늘고, 512x512 LoRA 학습 스텝에서 최대 4%입니다.
- **정밀도.** 행렬곱, LoRA, LoKr 커널은 기본 연산처럼 `KTT_FIDELITY`와 `kohakutt.numerics`를 따릅니다. 기본은 HiFi2입니다. `fidelity=` 인자를 주면 그 값이 먼저입니다. 역전파는 순전파를 감싼 설정이 아니라 `backward()`를 부른 곳의 설정을 씁니다. 시험하지 않은 정밀도에서는 `Unsupported`를 내니, 호출한 쪽이 기본 연산으로 돌려야 합니다. 오차와 스텝 시간: [docs/results.ko.md](docs/results.ko.md#정밀도).
- **고리 방식의 어텐션 역전파.** `attention_backward`는 늘 고리를 씁니다. 고리에는 32토큰씩 맡는 코어가 3개 이상 필요해서, 64토큰 이하는 `Unsupported`로 거절합니다. 그때는 부르는 쪽이 기본 연산을 쓰면 됩니다. 이전 버전의 `P150A_ATTENTION=ring` 설정은 이제 필요 없고, 있어도 아무 일도 하지 않습니다. `attention_ring.ordinary`는 부르는 곳에서만 돕니다.

| 커널 | 시험한 정밀도 |
|---|---|
| 행렬곱 | HiFi2, HiFi3, HiFi4 |
| LoRA, LoKr | HiFi2, HiFi4 |
| `attention_ring.ordinary` | HiFi2, HiFi3 |
| `attention_backward` | 늘 HiFi4 |

## 권장 설정: `KTT_NORM_DYNAMIC=0`
`kohakutt` 0.1.0의 `F.rms_norm`은 드물게 타일 한 줄(32행)이 틀린 값을 오류 없이 돌려줍니다. PyTorch와 `kohakutt`만으로 재현되므로 이 패키지를 쓰지 않아도 생길 수 있습니다. `ops.rms_norm`이 쓰는 bf16 입력에서 fp32보다 자주 나옵니다. `KTT_NORM_DYNAMIC=0`을 주면 우리 시험에서는 나오지 않았습니다.

| 입력 | 기본값 | `KTT_NORM_DYNAMIC=0` |
|---|---:|---:|
| bf16 | 7,025번 중 90번 틀림 | 74,380번 중 0번 |
| fp32 | 8,500번 중 3번 틀림 | 8,505번 중 0번 |

학습 한 번을 이 설정이 있을 때와 없을 때로 비교하면 손실과 가중치가 비트까지 같고 속도도 같았습니다. 만든 그림도 조금 달라집니다. 이 설정 없이 Krea 2 그림 한 장을 다섯 번 그리면 두 번이 비트가 다르게 나왔고, 설정을 넣고 세 번 그리면 모두 같았습니다. 원인은 모릅니다. `kohakutt`를 불러오기 전에 환경 변수로 주고, 학습 중에는 손실이 `inf`가 되는지 확인하세요. `tests/run.sh card`도 이 설정으로 돕니다. 버전 0.4.2까지의 카드 시험에는 이 설정이 없어서, 비교 기준인 기본 연산이 틀려 `norm_rotate`가 아주 가끔 실패할 수 있습니다. 그때는 `KTT_NORM_DYNAMIC=0 tests/run.sh card`로 돌리세요.

## 한계
- p150a에서만 확인했습니다. 격자는 장치에서 읽지만, 원소별 커널은 이 카드의 반올림에 맞춘 것이라 다른 카드에서는 시험부터 돌려야 합니다.
- 기본 배치는 110코어(11 x 10)입니다. 120코어용 배치 기록도 있지만 필요한 런타임은 들어 있지 않습니다.
- 카드는 한 번에 한 프로그램만 쓰세요. 도는 중에 `SIGKILL`로 끊으면 카드를 리셋해야 할 수 있습니다.
- **재지 않은 것.** HiFi4로 끝까지 한 학습(Krea 2 LoKr factor 8과 MOSS-Image LoRA rank 32로 5\~16스텝만 돌렸습니다), 32가 아닌 LoRA rank로 끝까지 한 학습, 120코어에서의 어텐션 고리와 새 rank와 높은 정밀도. LoKr은 w2를 통째로 쓸 때만 쟀습니다.
- **그림 품질.** 시드 2개로 비교했고, 학습마다의 편차가 커서 커널에 의한 일관된 차이는 보지 못했습니다.
- **0.3.2까지의 카드 멈춤.** LoKr 학습 중에 카드가 응답을 멈출 수 있고(`device timeout in fetch queue wait`), 그러면 카드를 리셋해야 합니다. Krea 2 LoKr 512x512 학습에서 세 번, 19번째와 20번째와 747번째 스텝에서 겪었습니다. 세 번째에는 코어 상태를 읽었습니다. 모든 코어가 `lokr_fused`에 있었고 그 멀티캐스트 셋이 나가지 못하고 있었습니다. 원인은 길을 예약하는 멀티캐스트에 관한 Blackhole의 문서화된 하드웨어 버그로 보입니다. 유력한 추정이고 증명한 것은 아닙니다. 버전 0.4.0은 그 버그를 피하는 규칙을 지킵니다([자세히](docs/architecture.ko.md#멀티캐스트)). 이 역전파만 반복한 시험에서 옛 커널은 약 197,000번 만에 한 번 멈췄고, 고친 커널은 1,401,000번 동안 멈추지 않았습니다. 옛 커널의 멈춤이 한 번뿐이라 우연히 안 멈췄을 가능성이 아직 약 12% 있습니다(계산). 저장본을 자주 남기세요.

## 라이선스
Apache License 2.0. 일부는 Kohaku-TT와 TT-Metalium의 코드를 가져와 고쳤습니다. [NOTICE](NOTICE)를 보세요. Tenstorrent나 Kohaku-TT의 공식 프로젝트가 아닙니다.
