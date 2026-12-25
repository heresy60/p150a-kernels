# p150a-kernels

[English](README.md) | 한국어

Tenstorrent **p150a**(Blackhole)에서 LoRA와 LoKr 학습을 빠르게 하는 커널 모음입니다. Kohaku-TT(PyTorch 백엔드) 위에서 돌고, 트랜스포머 학습에서 반복되는 계산을 카드 프로그램 하나로 묶어 형식 변환과 메모리 왕복을 줄입니다.

- **정밀도를 낮추지 않습니다.** 대부분의 커널은 기본 연산과 결과가 비트까지 같습니다. 같지 않은 것은 아래 표에 적었습니다.
- **기본은 꺼져 있습니다.** 부르는 곳에서만 쓰입니다.
- 호스트 코드와 카드 커널은 C++로 새로 작성했습니다. 타일 커널 셋만 Kohaku-TT의 파이썬 커널 도구로 만들었습니다. 모델 코드는 들어 있지 않습니다.

구조: [docs/architecture.ko.md](docs/architecture.ko.md)

## 학습 1스텝

p150a 1장, 110코어에서 잰 학습 한 스텝의 중앙값입니다. 모델마다 설정이 다르므로 같은 표 안에서만 비교하세요.

### Krea 2

배치 1, LoRA rank 32, LoKr factor 8, 2026-12-25 기준.

| 조건 | 기본 연산 | 커널 적용 | 배속 |
|---|---:|---:|---:|
| LoRA 1024x1024 | 4.893초 | 3.469초 | 1.41x |
| LoRA 512x512 | 1.323초 | 1.028초 | 1.29x |
| LoKr 1024x1024 | 7.301초 | 4.454초 | 1.64x |
| LoKr 512x512 | 2.042초 | 1.264초 | 1.62x |

다른 LoKr factor, 메모리, 정확도, 어텐션 일부를 HiFi4로 돌리는 까닭: [docs/models/krea2.ko.md](docs/models/krea2.ko.md)

### MOSS-Image

배치 1, LoRA rank 32, 2026-12-25 기준.

| 조건 | 기본 연산 | 적용 후 | 배속 |
|---|---:|---:|---:|
| LoRA 1024x1024 | 6.248초 | 1.952초 | 3.20x |
| LoRA 512x512 | 1.630초 | 0.441초 | 3.70x |
| LoKr factor 8, 1024x1024 | 10.480초 | 2.533초 | 4.14x |
| LoKr factor 8, 512x512 | 3.309초 | 0.604초 | 5.48x |
| LoKr factor 16, 1024x1024 | 12.974초 | 2.574초 | 5.04x |
| LoKr factor 16, 512x512 | 4.430초 | 0.678초 | 6.53x |

모델 쪽에서 재계산을 줄인 것까지 들어 있다. 무엇이 얼마를 줄였는지, 메모리, 정확도: [docs/models/moss.ko.md](docs/models/moss.ko.md)

## 커널

커널별 시간: [docs/results.ko.md](docs/results.ko.md)

| | 함수 | 하는 일 | 기본 연산과 비교 |
|---|---|---|---|
| **행렬곱** | `tile_map_gemm(xs, w)` | 입력 이어붙이기, head 합치기, 타일 순열을 복사 없이 행렬곱 안에서. 입력, 가중치, 출력의 형식을 따로 고를 수 있음 | 비트 같음 |
|  | `sum_gemm([(x, w), ...])` | 여러 행렬곱의 합을 한 프로그램에서(본체 + LoRA) | 비트 같음 |
|  | `multi_gemm(x, [w, ...])` | 입력이 같은 행렬곱 여러 개를 한 번에 | K 블록이 같은 묶음만 비트 같음 |
| **LoRA** | `lora.lora_up_bwd(g, h, b)` | LoRA 상향 투영의 dH와 dB를 한 번에 | 끝자리 차이 |
|  | `autograd.lora.Down` | LoRA 하향 투영과 그 미분을 bf16 입력에서 바로(fp32 사본 없음) | 비트 같음 |
| **LoKr** | `autograd.lokr.LoKrTile` | LoKr의 순전파와 역전파. 쌓기, 풀기, 형식 변환이 없음 | 출력과 dX는 비트 같음, dW1과 dW2는 끝자리 차이 |
|  | `LoKrTile` + `mcast=True` | dX와 dW2를 한 프로그램에서. 중간값을 DRAM에 쓰지 않음 | dX가 이 옵션이 없을 때와 비트 같음 |
|  | `LoKrTile` + `base=` | LoKr 출력에 본체 출력까지 더하기 | 비트 같음 |
| **원소별 계산** | `ops.elementwise.silu_bwd(g, x)` | SiLU 역전파를 한 프로그램에서 | 비트 같음 |
|  | `gated_add(h, g, z)` | `h + g * z` | 비트 같음 |
|  | `gate(y, z)`, `gate_bwd` | `y * sigmoid(z)`와 그 미분 | 비트 같음 |
|  | `swiglu(u, v)`, `swiglu_bwd` | `silu(u) * v`와 그 미분 둘 | 비트 같음 |
|  | `modulate(n, a, b)` | `a * n + b` | 비트 같음 |
|  | `scale_bwd(d, z, a, shift)`, 또는 `gated_add`와 `modulate`에 `bwd=True` | `gated_add`와 `modulate`의 역전파를 한 프로그램에서: `d * a`, `d * z`의 토큰 합, `d`의 토큰 합 | 비트 같음 |
|  | `situ(x, up, gate)`, `situ_bwd` | SiTU, `(B tanh(g/B) sigmoid(g)) * (A tanh(h/A))`와 그 미분. h와 g는 x의 앞뒤 절반. 중간 계산은 fp32, 빌드 필요 없음 | 비트 같음 |
| **어텐션** | `ops.attention.attention_backward(grad, q, k, v, keys=, chunk=)` | 질의가 거의 한 토큰만 보는 층을 위한 fp32 역전파(dq, dk, dv). 이런 층에서는 보통의 묶음 역전파가 너무 부정확하다. softmax, 행 합, dS를 한 프로그램에서 계산. 빌드 필요 없음 | 비트는 다르다. 실제 입력에서 최악 오차가 30%에서 0.6%로 줄었다 |
|  | `ops.attention.split_heads`, `join_heads` | `[1, L, H*D]` <-> `[H, L, D]`를 타일째로. 토큰 수는 아무 값이나 | 비트 같음 |
| **타일(빌드 필요 없음)** | `retile.stack`, `retile.unstack` | 마지막 축의 조각을 쌓고 푸는 일과 bf16 <-> fp32 변환을 한 번에 | 비트 같음 |
|  | `addcast.add(y, d)` | bf16 + fp32 -> bf16을 한 번에. 어댑터 출력을 본체 출력에 더할 때 | 두 번 하던 반올림을 한 번만 해서 끝자리가 다를 수 있음 |
|  | `rotate.rotate(x, cos, sin, shape)` | 로터리 위치 임베딩(half-split). 여섯 번 실행하던 것을 한 프로그램으로 | 비트 같음 |
| **체크포인트** | `autograd.kept` | 순전파 출력을 남겨 체크포인트 재계산에서 행렬곱을 건너뜀. 메모리를 더 씀 | 비트 같음 |

LoKr 커널은 처음 보는 크기를 스스로 확인합니다. 어떤 크기(w1, w2, 토큰 수)를 처음 만나면 임의 값으로 기본 연산과 한 번 비교하고(1~10초), 결과를 `~/.cache/p150a_kernels/`에 저장합니다. y와 dX는 bf16으로 반올림하기 전 값까지 비트가 같아야 하고, dW1과 dW2의 fp64 대비 오차는 기본 연산보다 크면 안 됩니다. 기본 연산의 블록이 L1에 들어가지 않으면 비트 대신 오차로 판정합니다. `mcast=True`와 `base=`는 더 빠른 크기에서만 씁니다. 폭 3072, 3840, 4096, 4608, 6144인 모델의 factor 4, 8, 16 크기는 `configs/lokr/`에 이미 들어 있습니다. w1의 한 변이 16을 넘거나 w2의 한 변이 32의 배수가 아니거나 확인을 통과하지 못하면 `Unsupported`로 거절하니, 호출한 쪽이 기본 연산으로 돌려야 합니다. `P150A_LOKR_SIZES=known`은 이 확인을 끕니다.

새 카드 코드 없이 기존 연산을 다르게 불러 빨라지는 것도 있습니다.

| 함수 | 하는 일 | 기본 연산과 비교 |
|---|---|---|
| `ops.rms_norm(x, w, eps)` | RMSNorm에 bf16을 바로 넣기(fp32로 옮기는 단계를 없앰) | 출력은 비트 같음, dX는 끝자리 차이 |
| `ops.permute(x, order)` | 마지막 축의 순열을 순열 행렬과의 곱으로 | 비트 같음(1e-36보다 작은 값 제외) |
| `autograd.lora.SumUpDown` | LoRA 층 하나. 본체 dX와 어댑터 dX를 한 번에 | 비트 같음 |
| `autograd.lokr.LoKrLinear` | LoKr 층 하나. 위와 같음 | 백만 개에 하나꼴로 끝자리 차이 |
| `lora_down(x, a, wide=True)` | 폭이 좁은 곱의 행을 모든 코어에 나누기 | 비트 같음 |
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

## 권장 설정: `KTT_NORM_DYNAMIC=0`
`kohakutt` 0.1.0의 `F.rms_norm`은 드물게 타일 한 줄(32행)이 틀린 값을 오류 없이 돌려줍니다. PyTorch와 `kohakutt`만으로 재현되므로 이 패키지를 쓰지 않아도 생길 수 있습니다. `ops.rms_norm`이 쓰는 bf16 입력에서 fp32보다 자주 나옵니다. `KTT_NORM_DYNAMIC=0`을 주면 우리 시험에서는 나오지 않았습니다.

| 입력 | 기본값 | `KTT_NORM_DYNAMIC=0` |
|---|---:|---:|
| bf16 | 7,025번 중 90번 틀림 | 74,380번 중 0번 |
| fp32 | 8,500번 중 3번 틀림 | 8,505번 중 0번 |

학습 한 번을 이 설정이 있을 때와 없을 때로 비교하면 손실과 가중치가 비트까지 같고 속도도 같았습니다. 원인은 모릅니다. `kohakutt`를 불러오기 전에 환경 변수로 주고, 학습 중에는 손실이 `inf`가 되는지 확인하세요.

## 한계
- p150a에서만 확인했습니다. 격자와 남은 L1은 장치에서 읽지만, 원소별 커널은 이 카드의 반올림에 맞춘 것이라 다른 카드에서는 시험부터 돌려야 합니다.
- 기본 배치는 110코어(11 x 10)입니다. 120코어용 배치 기록도 있지만 필요한 런타임은 들어 있지 않습니다.
- 카드는 한 번에 한 프로그램만 쓰세요. 도는 중에 `SIGKILL`로 끊으면 카드를 리셋해야 할 수 있습니다.

## 라이선스
Apache License 2.0. 일부는 Kohaku-TT의 행렬곱 커널을 가져와 고쳤습니다. [NOTICE](NOTICE)를 보세요. Tenstorrent나 Kohaku-TT의 공식 프로젝트가 아닙니다.
