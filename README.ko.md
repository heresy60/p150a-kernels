# p150a-kernels

[English](README.md) | 한국어

Tenstorrent **p150a**(Blackhole)에서 LoRA와 LoKr 학습을 빠르게 하는 커널 모음입니다. 트랜스포머 학습에서 반복되는 계산을 카드 프로그램 하나로 묶어 형식 변환과 메모리 왕복을 줄입니다.

- **학습 스텝이 짧아집니다.** 기본 연산으로 돌릴 때보다 한 스텝이 Krea 2는 1.3\~2.1배, MOSS-Image는 4.1\~8.9배 빠릅니다. MOSS-Image의 값에는 모델 쪽에서 재계산을 줄인 것까지 들어 있습니다. [학습 1스텝](#학습-1스텝)에 표가 있습니다.
- **쓰는 길이 두 가지입니다.** 파이썬에서 Kohaku-TT(PyTorch 백엔드)와 함께 쓰면 기울기까지 연결되어 있습니다. C++에서는 TT-NN만으로 쓸 수 있고 Kohaku-TT, torch, 파이썬이 필요 없습니다. [쓰는 법](#쓰는-법)을 보세요.
- **정밀도를 낮추지 않습니다.** 대부분의 커널은 기본 연산과 결과가 비트까지 같습니다. 같지 않은 것은 [커널 표](#커널)에 적었습니다.
- **기본은 꺼져 있습니다.** 부르는 곳에서만 쓰입니다.

호스트 코드와 카드 커널은 C++로 작성했습니다. 모델 코드는 들어 있지 않습니다.

**0.3.2까지의 버전을 쓰고 있다면 업데이트하세요.** LoKr 학습 중에 드물게 카드가 멈출 수 있습니다. 커널에 `block=`을 직접 주는 코드라면 0.6.0에서도 업데이트하세요. [한계](#한계)에 적었습니다.

| 문서 | 내용 |
|---|---|
| [docs/architecture.ko.md](docs/architecture.ko.md) | 구조, Kohaku-TT 없이 쓰기, 다른 카드에 붙일 때 |
| [docs/forward-backward.ko.md](docs/forward-backward.ko.md) | 어떤 호출이 어떤 기울기를 주는지, 어떤 크기가 되는지 |
| [docs/results.ko.md](docs/results.ko.md) | 커널별 시간과 정확도 |
| [docs/models/krea2.ko.md](docs/models/krea2.ko.md), [docs/models/moss.ko.md](docs/models/moss.ko.md) | 모델별 스텝 시간, 메모리, 정확도 |

## 학습 1스텝

p150a 1장, 110코어, 배치 1에서 잰 학습 한 스텝의 중앙값입니다. 모델마다 설정이 다르므로 같은 표 안에서만 비교하세요.

- **기본 연산**과 **커널 적용**: 사진 한 장으로, 버전 0.4.0으로 쟀습니다. 그 뒤 버전으로 다시 잰 설정에서는 스텝 시간의 차이가 1% 안입니다([자세히](docs/results.ko.md#학습-표의-버전)).
- Krea 2의 기본 연산 칸에는 이 패키지의 타일 커널 `retile`, `addcast`, `rotate`가 이미 켜져 있고, MOSS-Image LoKr의 기본 연산 칸에는 `retile`이 켜져 있습니다. 이들이 줄인 시간은 배속에 들어 있지 않습니다.
- **실제 학습**: 커널을 켜고 학습 사진과 설명글을 모두 써서 실제로 학습한 값입니다. 스텝마다 기울기에 `inf`가 있는지 검사합니다. "-"는 메모리에 들어가지 않았다는 뜻입니다. 네 번째 스텝에서 메모리가 모자랐습니다.
- 카드를 식히려고 쉰 시간은 넣지 않았습니다.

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

### 측정 환경

| 항목 | 값 |
|---|---|
| 카드 | p150a 1장, 110코어(11 x 10), 배치 1 |
| 카드 펌웨어 / 드라이버 | 19.15.0 / tt-kmd 2.11.0 |
| 클럭과 전력 | 따로 바꾸지 않음. 최고 클럭 1,350 MHz, 평균 보드 전력 제한 300 W |
| 팬 | **소음 때문에 일부러 낮게 제한**, 55\~70%(약 3,400 RPM) |
| 컴퓨터 | AMD Ryzen 7 9700X, RAM 32 GB, Ubuntu 24.04 |
| 소프트웨어 | `kohakutt` 0.1.0(TT-Metal v0.81.1), PyTorch 2.15.0, Python 3.13 |

칩이 뜨거우면 클럭이 내려가므로, 냉각이 더 좋으면 같은 학습이 더 빠를 수 있습니다. 버전 0.3.0에서 MOSS-Image LoRA rank 32 1024x1024는 60\~64도에서 1.55초, 76\~80도에서 1.63초였습니다. 커널을 켜면 카드가 클럭을 낮춥니다: [클럭과 전력](docs/results.ko.md#클럭과-전력).

## 필요한 것

| | 파이썬 + Kohaku-TT | C++ + TT-NN |
|---|---|---|
| 카드와 시스템 | p150a 1장, Linux, x86-64 | 같음. 공식 배포본은 Ubuntu 24.04용 |
| 소프트웨어 | `kohakutt` 0.1.0(TT-Metal v0.81.1이 들어 있음), PyTorch 2.15 | TT-NN이 든 TT-Metal v0.81.1, Open MPI와 hwloc |
| 컴파일러 | `g++`(C++20) | `g++`(C++20) |

다른 버전은 확인하지 않았습니다. 파이썬에서 bfp8 가중치를 풀지 않고 읽는 기능은 검증한 `kohakutt` 빌드에서만 켜지고, 아니면 입력을 거부합니다.

## 쓰는 법

### 파이썬 + Kohaku-TT

```bash
export P150A_PYTHON=/path/to/venv/bin/python   # kohakutt가 설치된 파이썬
tools/fetch_headers.sh                         # 처음 한 번. TT-Metal 헤더를 받음
tools/build.sh
export PYTHONPATH=$PWD/python                  # 설치 과정은 따로 없음
$P150A_PYTHON -m p150a_kernels doctor          # 환경, 코어 격자, 라이브러리
```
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

### C++ + TT-NN

```bash
tools/fetch_headers.sh                         # 처음 한 번. 빌드에 쓰는 헤더를 받음
TT=$(tools/fetch_tt_metal.sh)                  # 처음 한 번. TT-Metal 공식 배포본을 ~/.cache에 풂(185.5 MB)
tools/install.sh "$TT" /path/to/p150a          # 내 프로젝트에서 쓸 include/p150a/와 lib/
```
LoRA 층 하나의 순전파와 역전파입니다.
```cpp
#include <p150a/run.hpp>
using namespace p150a;

// y = x W^T + (x A^T) B^T   x, W, d는 bf16, A와 B는 fp32이고 모두 카드에 있음. d는 y의 기울기
const auto f = Fidelity::HiFi2;
auto h = tile_map_gemm({x}, {A, true}, {.fidelity = f, .out = Format::fp32});
auto y = sum_gemm({{x, {W, true}, Format::bf16}, {h, {B, true}}}, {.fidelity = f, .out = Format::bf16});
auto up = lora_up_bwd(d, h, {B, true}, f);  // h와 B의 기울기
```
- 커널은 값만 계산하고, 기울기는 부르는 코드가 연결합니다. 층마다 어떤 호출을 쓰는지는 [docs/forward-backward.ko.md](docs/forward-backward.ko.md)에 있습니다.
- 커널이 못 하는 크기는 `p150a::Unsupported`를, 틀린 호출은 `p150a::BadCall`을 던집니다.
- [tests/cpp/consumer/](tests/cpp/consumer)는 이 저장소 밖에서 빌드하는 완전한 프로젝트이고, 컴파일 명령도 들어 있습니다. 컴파일 옵션과 라이브러리, Open MPI에 필요한 설정 하나는 [docs/architecture.ko.md](docs/architecture.ko.md#kohaku-tt-없이-쓰기)에 있습니다.

### 시험

```bash
tests/run.sh cpu                               # 카드 없이, 1분 안
tests/run.sh cpp                               # C++ 라이브러리를 Tenstorrent의 시뮬레이터에서. 카드 없이
tests/run.sh card                              # 카드, 몇 분
```
`tests/run.sh`에는 `kohakutt`가 설치된 파이썬이 필요합니다. `cpp`는 `P150A_TT_METAL`에 `tools/fetch_tt_metal.sh`가 출력하는 폴더를 주면 `kohakutt` 없이도 돕니다. GitHub는 올릴 때마다 `cpu`와 `cpp`를 돌립니다(`.github/workflows/tests.yml`). 시험마다 시간 한도가 있습니다. 시뮬레이터에서는 10분, 카드에서는 1\~5분이라서, 끝나지 않는 호출이 있어도 나머지 시험이 막히지 않습니다. `$P150A_PYTHON -m p150a_kernels selftest --mode strict`는 카드에서 행렬곱과 LoRA, LoKr 커널을 빠르게 확인하고, `bench --compare reference,strict --repeats 3`은 같은 작은 크기로 시간을 잽니다. 이 크기에서는 `lora_up_bwd`처럼 기본 연산보다 느린 커널도 있습니다. 실제 층 크기의 시간은 [docs/results.ko.md](docs/results.ko.md)에 있습니다.

## 커널

커널별 시간: [docs/results.ko.md](docs/results.ko.md). 표의 이름은 파이썬 패키지의 것입니다. C++에서는 커널마다 [run.hpp](cpp/include/p150a/run.hpp)에 함수가 있습니다.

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
|  | `ops.diagonals(tiles, scale)` | `slice_gram`의 결과로 dW1 만들기. 타일마다 대각선을 더하고 어댑터 배율을 곱함. C++ 학습 코드용이고, 파이썬 층은 여기서 기본 연산을 씀 | 끝자리 차이 |
| **원소별 계산** | `ops.elementwise.silu_bwd(g, x)` | SiLU 역전파를 한 프로그램에서 | 비트 같음 |
|  | `gated_add(h, g, z)` | `h + g * z` | 비트 같음 |
|  | `gated_add(h, g, z, way=1)` | 같은 계산에서 합을 한 번만, 짝수 쪽으로 반올림. 기본 덧셈은 두 번, 0에서 먼 쪽으로 반올림해서 층이 많은 모델에서는 오차가 쌓임 | 비트 다름. CPU의 덧셈과 비트 같음 |
|  | `gate(y, z)`, `gate_bwd` | `y * sigmoid(z)`와 그 미분 | 비트 같음 |
|  | `swiglu(u, v)`, `swiglu_bwd` | `silu(u) * v`와 그 미분 둘 | 비트 같음 |
|  | `modulate(n, a, b)` | `a * n + b` | 비트 같음 |
|  | `scale_bwd(d, z, a, shift)`, 또는 `gated_add`와 `modulate`에 `bwd=True` | `gated_add`와 `modulate`의 역전파를 한 프로그램에서: `d * a`, `d * z`의 토큰 합, `d`의 토큰 합 | 비트 같음 |
|  | `situ(x, up, gate)`, `situ_bwd` | SiTU, `(B tanh(g/B) sigmoid(g)) * (A tanh(h/A))`와 그 미분. h와 g는 x의 앞뒤 절반. 중간 계산은 fp32 | 비트 같음 |
| **어텐션** | `ops.attention.attention_backward(grad, q, k, v, keys=)` | 질의가 거의 한 토큰만 보는 층을 위한 fp32 역전파(dq, dk, dv). 이런 층에서는 보통의 묶음 역전파가 너무 부정확함. 코어 고리에서 프로그램 하나로, 늘 HiFi4로 계산. 65토큰부터 | 비트 다름. 1024x1024의 실제 입력 26개에서 최악 오차가 33%에서 0.8%로 줄어듦 |
|  | `ops.attention_ring.ordinary(grad, q, k, v, out, lse)` | 보통 어텐션 층의 역전파를 코어 고리에서. 순전파와 같은 정밀도로 돎 | 비트 다름. 실제 입력에서 dq와 dk의 오차는 기본 역전파보다 작고 dv는 최대 0.07%p 큼 |
|  | `ops.attention.split_heads`, `join_heads` | `[1, L, H*D]` <-> `[H, L, D]`를 타일째로. 토큰 수는 아무 값이나 | 비트 같음 |
|  | `ops.norm.norm_rotate(x, w, cos, sin)`, `norm_rotate_bwd` | q나 k의 머리(값 128개)마다 하는 RMSNorm과 로터리 위치 임베딩을 방향마다 한 프로그램으로 | 비트 같음. 머리 줄 수가 코어보다 적은 입력과 1e-34보다 작은 값은 제외 |
| **타일** | `retile.stack`, `retile.unstack` | 마지막 축의 조각을 쌓고 푸는 일과 bf16 <-> fp32 변환을 한 번에 | 비트 같음 |
|  | `addcast.add(y, d)` | bf16 + fp32 -> bf16을 한 번에. 어댑터 출력을 본체 출력에 더할 때 | 두 번 하던 반올림을 한 번만 해서 끝자리가 다를 수 있음 |
|  | `rotate.rotate(x, cos, sin, shape)` | 로터리 위치 임베딩(half-split). 여섯 번 실행하던 것을 한 프로그램으로 | 비트 같음 |
| **체크포인트** | `autograd.kept` | 순전파 출력을 남겨 체크포인트 재계산에서 행렬곱을 건너뜀. 메모리를 더 씀 | 비트 같음 |

**LoKr 크기.** 파이썬 패키지는 처음 보는 LoKr 크기를 스스로 확인합니다. 어떤 크기를 처음 만나면 임의 값으로 기본 연산과 한 번 비교하고(1\~10초), 결과를 `~/.cache/p150a_kernels/`에 저장합니다. 폭 3072, 3840, 4096, 4608, 6144인 모델의 factor 4, 8, 16 크기는 패키지에 들어 있습니다. 통과하지 못한 크기는 `Unsupported`로 거절하니, 호출한 쪽이 기본 연산으로 돌려야 합니다. 기준은 [docs/architecture.ko.md](docs/architecture.ko.md#lokr-크기-확인)에 있습니다.

### 새 카드 코드가 없는 함수

기존 연산을 다르게 불러 빨라지는 것들입니다.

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

## 설정
- **LoRA rank.** 8, 16, 32, 64, 96, 128에서 시험했습니다. `UpAdd`, `SumUp`, `SumUpDown` 층은 B 쪽 역전파를 L1에 들어가면 프로그램 하나로, 안 들어가면 둘로, 그래도 안 되면 기본 연산으로 계산합니다. 묶은 순전파의 배치는 `autograd.lora.sum_layout`이 찾습니다. rank가 32의 배수가 아니면 A와 B를 먼저 `autograd.lora.whole_tiles(weight, dim)`에 넣으세요. fp64와 비교한 1,404가지에서 출력, dX, dA, dB의 오차는 모두 기본 연산의 1.02배 이하였습니다. 스텝 시간: [Krea 2](docs/models/krea2.ko.md#다른-lora-rank), [MOSS-Image](docs/models/moss.ko.md#다른-lora-rank).
- **어댑터 배율.** LoRA는 B 자리에 `autograd.lora.scaled(B, alpha / rank)`를 넣으면 됩니다. LoKr은 `forward_lokr`와 `replay_lokr`에 `scale=`로 안에서 곱할 배율을 넘기세요. 그 출력에 이미 배율을 곱하는 코드라면 `1`을 넘기면 됩니다. `layer.scale`이 1이 아닌데 `scale=`이 없으면 `ValueError`가 납니다. 배율이 1이 아니면 층마다 작은 곱셈이 하나씩 늘고, 512x512 LoRA 학습 스텝에서 최대 4%입니다.
- **정밀도.** 행렬곱, LoRA, LoKr 커널은 기본 연산처럼 `KTT_FIDELITY`와 `kohakutt.numerics`를 따릅니다. 기본은 HiFi2입니다. `fidelity=` 인자를 주면 그 값이 먼저입니다. 역전파는 순전파를 감싼 설정이 아니라 `backward()`를 부른 곳의 설정을 씁니다. C++에서는 호출마다 정밀도를 적습니다. 시험하지 않은 정밀도에서는 `Unsupported`를 내니, 호출한 쪽이 기본 연산으로 돌려야 합니다. 오차와 스텝 시간: [docs/results.ko.md](docs/results.ko.md#정밀도).
- **고리 방식의 어텐션 역전파.** `attention_backward`는 늘 고리를 씁니다. 고리에는 32토큰씩 맡는 코어가 3개 이상 필요해서, 64토큰 이하는 `Unsupported`로 거절합니다. 그때는 부르는 쪽이 기본 연산을 쓰면 됩니다. `attention_ring.ordinary`는 부르는 곳에서만 돕니다. 이전 버전의 `P150A_ATTENTION=ring` 설정은 이제 아무 일도 하지 않습니다.
- **block.** 원소별 함수와 `lora_up_bwd`는 `block=`을 받습니다. 코어가 한 번에 다루는 타일 수입니다(`lora_up_bwd`에서는 타일 행 수). 주지 않으면 커널이 고르고, 이 문서의 표는 모두 그렇게 잰 값입니다. 원소별 함수는 어떤 block에서도 비트가 같습니다. `lora_up_bwd`는 block에 따라 dB의 마지막 자릿수가 달라집니다. B가 PyTorch처럼 `[N, R]`로 저장되어 있으면 4까지만 받고, 더 크면 `Unsupported`가 납니다.

| 커널 | 시험한 정밀도 |
|---|---|
| 행렬곱 | HiFi2, HiFi3, HiFi4 |
| LoRA, LoKr | HiFi2, HiFi4 |
| `attention_ring.ordinary` | HiFi2, HiFi3 |
| `attention_backward` | 늘 HiFi4 |

## Kohaku-TT와 쓸 때는 `KTT_NORM_DYNAMIC=0`
`kohakutt` 0.1.0의 `F.rms_norm`은 드물게 타일 한 줄(32행)이 틀린 값을 오류 없이 돌려줍니다. PyTorch와 `kohakutt`만으로 재현되므로 이 패키지를 쓰지 않아도 생길 수 있습니다. `ops.rms_norm`이 쓰는 bf16 입력에서 fp32보다 자주 나옵니다. `KTT_NORM_DYNAMIC=0`을 주면 우리 시험에서는 나오지 않았습니다.

| 입력 | 기본값 | `KTT_NORM_DYNAMIC=0` |
|---|---:|---:|
| bf16 | 7,025번 중 90번 틀림 | 74,380번 중 0번 |
| fp32 | 8,500번 중 3번 틀림 | 8,505번 중 0번 |

- 학습할 때도 그림을 만들 때도, `kohakutt`를 불러오기 전에 환경 변수로 주세요. `tests/run.sh card`도 이 설정으로 돕니다.
- 이 오류가 나지 않은 학습에서는 설정이 있을 때와 없을 때의 손실, 가중치, 속도가 같았습니다.
- 설정 없이 Krea 2 그림 한 장을 다섯 번 그리면 두 번이 비트가 다르게 나왔습니다. 설정을 넣고 세 번 그리면 모두 같았습니다.
- 원인은 모릅니다. 학습 중에는 손실이 `inf`가 되는지 확인하세요.

## 한계
- p150a에서만 확인했습니다. 격자는 장치에서 읽지만, 원소별 커널은 이 카드의 반올림에 맞춘 것이라 다른 카드에서는 시험부터 돌려야 합니다.
- 기본 배치는 110코어(11 x 10)입니다. 120코어용 배치 기록도 있지만 필요한 런타임은 들어 있지 않습니다.
- 카드는 한 번에 한 프로그램만 쓰세요. 도는 중에 `SIGKILL`로 끊으면 카드를 리셋해야 할 수 있습니다.
- **재지 않은 것.** HiFi4로 끝까지 한 학습(Krea 2 LoKr factor 8과 MOSS-Image LoRA rank 32로 5\~16스텝만 돌렸습니다), 32가 아닌 LoRA rank로 끝까지 한 학습, 120코어에서의 어텐션 고리와 새 rank와 높은 정밀도. LoKr은 w2를 통째로 쓸 때만 쟀습니다.
- **TT-NN만으로 쓸 때.** 1024x1024 학습의 크기(4160토큰, 폭 16384까지)에서 커널 13개(`diagonals`를 뺀 모두)를 41가지로 호출했을 때 Kohaku-TT로 부른 것과 비트까지 같았고, 호출 시간은 비슷하거나 더 짧았습니다. `kohakutt`에 든 TT-NN으로 확인했습니다. 모델 전체 학습은 시험하지 않았습니다. 이 문서의 학습 표는 모두 파이썬과 Kohaku-TT로 잰 값입니다.
- **그림 품질.** 시드 2개로 비교했고, 학습마다의 편차가 커서 커널에 의한 일관된 차이는 보지 못했습니다.
- **0.6.0까지의 `block=`.** `gated_add`와 `modulate`에 `block=1`을 주면 한 코어가 한 열에서 5타일 이상을 맡을 때 호출이 끝나지 않고, `lora_up_bwd`에 `[N, R]`로 저장된 B와 4보다 큰 block을 주면 dB가 틀릴 수 있습니다. 버전 0.6.1은 앞의 것을 고쳤고 뒤의 것은 거절합니다. `block=`을 주지 않는 호출은 해당하지 않고, 이 패키지 안에는 주는 곳이 없습니다. 둘 다 시뮬레이터에서 찾았고, 고치기 전의 호출은 카드에서 돌리지 않았습니다.
- **0.3.2까지의 카드 멈춤.** LoKr 학습 중에 카드가 응답을 멈출 수 있고(`device timeout in fetch queue wait`), 그러면 카드를 리셋해야 합니다. 원인은 Blackhole의 문서화된 하드웨어 버그로 보이지만 증명한 것은 아닙니다. 버전 0.4.0은 그 버그를 피하는 규칙을 지키고, 고친 커널은 1,401,000번 도는 동안 멈추지 않았습니다([자세히](docs/architecture.ko.md#멀티캐스트)). 저장본을 자주 남기세요.

## 라이선스
Apache License 2.0. 일부는 Kohaku-TT와 TT-Metalium의 코드를 가져와 고쳤습니다. [NOTICE](NOTICE)를 보세요. Tenstorrent나 Kohaku-TT의 공식 프로젝트가 아닙니다.
