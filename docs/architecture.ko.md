# 구조

[English](architecture.md) | 한국어

## 폴더

| 위치 | 하는 일 |
|---|---|
| `python/p150a_kernels/ops/` | 커널 호출. `gemm`(행렬곱), `lokr`, `lora`, `elementwise`(원소별 계산), `norm`(bf16 RMSNorm, 로터리까지 묶은 RMSNorm), `attention`(정밀한 역전파), `attention_ring`(코어 고리에서 하는 어텐션 역전파), `retile`(타일을 다른 모양과 형식으로), `addcast`(bf16 + fp32), `rotate`(로터리 임베딩) |
| `python/p150a_kernels/autograd/` | 기울기 연결. 무엇을 저장하고 어떤 순서로 미분하는지. `kept`는 순전파 출력을 남겨 재계산을 건너뛰는 층, `cut`은 앞쪽 토큰을 떼는 자르기 |
| `python/p150a_kernels/backends/` | `registry.py`가 백엔드를 고릅니다. `kohakutt/`에 Kohaku-TT와 닿는 파이썬과 빌드 결과가 모두 있습니다 |
| `python/p150a_kernels/reference/` | 정답 식, 시험 사례, 합격 기준. torch만 씁니다 |
| `python/p150a_kernels/runtime/` | C++ 라이브러리로 들어가는 입구(`launch`), 자동 선택(`auto`), 배치 재기(`tune`), 기록(`stats`) |
| `python/p150a_kernels/precision/`, `benchmarking/` | 실행 기록의 비트 비교, 측정 순서 만들기 |
| `python/p150a_kernels/config.py`, `configs/hardware/` | 타일 바이트와 정밀도 이름, 칩과 격자마다 잰 배치. 빌드할 때 C++ 라이브러리에 들어갑니다 |
| `cpp/include/p150a/`, `cpp/core/`, `cpp/primitives/` | 여러 커널이 같이 쓰는 호스트 코드와 카드 쪽 헤더 |
| `cpp/ops/{attention,gemm,lokr,lora,elementwise,tiles}/` | 계열별 호스트 코드와 `kernels/`(카드 코드) |
| `cpp/bindings/kohakutt/` | Kohaku-TT나 torch와 닿는 C++ 전부: torch 연산 등록, 프로그램 등록, bfp8 입력 전달 |
| `tests/`, `benchmarks/`, `examples/`, `tools/` | 시험, 커널 단독 측정과 배치 찾기, 예제, 빌드와 실행 |

## 한 번 부르면 일어나는 일
1. `ops/`가 텐서와 옵션을 C++ 라이브러리에 넘깁니다. 여기서는 PyTorch나 백엔드에 속한 것만 정합니다. 가중치가 어느 방향으로 저장되어 있는지, `mode`가 무슨 뜻인지 같은 것입니다.
2. C++ 라이브러리가 그것으로 요청(`requests.hpp`)을 만들고 모양, 형식, 정밀도를 검사합니다. 그다음 코어, 블록, 버퍼를 나눕니다. 행렬곱은 그 크기를 재 둔 배치가 있으면 그것을 씁니다. 묶은 LoKr 역전파는 예상 비용이 가장 낮은 것을 고르고, 비용에는 L1이 모자라 DRAM에서 다시 읽어야 하는 양도 들어갑니다. 어텐션 역전파는 코어 고리를 찾습니다. 코어 격자나 L1에 맞는 것이 없으면 카드에 아무것도 넣지 않고 `Unsupported`로 끝납니다. 요청마다 답을 기억하므로 이 일은 크기마다 한 번만 합니다.
3. 정해진 계획이 프로그램을 만듭니다. 같은 프로그램은 프로그램 캐시에서 다시 씁니다.
4. 카드 커널이 DRAM의 타일을 직접 읽어 계산하고 결과를 씁니다. 입력은 줄과 열마다 코어 하나가 읽어 나머지에 나눠 줍니다. 어텐션 고리는 멀티캐스트를 쓰지 않고 코어마다 묶음을 다음 코어에 넘깁니다.

## 멀티캐스트
Blackhole에는 NoC를 멈출 수 있는 문서화된 하드웨어 버그가 있습니다. 길을 예약하는 멀티캐스트가 두 칸 넘게 떨어진 라우터에서 다른 멀티캐스트 때문에 예약을 거절당하면 조각을 잃을 수 있습니다(tt-isa-documentation의 `NOC_CMD_PATH_RESERVE`). 0.3.2까지의 `lokr_fused`는 두 가지로 여기에 걸릴 수 있었습니다. 코어 그룹끼리 길이 겹칠 수 있었고, 한 코어가 앞의 멀티캐스트가 확인되기 전에 다음 것을 시작했습니다. 0.4.0은 둘 다 고쳤습니다.

- 코어는 멀티캐스트를 하기 전에 앞서 보낸 쓰기가 모두 확인될 때까지 기다립니다. `lokr_fused`, 행렬곱, LoKr의 W1 기울기가 이렇게 합니다.
- 블록의 조각들과 그것을 알리는 신호를 한 묶음(linked)으로 보냅니다. 그래서 신호가 데이터보다 먼저 도착할 수 없습니다.
- `lokr_fused`에서는 그룹의 맨 아랫줄 코어만 보냅니다. 그래서 길이 그룹 밖으로 나가지 않습니다. 다른 커널의 길은 원래 겹치지 않았습니다.

앞의 두 가지는 `cpp/primitives/noc.hpp` 한 곳에 있습니다. 커널이 멀티캐스트를 따로 쓰면 `tests/run.sh cpu`가 실패합니다.

둘 중 어느 것이 멈춤의 원인인지는 가리지 못했습니다. 하나씩만 고친 커널도 441,000번씩 멈추지 않았습니다.

**멈춤의 기록.** 0.3.2까지는 LoKr 학습 중에 카드가 응답을 멈출 수 있었고(`device timeout in fetch queue wait`), 그러면 카드를 리셋해야 했습니다. Krea 2 LoKr 512x512 학습에서 세 번, 19번째와 20번째와 747번째 스텝에서 겪었습니다. 세 번째에는 코어 상태를 읽었습니다. 모든 코어가 `lokr_fused`에 있었고 그 멀티캐스트 셋이 나가지 못하고 있었습니다. 그래서 위의 버그가 유력한 원인이지만 증명한 것은 아닙니다. 이 역전파만 반복한 시험에서 옛 커널은 약 197,000번 만에 한 번 멈췄고, 고친 커널은 1,401,000번 동안 멈추지 않았습니다. 옛 커널의 멈춤이 한 번뿐이라 우연히 안 멈췄을 가능성이 아직 약 12% 있습니다(계산).

## 정밀도 규칙
- 행렬곱, LoRA, LoKr 커널은 그 순간 기본 연산이 쓸 정밀도로 돕니다(`KTT_FIDELITY`, `kohakutt.numerics`, 기본 HiFi2, fp32 누산). 프로그램을 큐에 넣을 때 읽으므로 역전파와 그 안의 체크포인트 재계산은 `backward()`를 부른 곳의 설정을 따릅니다. `fidelity=` 인자를 주면 그 값이 먼저입니다. 시험하지 않은 정밀도는 `Unsupported`를 냅니다(표는 `cpp/core/checks.cpp`에 있습니다).
- 보통 방식의 어텐션 고리(`attention_ring.ordinary`)는 순전파의 정밀도로 돕니다. `attention_ring.rows(lse)`가 그것을 함께 저장합니다. 다른 정밀도를 주면 `ValueError`입니다. 정밀 방식의 고리와 `lora_up_bwd_separate`의 dB는 늘 HiFi4입니다.
- 반올림하는 자리는 기본 연산과 같습니다. `gated_add`의 `way=1`은 합을 두 번이 아니라 CPU처럼 한 번만 반올림합니다.
- K 누산 블록(`kb`)이 다르면 더하는 순서가 달라져 끝자리가 바뀝니다. `auto`는 모양마다 처음 한 번 기본 연산과 비트를 비교해 같은 `kb`를 찾고, 없으면 기본 연산을 씁니다.
- 비트가 같을 수 없는 커널(`LoKrTile`의 dW1과 dW2, `lora_up_bwd`, `attention_backward`)은 fp64 정답과 비교한 오차가 기본 연산보다 커지지 않는지 시험합니다.

## LoKr 크기 확인
어떤 K 블록과 어떤 LoKr 커널이 맞는지는 크기마다 다릅니다. 파이썬 패키지가 이것을 스스로 찾습니다(`autograd/lokr_sizes.py`).

- 어떤 크기(w1, w2, 토큰 수, 정밀도)를 처음 만나면 임의 값으로 기본 연산과 한 번 비교합니다. 1\~10초 걸립니다. 결과는 `~/.cache/p150a_kernels/`에 저장하고, 백엔드, TT-Metal 버전, 칩, 커널이 모두 같을 때만 다시 씁니다.
- y와 dX는 bf16으로 반올림하기 전 값까지 비트가 같아야 합니다. dW1과 dW2의 fp64 대비 오차는 기본 연산보다 2%까지만 클 수 있습니다. 기본 연산의 블록이 L1에 들어가지 않거나, 비트가 다른 HiFi4에서는 오차로 판정합니다.
- `mcast=True`와 `base=`는 더 빠른 크기에서만 씁니다.
- w1의 한 변이 16을 넘거나, w2의 한 변이 32의 배수가 아니거나, 확인을 통과하지 못하면 `Unsupported`로 거절합니다. 그때는 호출한 쪽이 기본 연산으로 돌려야 합니다. 토큰 수에 따라서는 기본 연산이 L1에 들어가지 않습니다. 한 번에 몇 토큰까지 되는지는 `autograd.lokr_sizes.stock_piece`가 알려 줍니다.
- 폭 3072, 3840, 4096, 4608, 6144인 모델의 factor 4, 8, 16 크기는 `configs/lokr/`에 이미 들어 있습니다.
- `P150A_LOKR_SIZES=known`은 이 확인을 끕니다.

## 백엔드 경계
- 커널은 특정 백엔드에 묶이지 않습니다. Kohaku-TT에 의존하는 코드는 `cpp/bindings/kohakutt/`와 `python/p150a_kernels/backends/kohakutt/`에만 둡니다.
- `tools/build.sh`는 라이브러리 두 개를 만듭니다. `libp150a_kernels.so`는 공용 C++(`cpp/core/`, `cpp/ops/`)이고 TT-Metal과 TT-NN에만 링크합니다. `_ktt_native.so`와 torch에는 링크하지 않습니다. `_p150a.so`는 Kohaku-TT 연결부이고 앞의 것을 불러 씁니다. 다른 백엔드를 붙이려면 연결부를 따로 만듭니다. 연결부는 요청의 계획을 `plan()`에서 받고, 출력을 만들고, `Plan::build`가 준 프로그램을 대기열에 넣습니다.
- `cpp/core/`, `cpp/ops/`, `cpp/include/`, `cpp/primitives/`의 코드에 kohaku, ktt, torch가 나오면 `tests/run.sh cpu`가 실패합니다. 주석에는 써도 됩니다.
- 공용 파이썬 코드는 `registry.backend()`가 준 모듈의 정해진 이름만 씁니다. 목록은 `backends/kohakutt/__init__.py` 맨 위에 있고, 빠진 이름이 없는지 `tests/run.sh cpu`가 봅니다. 텐서가 카드에 있는지는 `launch.on_card`로 묻습니다. 장치 이름이 `tt`인 것은 Kohaku-TT뿐이기 때문입니다.
- 커널의 값이 기본 연산과 비트까지 같은지는 백엔드에 묻습니다. Kohaku-TT의 답은 `backends/kohakutt/stock.py`에 있습니다. 기본 연산이 다른 순서로 더해서 `modulate`와 `scale_bwd`를 거절하는 크기, 원소별 식마다의 계산 방법, 손으로 확인한 Krea 2의 LoKr 크기입니다. 공용 라이브러리는 계산할 수 있는 크기를 모두 받습니다. 거절하는 크기에서도 fp64와의 오차는 기본 연산과 같습니다(`tests/card/card_small.py`).
- 백엔드는 처음 쓸 때 한 번 정합니다(`P150A_KERNELS_BACKEND`, 기본 `kohakutt`). 모르는 이름은 오류고, 다른 백엔드나 CPU로 조용히 넘어가지 않습니다.
- 공용 C++은 TT-Metal과 TT-NN의 형식을 씁니다. 같은 바이너리는 빌드할 때 링크한 TT-NN과만 돕니다.
- bfp8 가중치를 풀지 않고 넘기려고, 이 프로세스 안에서만 kohakutt 함수 하나의 자리를 바꿉니다. 검증한 빌드가 아니면 켜지지 않습니다.

## Kohaku-TT 없이 쓰기
공용 라이브러리는 혼자서도 돕니다. C++에서 TT-NN과 TT-Metal v0.81.1만으로 부르고, Kohaku-TT와 torch, 파이썬은 필요 없습니다.

- `tools/install.sh wheel 폴더`가 헤더(`include/p150a/`)와 `lib/libp150a_kernels.so`, 그 옆의 카드 커널을 한 폴더에 모읍니다. 폴더는 옮겨도 됩니다. `tests/cpp/consumer/`는 이 저장소의 다른 것을 쓰지 않는 프로젝트입니다.
- `wheel`은 Kohaku-TT 휠에 든 TT-NN에 링크합니다. 대신 `tools/fetch_tt_metal.sh`가 출력한 폴더를 주면 TT-Metal 공식 배포본에 링크합니다. 라이브러리는 함께 돌 TT-NN을 상대로 빌드해야 합니다. 공식 배포본에는 Open MPI와 hwloc(우분투의 `libopenmpi3t64`, `libhwloc15`)이 필요합니다. TT-Metal은 프로세스가 하나여도 MPI를 시작하고, 그때 `orted`라는 프로그램을 찾습니다. `OMPI_MCA_ess_singleton_isolated=1`을 주거나 `openmpi-bin`을 설치합니다. 시험한 것은 앞의 설정입니다.
- 그런 프로젝트는 `-std=c++20 -DFMT_HEADER_ONLY=1 -DSPDLOG_FMT_EXTERNAL`과 헤더 폴더 세 개로 컴파일합니다. 설치 폴더의 `include/`, 공식 배포본의 `usr/include`, 그리고 배포본에 들어 있지 않은 nlohmann/json(우분투의 `nlohmann-json3-dev`)입니다. 링크할 것은 `libp150a_kernels.so`, `_ttnncpp.so`, `libtt_metal.so`, `libtt_stl.so`입니다. 명령 전체는 `tests/cpp/consumer/run.sh`에 있습니다. 휠에는 헤더가 없습니다. 휠을 쓸 때는 같은 버전의 TT-Metal 헤더를 따로 구합니다. 여기서는 `tools/fetch_headers.sh`가 받습니다.
- 호출은 세 단계입니다. 요청(`requests.hpp`)에 원하는 것을 적습니다. `plan()`이 그것을 검사하고 일을 나눕니다. 여기까지는 카드가 필요 없습니다. `run()`(`run.hpp`)이 출력을 만들고 `ttnn::generic_op`로 프로그램을 시작합니다.
- 커널이 못 하는 요청은 `p150a::Unsupported`를 던집니다. 부른 쪽은 이것을 받아 다른 길로 갈 수 있습니다. 호출 자체가 틀렸으면 `p150a::BadCall`입니다.
- 커널 14개가 모두 이렇게 돕니다. `run.hpp`에는 세 단계를 한 번에 하는 함수가 커널마다 있습니다. 어떤 호출이 어떤 기울기를 주는지는 [순전파와 역전파](forward-backward.ko.md)에 있습니다.
- 파이썬 패키지도 같은 요청을 거칩니다. 그래서 검사, 배치, 값이 둘 다 같습니다. `tests/cpp/record_calls.py`가 14개 커널의 호출을 Kohaku-TT로 기록하고, `tests/cpp/replay.cpp`가 카드에서 `run.hpp`의 함수로 같은 비트를 얻습니다.
- `P150A_TUNED=0`은 여기서도 파이썬에서처럼 재 둔 배치를 끕니다. 라이브러리는 불러올 때 한 번만 봅니다.
- `run()`은 다른 TT-NN 연산처럼 카드를 기다리지 않습니다. 시험한 조건은 카드 1장, 명령 대기열 1개, DRAM의 텐서(interleaved, 32x32 타일)입니다. 프로그램 캐시를 켜고 끈 경우, 50번의 호출이 대기열에서 기다리는 경우, 카드가 읽기 전에 입력을 놓은 경우, 카드를 닫았다가 다시 연 경우를 보았습니다.
- `tests/run.sh cpp`는 이 시험을 카드 없이 Tenstorrent의 시뮬레이터 ttsim에서 돌립니다. 시뮬레이터는 어텐션 고리를 돌리지 못하므로 어텐션은 카드에서만 시험합니다(`tests/run.sh card`).

## 커널을 쓰는 언어
새 커널은 C++로만 만듭니다. 호스트 코드는 `cpp/ops/<계열>/`에, 카드 코드는 그 안의 `kernels/`에 둡니다. Kohaku-TT의 커널 DSL은 쓰지 않습니다. DSL 커널은 그 백엔드에서만 돌기 때문입니다. 옮기기 전 `norm_rotate`의 DSL판은 `card_norm_rotate_dsl.py`의 비교에 쓰려고 `tests/card/norm_rotate_dsl.py`에 둡니다.

## 다른 카드에 붙일 때
1. 새 칩에서 프로그램 하나가 쓸 수 있는 L1을 재서 `cpp/include/p150a/types.hpp`의 `budget_for`에 넣습니다. 그 전에는 커널이 그 칩을 거절합니다. 칩 이름, 격자, 코어 좌표는 장치에서 읽습니다. 한도는 고정된 수입니다. 배치를 늘 이 값으로 세우므로 같은 모양은 언제나 같은 배치와 같은 값이 됩니다.
2. `benchmarks/tune_gemm.py`, `tune_lokr.py`로 배치를 재서 `configs/hardware/<칩>/`에 둡니다. 다음 빌드가 라이브러리에 넣습니다. 기록이 없으면 자동 배치로 돕니다. 값은 같고 느릴 수 있습니다.
3. LoKr 크기는 새 카드에서 스스로 다시 확인합니다(`autograd/lokr_sizes.py`). Krea 2 factor 8에 손으로 정한 규칙(`backends/kohakutt/stock.py`)은 확인했던 칩, Kohaku-TT, TT-Metal에서만 씁니다. 다른 곳에서는 이 크기도 다른 크기처럼 확인합니다.
   같은 카드에서 LoKr 커널을 고친 뒤에는 `configs/lokr/`의 크기를 다시 확인해야 합니다. 빌드한 다음 `tests/card/card_lokr_sizes.py shipped --stamp`를 돌립니다. 그전까지는 `tests/run.sh cpu`가 실패합니다.
4. LoKr 역전파를 묶은 프로그램의 배치에 순위를 매기는 상수(`cpp/ops/lokr/lokr_fused.cpp`)는 이 카드에서 맞춘 값입니다. 속도에만 영향을 줍니다. 자동 배치가 여전히 가장 빠른지는 `benchmarks/sweep_fused.py`로 봅니다.
5. `tests/card/card_elementwise.py`를 먼저 돌립니다. 원소별 커널은 이 카드의 반올림에 맞춘 것입니다.
