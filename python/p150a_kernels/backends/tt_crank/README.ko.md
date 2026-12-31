[English](README.md) | 한국어

**현재 미지원 · 실행 구현 없음**

`P150A_KERNELS_BACKEND=tt_crank`로 고르면 오류로 끝납니다. 설치나 시험에 TT-Crank를 요구하지 않습니다. 이 폴더에는 이 메모만 있습니다.

연결을 시작하려면 먼저 정하거나 입증할 것:

1. **버전 고정.** tt-mlir 커밋과 그 커밋이 지원하는 PyTorch, 런타임, 카드 세대. 별도 가상환경과 별도 프로세스에서 시작합니다(한 프로세스에서 백엔드를 바꾸지 않습니다). 공식 기본 연산으로 되는 일인지 먼저 보고, 직접 만든 장치 프로그램을 넣을 실제 API가 있을 때만 `cpp/bindings/tt_crank/`를 만듭니다.
2. **첫 시험은 작은 연산 하나.** `reference/`에 정답이 있는 것으로 고릅니다. 텐서 소유권과 주소, 저장 형식과 빈자리(패딩), 큐 순서, 버퍼 수명, 동기화, 오류 전달을 확인합니다. bfp8 저장과 fp32 기울기를 확인하기 전에는 그 조합을 지원으로 적지 않습니다.
3. **네 경로를 따로 적습니다.** eager 순전파, eager 역전파, 컴파일 순전파, 컴파일 역전파. 연산 등록만으로 컴파일 경로가 이어졌다고 보지 않습니다. 그래프가 끊기는지, CPU에서 도는지, 다른 연산으로 풀리는지, 실제로 어떤 장치 프로그램이 돌았는지 봅니다.
4. **목표는 같은 호출과 같은 검증 자료를 쓰는 것.** TT-Crank가 자기 연산으로 같은 값을 내면 그것도 하나의 구현으로 비교합니다. 지금 커널을 그대로 쓸 수 있는지는 카드에서 확인한 뒤 판단합니다.

백엔드 모듈이 내놓아야 하는 것은 `backends/kohakutt/__init__.py` 맨 위에 적혀 있습니다: `DEVICE_TYPE`(그 백엔드 텐서의 `torch.device` 이름), `library`, `device`, `card`, `grid`, `fidelity`, `numerics`, `synchronize`, `storage_format`, `version`, `metal_version`, `build`, `build_id`, `linear_backward`, `ELEMENTWISE_WAY`, `other_bits`, `lokr_by_hand`. 마지막 셋은 그 백엔드의 기본 연산에 관한 것입니다(예: `backends/kohakutt/stock.py`). 만든 뒤 `backends/registry.py`의 `KNOWN`에 이름을 넣습니다.

참고: [TT-Crank README](https://github.com/tenstorrent/tt-mlir/blob/main/tt-crank/README.md), [tt-mlir PR 9349](https://github.com/tenstorrent/tt-mlir/pull/9349)(eager와 컴파일 경로를 나눠 이은 사례).
