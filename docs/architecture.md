# Design

English | [한국어](architecture.ko.md)

## Layout

| Path | Purpose |
|---|---|
| `python/p150a_kernels/ops/` | Kernel calls and input checks: `gemm` (matrix multiplications), `lokr`, `lora`, `elementwise`, `norm` (RMSNorm on bf16, RMSNorm with rotary embedding), `attention` (accurate backward) |
| `python/p150a_kernels/autograd/` | Gradients: what is saved and in which order it is differentiated. `kept` holds layers that keep forward outputs to skip recomputation, `cut` the slice that drops leading tokens |
| `python/p150a_kernels/backends/` | `registry.py` selects a backend. `kohakutt/` holds all Python that touches Kohaku-TT, and the build output |
| `python/p150a_kernels/reference/` | Reference formulas, test cases and pass criteria, written with torch only |
| `python/p150a_kernels/runtime/` | Program launch, automatic selection (`auto`), plans (`tune`) and records (`stats`) |
| `python/p150a_kernels/precision/`, `benchmarking/` | Bitwise comparison of run records, measurement schedules |
| `python/p150a_kernels/config.py`, `configs/hardware/` | Values that change with the card generation, and measured plans per core grid |
| `cpp/include/p150a/`, `cpp/core/`, `cpp/primitives/` | Host code and device headers shared by the kernels |
| `cpp/ops/{gemm,lokr,lora,elementwise}/` | Host code per family, device code in `kernels/` |
| `cpp/bindings/kohakutt/` | Registration of torch operations and programs, pass-through of bfp8 inputs |
| `tests/`, `benchmarks/`, `examples/`, `tools/` | Tests, kernel benchmarks and plan search, examples, build and run scripts |

## What happens in a call
1. `ops/` checks shapes and formats and writes the kernel configuration as a list of integers (the spec).
2. `runtime/launch.py` first makes a plan with the same configuration. If it does not fit the core grid or L1, it raises `Unsupported` and nothing is queued on the card. Several layouts of cores and buffers are possible. Matrix multiplications use a measured plan if there is one for the shape. The fused LoKr backward takes the layout with the lowest estimated cost, which includes data that must be read from DRAM again when L1 is too small to keep it.
3. The C++ side (`cpp/ops/`) decides the core placement, buffers and arguments and builds the program. The same configuration is reused from the program cache.
4. The device kernels read tiles from DRAM, calculate and write the result. One core per row or column reads an input and multicasts it to the others.

## Precision rules
- The math fidelity (HiFi2 by default, fp32 accumulation) and the places where values are rounded are the same as in the stock operations at their default setting (HiFi2). There is no option that lowers them. `gated_add` with `way=1` rounds the sum once instead of twice, like a CPU.
- A different K block (`kb`) changes the order of summation and therefore the last digits. `auto` compares the bits with the stock operation once per shape, keeps the `kb` that matches, and uses the stock operation if none does.
- Kernels that cannot be bit-identical (dW1 and dW2 of `LoKrTile`, `lora_up_bwd`, `attention_backward`) are tested against fp64: their error must not exceed that of the stock operations.

## Backend boundary
- Shared code only uses a fixed set of functions of the module that `registry.backend()` returns. The shared C++ code compiles without Kohaku-TT headers.
- The backend is chosen once, on first use (`P150A_KERNELS_BACKEND`, default `kohakutt`). An unknown name is an error. There is no silent fallback to another backend or to the CPU.
- The shared C++ code still uses TT-Metal and TT-NN types, so the same binary does not simply run on another backend.
- To read bfp8 weights without unpacking them, one kohakutt function is redirected inside the current process. This is only enabled for the verified build.

## Porting to another card
1. Check the tile sizes and the L1 budget in `config.py`. The grid, the core coordinates and the free L1 are read from the device.
2. Measure plans with `benchmarks/tune_gemm.py` and `tune_lokr.py` and store them in `configs/hardware/<generation>/`. Without a record the automatic plan is used: same values, possibly slower.
3. LoKr sizes are checked again by themselves on a new card (`autograd/lokr_sizes.py`). Only the entries made by hand for Krea 2 with factor 8 stay in the code (`HAND` there and `kb_for` in `ops/lokr.py`): remove them, and they are checked like the others.
4. The constants that rank the layouts of the fused LoKr backward (`cpp/ops/lokr/lokr_fused.cpp`) were fitted on this card. They only affect the speed. `benchmarks/sweep_fused.py` shows whether the automatic layout is still the fastest.
5. Run `tests/card/card_elementwise.py` first. The element-wise kernels reproduce the rounding of this card.
