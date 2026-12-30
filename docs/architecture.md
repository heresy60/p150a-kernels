# Design

English | [한국어](architecture.ko.md)

## Layout

| Path | Purpose |
|---|---|
| `python/p150a_kernels/ops/` | Kernel calls and input checks: `gemm` (matrix multiplications), `lokr`, `lora`, `elementwise`, `norm` (RMSNorm on bf16, RMSNorm with rotary embedding), `attention` (accurate backward), `attention_ring` (attention backward on rings of cores), `retile` (tiles into another shape and format), `addcast` (bf16 + fp32), `rotate` (rotary embedding) |
| `python/p150a_kernels/autograd/` | Gradients: what is saved and in which order it is differentiated. `kept` holds layers that keep forward outputs to skip recomputation, `cut` the slice that drops leading tokens |
| `python/p150a_kernels/backends/` | `registry.py` selects a backend. `kohakutt/` holds all Python that touches Kohaku-TT, and the build output |
| `python/p150a_kernels/reference/` | Reference formulas, test cases and pass criteria, written with torch only |
| `python/p150a_kernels/runtime/` | Program launch, automatic selection (`auto`), plans (`tune`) and records (`stats`) |
| `python/p150a_kernels/precision/`, `benchmarking/` | Bitwise comparison of run records, measurement schedules |
| `python/p150a_kernels/config.py`, `configs/hardware/` | Values that change with the card generation, and measured plans per core grid |
| `cpp/include/p150a/`, `cpp/core/`, `cpp/primitives/` | Host code and device headers shared by the kernels |
| `cpp/ops/{attention,gemm,lokr,lora,elementwise,tiles}/` | Host code per family, device code in `kernels/` |
| `cpp/bindings/kohakutt/` | All C++ that touches Kohaku-TT or torch: registration of torch operations and programs, pass-through of bfp8 inputs |
| `tests/`, `benchmarks/`, `examples/`, `tools/` | Tests, kernel benchmarks and plan search, examples, build and run scripts |

## What happens in a call
1. `ops/` checks shapes and formats and writes the kernel configuration as a list of integers (the spec).
2. `runtime/launch.py` first makes a plan with the same configuration. If it does not fit the core grid or L1, it raises `Unsupported` and nothing is queued on the card. Several layouts of cores and buffers are possible. Matrix multiplications use a measured plan if there is one for the shape. The fused LoKr backward takes the layout with the lowest estimated cost, which includes data that must be read from DRAM again when L1 is too small to keep it.
3. The C++ side (`cpp/ops/`) decides the core placement, buffers and arguments and builds the program. The same configuration is reused from the program cache.
4. The device kernels read tiles from DRAM, calculate and write the result. One core per row or column reads an input and multicasts it to the others. The attention rings use no multicast: every core passes packets on to the next one.

## Multicasts
A documented hardware bug of Blackhole can stop the NoC: a multicast that reserves its path can lose a piece if a router more than two places away refuses the reservation because of another multicast (tt-isa-documentation, `NOC_CMD_PATH_RESERVE`). Up to version 0.3.2 `lokr_fused` could run into this in two ways. The paths of two groups of cores could cross, and a core started its next multicast before the last one was acknowledged. Version 0.4.0 changes both:

- Before every multicast a core waits until its earlier writes are acknowledged. This holds for `lokr_fused`, the matrix multiplications and the W1 gradient of LoKr.
- The pieces of a block and the signal that announces them are sent as one linked transfer, so the signal cannot arrive before the data.
- In `lokr_fused` only the core in the bottom row of a group sends, so that no path leaves its group. The paths of the other kernels never crossed.

We could not tell which of the two caused the stops: each change on its own also ran 441,000 calls without one.

## Precision rules
- The matrix products and the LoRA and LoKr kernels run in the math fidelity in which a stock operation would run at that moment (`KTT_FIDELITY`, `kohakutt.numerics`, HiFi2 by default, fp32 accumulation). They read it when a program is queued, so a backward, and the recomputation of a checkpoint inside it, take the setting that holds where `backward()` is called. A `fidelity=` argument goes before the setting. A fidelity that the tests do not cover raises `Unsupported` (`TESTED` in `config.py`).
- The ordinary attention ring (`attention_ring.ordinary`) runs in the fidelity of its forward, which `attention_ring.rows(lse)` stores. Asking for another one is a `ValueError`. The precise ring and dB of `lora_up_bwd_separate` are always in HiFi4.
- Values are rounded at the same places as in the stock operations. `gated_add` with `way=1` rounds the sum once instead of twice, like a CPU.
- A different K block (`kb`) changes the order of summation and therefore the last digits. `auto` compares the bits with the stock operation once per shape, keeps the `kb` that matches, and uses the stock operation if none does.
- Kernels that cannot be bit-identical (dW1 and dW2 of `LoKrTile`, `lora_up_bwd`, `attention_backward`) are tested against fp64: their error must not exceed that of the stock operations.

## Backend boundary
- The kernels do not depend on one backend. Code that depends on Kohaku-TT is only in `cpp/bindings/kohakutt/` and `python/p150a_kernels/backends/kohakutt/`.
- `tools/build.sh` makes two libraries. `libp150a_kernels.so` holds the shared C++ code (`cpp/core/`, `cpp/ops/`) and links to TT-Metal and TT-NN, but not to `_ktt_native.so` or torch. `_p150a.so` is the Kohaku-TT binding and loads the first one. Another backend needs its own binding, which passes a function that registers programs (`set_registrar`).
- `tests/run.sh cpu` fails if the code in `cpp/core/`, `cpp/ops/`, `cpp/include/` or `cpp/primitives/` names kohaku, ktt or torch. Comments may name them.
- Shared Python code only uses a fixed set of names of the module that `registry.backend()` returns. They are listed at the top of `backends/kohakutt/__init__.py`. Whether a tensor is on the card is asked with `launch.on_card`, because the device type is called `tt` only in Kohaku-TT.
- The backend is chosen once, on first use (`P150A_KERNELS_BACKEND`, default `kohakutt`). An unknown name is an error. There is no silent fallback to another backend or to the CPU.
- The shared C++ code still uses TT-Metal and TT-NN types, so the same binary does not simply run on another backend.
- To read bfp8 weights without unpacking them, one kohakutt function is redirected inside the current process. This is only enabled for the verified build.

## Language of the kernels
New kernels are written in C++ only: host code in `cpp/ops/<family>/`, device code in its `kernels/` folder. The kernel DSL of Kohaku-TT is not used, because a DSL kernel runs only on that backend. The DSL version of `norm_rotate`, from before its port, stays in `tests/card/norm_rotate_dsl.py` for the comparison in `card_norm_rotate_dsl.py`.

## Porting to another card
1. Check the tile sizes and the L1 budget in `config.py`. The grid and the core coordinates are read from the device. The L1 budget is a fixed number: every plan is made with it, so the same shape always gets the same plan and the same values.
2. Measure plans with `benchmarks/tune_gemm.py` and `tune_lokr.py` and store them in `configs/hardware/<generation>/`. Without a record the automatic plan is used: same values, possibly slower.
3. LoKr sizes are checked again by themselves on a new card (`autograd/lokr_sizes.py`). Only the entries made by hand for Krea 2 with factor 8 stay in the code (`HAND` there and `kb_for` in `ops/lokr.py`): remove them, and they are checked like the others.
4. The constants that rank the layouts of the fused LoKr backward (`cpp/ops/lokr/lokr_fused.cpp`) were fitted on this card. They only affect the speed. `benchmarks/sweep_fused.py` shows whether the automatic layout is still the fastest.
5. Run `tests/card/card_elementwise.py` first. The element-wise kernels reproduce the rounding of this card.
